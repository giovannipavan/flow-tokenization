"""Issue #18: a saved B3 model evaluated on flows encoded with the training value map."""

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch

from flowtok import db, infer, paths, prepare
from flowtok.models import b3_mlp

ID_COLUMNS = ["id_" + c for c in prepare.CAT_FEATURES]


def test_infer_uses_training_codes_and_scaling(tmp_path):
    # fake prepared flows: every categorical is "a", flow 3 has a hostname never seen in training
    rows = {c: ["a"] * 4 for c in prepare.CAT_FEATURES}
    rows["hostname"][3] = "never_seen"
    df = pd.DataFrame(
        {
            "flow_id": [1, 2, 3, 4],
            "t_start": [10, 20, 30, 40],
            "delta_rtt": [1.0, -2.0, 0.5, 3.0],
            "start_rtt": [5.0, 20.0, 1.0, 50.0],
            "an_duration_s": 1.0,
            **rows,
        }
    )
    prepared = tmp_path / "flows_prepared.parquet"
    df.to_parquet(prepared)
    value_map = pd.DataFrame(
        [(name, "a", 4) for name in prepare.VOCAB_COLUMNS], columns=["vocab", "value", "code"]
    )
    enc = infer.encode(duckdb.connect(), prepared, value_map)
    assert enc["id_hostname"].tolist() == [4, 4, 4, prepare.UNK]  # unseen value -> UNK

    # tiny model with random weights; the output layer starts at zero (as in training), so
    # randomize it too, otherwise every flow gets the same prediction and the test proves nothing
    torch.manual_seed(0)
    cfg = {"d": 2, "hidden": [8], "clip": True}
    model = b3_mlp.MLP([5] * 13, 2, [8], 0.0, prepare.CAT_FEATURES, 2, unk_to_rare=[False] * 13)
    torch.nn.init.normal_(model.out.weight)
    torch.nn.init.constant_(model.out.bias, 1.0)

    # predictions of the model in memory, kept before saving: they must differ between flows
    X = enc[ID_COLUMNS].to_numpy(np.int32)
    rtt = enc["start_rtt"].to_numpy(np.float32)
    before = b3_mlp.predict(model, X, b3_mlp.numeric_inputs(rtt, 2.0, 1.0, 30.0))
    before = np.maximum(before, -rtt)
    assert np.unique(before.round(6)).size > 1

    ckpt = {
        "state_dict": model.state_dict(),
        "n_codes": [5] * 13,
        "table_names": prepare.CAT_FEATURES,
        "mu": 2.0,
        "sigma": 1.0,
        "s_lin": 30.0,
        "id_columns": ID_COLUMNS,
        "unk_to_rare": model.unk_to_rare.tolist(),
        "value_map": value_map.to_dict("list"),
        "cfg": cfg,
    }
    torch.save(ckpt, tmp_path / "b3.pt")
    del model

    loaded, saved = infer.load_model(tmp_path / "b3.pt")
    pd.testing.assert_frame_equal(infer.load_value_map(saved), value_map)
    np.testing.assert_allclose(infer.predict_flows(loaded, saved, enc), before, rtol=1e-6)


def test_duplicated_flow_is_rejected():
    df = pd.DataFrame({"flow_id": [1, 2, 2], "t_start": [10, 20, 20]})
    with pytest.raises(ValueError, match="appear more than once"):
        infer.check_unique_flows(df)
    infer.check_unique_flows(df.drop_duplicates())  # no error without the copy


def test_wrong_value_map_is_rejected():
    value_map = pd.DataFrame([("hostname", "a", 4)], columns=["vocab", "value", "code"])
    ckpt = {"n_codes": [6] * 13, "id_columns": ID_COLUMNS}
    with pytest.raises(ValueError, match="does not match the model"):
        infer.check_codes(value_map, ckpt)


def test_swapped_codes_rejected_even_when_table_sizes_match(tmp_path):
    value_map = pd.DataFrame(
        [
            (name, value, code)
            for name in prepare.VOCAB_COLUMNS
            for value, code in [("a", 4), ("b", 5)]
        ],
        columns=["vocab", "value", "code"],
    )
    ckpt = {"n_codes": [6] * 13, "id_columns": ID_COLUMNS, "value_map": value_map.to_dict("list")}
    infer.check_codes(value_map.iloc[::-1], ckpt)  # row order has no meaning
    value_map.loc[value_map.vocab == "application", "code"] = [5, 4]
    value_map.to_parquet(tmp_path / "value_map.parquet")
    with pytest.raises(ValueError, match="does not match"):
        infer.load_value_map(ckpt, tmp_path)


def test_legacy_model_requires_explicit_training_folder(tmp_path):
    ckpt = {"n_codes": [5] * 13, "id_columns": ID_COLUMNS}
    with pytest.raises(ValueError, match="--encoded-dir"):
        infer.load_value_map(ckpt)
    value_map = pd.DataFrame(
        [(name, "a", 4) for name in prepare.VOCAB_COLUMNS], columns=["vocab", "value", "code"]
    )
    value_map.to_parquet(tmp_path / "value_map.parquet")
    with pytest.warns(UserWarning, match="cannot verify"):
        pd.testing.assert_frame_equal(infer.load_value_map(ckpt, tmp_path), value_map)


MODEL = paths.MODELS_DIR / "default" / "seed_0" / "b3.pt"  # the final runs (configs/default.yaml)
VAL = paths.ENC_DIR / "val_enc.parquet"


@pytest.mark.skipif(
    not (MODEL.exists() and VAL.exists() and paths.PREPARED.exists()), reason="needs data and b3.pt"
)
def test_saved_model_reproduces_validation_predictions():
    """First 1,000 validation flows: from flows_prepared through infer == from val_enc."""
    model, ckpt = infer.load_model(MODEL)
    con = db.connect()
    val = con.execute(
        f"SELECT * FROM read_parquet('{VAL.as_posix()}') ORDER BY row_id LIMIT 1000"
    ).df()
    last = val["t_start"].max()
    value_map = pd.read_parquet(paths.ENC_DIR / "value_map.parquet")
    infer.check_codes(value_map, ckpt)
    new = infer.encode(
        con, paths.PREPARED, value_map, f"f.split = 'val' AND f.t_start <= TIMESTAMPTZ '{last}'"
    )
    new = val[["flow_id", "t_start"]].merge(new, on=["flow_id", "t_start"], how="left")
    assert (new[ID_COLUMNS].to_numpy() == val[ID_COLUMNS].to_numpy()).all()  # same codes
    np.testing.assert_allclose(
        infer.predict_flows(model, ckpt, new), infer.predict_flows(model, ckpt, val), atol=1e-5
    )
