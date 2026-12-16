"""Evaluate a saved B3 model on new flows without fitting anything (issue #18).

Usage:
    # 1. prepare the new flows with the service ports of the training run
    uv run python -m flowtok.build_prepared --input <new>/flows.parquet \\
        --output <new>/flows_prepared.parquet \\
        --ports-from data/student_dataset/preparation_config.json
    # 2. predict with the saved model and the vocabularies of the training run
    uv run python -m flowtok.infer --model results/models/b3/seed_0/b3.pt \\
        --prepared <new>/flows_prepared.parquet [--encoded-dir data/encoded] [--out pred.parquet]

Nothing is estimated on the new flows: categories keep the codes of the training run (values
never seen in training -> UNK), start_rtt uses the mu, sigma and s_lin saved in b3.pt, and the
predictions are clipped at -start_rtt as in training. New checkpoints include the training
value map. For an older model, pass the original training folder with --encoded-dir.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flowtok import db, prepare
from flowtok.models import b3_mlp


def load_model(path):
    """B3 network with the saved weights, and the checkpoint (scaling, codes, config)."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["cfg"]
    n_num = 1 if ckpt["s_lin"] is None else 2
    model = b3_mlp.MLP(
        ckpt["n_codes"],
        cfg["d"],
        cfg["hidden"],
        0.0,
        ckpt["table_names"],
        n_num,
        unk_to_rare=ckpt.get("unk_to_rare"),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt


def check_codes(value_map, ckpt):
    """Check table sizes and, when available, the actual assignment of codes to values."""
    column_vocab = {c: name for name, cols in prepare.VOCAB_COLUMNS.items() for c in cols}
    sizes = value_map.groupby("vocab")["code"].max() + 1
    expected = [
        max(int(sizes.get(column_vocab[c.removeprefix("id_")], 0)), 4) for c in ckpt["id_columns"]
    ]
    if expected != list(ckpt["n_codes"]):
        raise ValueError(
            "The value map does not match the model: use the encoded folder the model was "
            f"trained with (codes per column: model {list(ckpt['n_codes'])}, map {expected})."
        )
    if "value_map" in ckpt:
        keys = ["vocab", "value"]
        saved = pd.DataFrame(ckpt["value_map"]).set_index(keys)["code"].sort_index()
        supplied = value_map.set_index(keys)["code"].sort_index()
        if not supplied.equals(saved):
            raise ValueError("The value map does not match the model's training codes.")


def load_value_map(ckpt, encoded_dir=None):
    """Use the training map even if the local data directory has since been regenerated."""
    if encoded_dir is None:
        if "value_map" not in ckpt:
            raise ValueError(
                "Older checkpoint. Pass the original training folder with --encoded-dir."
            )
        return pd.DataFrame(ckpt["value_map"])
    value_map = pd.read_parquet(encoded_dir / "value_map.parquet")
    check_codes(value_map, ckpt)
    if "value_map" not in ckpt:
        warnings.warn(
            "Older checkpoint. The table sizes match, but we cannot verify the original code assignments.",
            stacklevel=2,
        )
    return value_map


def check_unique_flows(df):
    """Each flow (flow_id, t_start) must appear once: a copy would be counted twice in the scores."""
    n_dup = int(df.duplicated(["flow_id", "t_start"]).sum())
    if n_dup:
        raise ValueError(
            f"{n_dup:,} flows appear more than once in the input (same flow_id and t_start): "
            "remove the duplicates before computing the scores."
        )


def encode(con, prepared, value_map, condition="TRUE"):
    """Encode the flows of `prepared` with the value map of the training run (unseen -> UNK)."""
    db.register_prepared(con, prepared)
    con.register("value_map_df", value_map)
    con.execute("CREATE OR REPLACE TABLE value_map AS SELECT * FROM value_map_df")
    return con.execute(prepare.encoded_query(condition)).df()


def predict_flows(model, ckpt, df):
    """Predictions for encoded flows, with the scaling and clipping of the training run."""
    X = df[ckpt["id_columns"]].to_numpy(np.int32)
    rtt = df["start_rtt"].to_numpy(np.float32)
    x = b3_mlp.numeric_inputs(rtt, ckpt["mu"], ckpt["sigma"], ckpt["s_lin"])
    pred = b3_mlp.predict(model, X, x)
    return np.maximum(pred, -rtt) if ckpt["cfg"]["clip"] else pred


def main():
    """Command line: encode new prepared flows with the value map of a saved B3 model and evaluate (or
    save) its predictions.
    """
    parser = argparse.ArgumentParser(description="Evaluate a saved B3 model on new flows.")
    parser.add_argument("--model", type=Path, required=True, help="b3.pt of a training run")
    parser.add_argument("--prepared", type=Path, required=True, help="new flows_prepared.parquet")
    parser.add_argument(
        "--encoded-dir",
        type=Path,
        help="original training folder containing value_map.parquet (required for older models)",
    )
    parser.add_argument("--out", type=Path, default=None, help="optional parquet of predictions")
    args = parser.parse_args()

    model, ckpt = load_model(args.model)
    value_map = load_value_map(ckpt, args.encoded_dir)
    df = encode(db.connect(), args.prepared, value_map)
    check_unique_flows(df)
    pred = predict_flows(model, ckpt, df)
    err = df[prepare.TARGET].to_numpy() - pred
    unk = (df[ckpt["id_columns"]] == prepare.UNK).mean().round(4)
    print(
        f"Flows: {len(df):,} | MAE {np.abs(err).mean():.4f} | RMSE {np.sqrt((err**2).mean()):.4f}"
    )
    print("Share of UNK codes per column (values never seen in training):")
    print(unk[unk > 0].to_string() if (unk > 0).any() else "  none")
    if args.out:
        df.assign(pred=pred)[["flow_id", "t_start", "pred"]].to_parquet(args.out, index=False)
        print(f"Predictions written to {args.out}")


if __name__ == "__main__":
    main()
