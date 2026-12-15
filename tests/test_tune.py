"""Run the PyTorch and LightGBM grids together, including on macOS."""

import json
import sys

import pandas as pd

from flowtok import paths, tune


def test_mixed_grid_writes_both_tables(tmp_path, monkeypatch):
    encoded = tmp_path / "encoded"
    encoded.mkdir()
    monkeypatch.setenv("FLOWTOK_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "TUNING_DIR", tmp_path)
    meta = {
        "target": "delta_rtt",
        "id_columns": ["id_site"],
        "num_features": ["start_rtt"],
        "n_codes": {"site": 6},
        "rows": {"train_enc": 100, "train_full_enc": 100, "tune_enc": 20},
        "n_train_first_90": 100,
        "n_train_label_late": 0,
        "n_tune_label_late": 0,
    }
    (encoded / "meta.json").write_text(json.dumps(meta))
    (encoded / "vocabularies.json").write_text(json.dumps({"columns": {"site": ["site"]}}))
    flows = pd.DataFrame(
        {
            "row_id": range(120),
            "id_site": [4, 5] * 60,
            "start_rtt": [10.0, 20.0] * 60,
            "delta_rtt": [-1.0, 2.0] * 60,
        }
    )
    flows.iloc[:100].to_parquet(encoded / "train_enc.parquet")
    flows.iloc[:100].assign(hash_bucket=flows.index[:100] * 1000).to_parquet(
        encoded / "train_full_enc.parquet"
    )
    flows.iloc[100:].to_parquet(encoded / "tune_enc.parquet")

    config = tmp_path / "mixed.yaml"
    config.write_text(
        "train_size: 60\n"
        "b4: {num_threads: 1}\n"
        "tuning:\n"
        "  b2: {lambda: [0.0], max_epochs: 1}\n"
        "  b4: {grid: {num_leaves: [3]}, max_trees: 2, early_stopping: 1}\n"
    )
    monkeypatch.setattr(sys, "argv", ["flowtok.tune", str(config)])
    tune.main()

    assert pd.read_csv(tmp_path / "mixed/b2.csv")["lambda"].tolist() == [0.0]
    assert pd.read_csv(tmp_path / "mixed/b4.csv")["num_leaves"].tolist() == [3]
    for model in ("b2", "b4"):
        assert pd.read_csv(tmp_path / f"mixed/{model}.csv")["n_train_flows"].tolist() == [60]
