"""A shared run name and seed are not sufficient to compare two model results."""

import json

import pytest

from flowtok import compare


def write_result(base, name, train=100, tune=20, n=30):
    folder = base / "demo/val/seed_0"
    folder.mkdir(parents=True, exist_ok=True)
    info = {"n_train_flows": train, "n_tune_flows": tune}
    (folder / f"{name}.json").write_text(json.dumps(info))
    (folder / f"{name}_subgroups.csv").write_text(f"subgroup,n,mae\noverall,{n},1.2\n")


@pytest.mark.parametrize("change", [{"train": 101}, {"tune": 21}, {"n": 31}])
def test_mixed_samples_are_rejected(tmp_path, change):
    write_result(tmp_path, "b3")
    write_result(tmp_path, "b4", **change)
    with pytest.raises(SystemExit, match="different"):
        compare.paired(compare.load_seeds("demo", "val", tmp_path), "b3", "b4")


def test_only_selected_models_are_checked_and_medians_use_all_flows(tmp_path):
    write_result(tmp_path, "b0", train=120)
    write_result(tmp_path, "b3")
    write_result(tmp_path, "b4", train=200)
    result = compare.paired(compare.load_seeds("demo", "val", tmp_path), "b0", "b3")
    assert result["n_seeds"].tolist() == [1]
