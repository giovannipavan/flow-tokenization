"""Tests for flowtok.config: reading YAML/JSON configs, defaults and checks."""

import json

import pytest

from flowtok import config


def write(tmp_path, name, text):
    """Write a config file in a temporary folder and return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_yaml_config_with_defaults(tmp_path):
    cfg = config.load(write(tmp_path, "exp.yaml", "models: [b0, b1]\n"))
    assert cfg["models"] == ["b0", "b1"]
    assert cfg["name"] == "exp"  # default: file name without extension
    assert cfg["split"] == "val"
    assert cfg["seeds"] == [0]


def test_json_config_still_accepted(tmp_path):
    cfg = config.load(write(tmp_path, "old.json", json.dumps({"models": ["b0"]})))
    assert cfg["models"] == ["b0"]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("models: [b9]\n", id="unknown_model"),
        pytest.param("split: valid\n", id="unknown_split"),
        pytest.param("seeds: []\n", id="empty_seeds"),
        pytest.param("seeds: [0, one]\n", id="non_integer_seed"),
    ],
)
def test_invalid_config_is_rejected(tmp_path, text):
    with pytest.raises(SystemExit):
        config.load(write(tmp_path, "bad.yaml", text))


def test_train_size_default_is_none(tmp_path):
    assert config.load(write(tmp_path, "exp.yaml", "models: [b0]\n"))["train_size"] is None


@pytest.mark.parametrize("value", ["all", "10_000_000", "1000"])
def test_valid_train_size(tmp_path, value):
    config.load(write(tmp_path, "exp.yaml", f"models: [b0]\ntrain_size: {value}\n"))


@pytest.mark.parametrize("value", ["10M", "1e7", "0", "-5", "true"])
def test_invalid_train_size(tmp_path, value):
    with pytest.raises(SystemExit):
        config.load(write(tmp_path, "exp.yaml", f"models: [b0]\ntrain_size: {value}\n"))
