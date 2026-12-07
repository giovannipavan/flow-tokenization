"""Tests for the data folder in flowtok.paths ($FLOWTOK_DATA_DIR)."""

import pytest

from flowtok import paths


def test_default_data_root(monkeypatch):
    monkeypatch.delenv("FLOWTOK_DATA_DIR", raising=False)
    assert paths.find_data_root() == paths.PROJECT_ROOT / "data"


def test_data_root_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FLOWTOK_DATA_DIR", str(tmp_path))
    assert paths.find_data_root() == tmp_path.resolve()


def test_missing_data_root_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("FLOWTOK_DATA_DIR", str(tmp_path / "does_not_exist"))
    with pytest.raises(FileNotFoundError):
        paths.find_data_root()
