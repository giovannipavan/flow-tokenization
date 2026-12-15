"""flowtok.hpo reads train_size like run_baselines."""

import numpy as np
import optuna
import pytest

from flowtok import config, hpo
from flowtok.models import b3_mlp


def test_top_level_train_size_reaches_the_model():
    cfg = {"train_size": 1_000_000, "b3": {"seed": 0}}
    assert config.model_block(cfg, "b3") == {"seed": 0, "train_size": 1_000_000}
    assert config.model_block(cfg, "b0") == config.model_block(cfg, "b1") == {}


def test_without_train_size_the_block_is_unchanged():
    cfg = {"train_size": None, "b3": {"seed": 0}}
    assert config.model_block(cfg, "b3") == {"seed": 0}


def test_resuming_with_another_training_size_is_rejected():
    study = optuna.create_study()
    trial = study.ask()
    trial.set_user_attr("n_train_flows", 2063)
    study.tell(trial, 1.5)
    hpo.check_study_size(study, 2063)
    with pytest.raises(SystemExit, match="2,063.*9,017"):
        hpo.check_study_size(study, 9017)


def test_b3_trial_uses_its_own_patience(monkeypatch):
    """Flat tune MAE after epoch 1: training must stop at epoch 1 + the trial's patience."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, size=(200, 2))
    x = rng.normal(size=(200, 2)).astype(np.float32)
    y = rng.normal(size=200).astype(np.float32)
    tune = (X[:50], x[:50], np.zeros(50, dtype=np.float32))
    d = {"meta": None, "n_codes": [4, 4], "X": X, "x": x, "y": y, "tune": tune, "initial": 0.0}
    monkeypatch.setattr(b3_mlp, "load_tuning_data", lambda cfg: d)
    monkeypatch.setattr(b3_mlp, "table_names", lambda meta, shared: ["a", "b"])
    monkeypatch.setattr(b3_mlp, "clipped_mae", lambda *args: 1.0)  # flat: best at epoch 1
    base = {"patience": 3, "max_epochs": 20, "batch": 64, "d": 2, "hidden": [4]}
    objective = b3_mlp.hpo_objective(base, {})
    for p in (1, 5):
        _, history = objective({"patience": p})
        assert len(history) == 1 + p
