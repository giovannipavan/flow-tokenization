"""Early stopping and best-checkpoint restoration in b3_mlp.fit.

The tune MAE is replaced by a scripted sequence, so the expected best and stop epochs are
known in advance: the tests check the stopping logic, not how well the model learns.
"""

import numpy as np
import pytest
import torch

from flowtok.models import b3_mlp as m

N_TRAIN, N_TUNE = 200, 50  # different sizes: the fake mae recognises the tune set by its length
N_CODES = [4, 6, 6]  # codes per categorical column
NAMES = ["orientation", "site", "site"]  # embedding table of each column (two share "site")
TUNE_SCRIPT = [5.0, 4.0, 3.0, 3.5, 3.6, 3.7, 3.8, 3.9]  # best at epoch 3


def make_data(n, rng):
    X = np.stack([rng.integers(0, k, n) for k in N_CODES], axis=1).astype(np.int64)
    x = rng.normal(size=(n, 2)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    return X, x, y


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    train, tune = make_data(N_TRAIN, rng), make_data(N_TUNE, rng)
    cfg = {**m.DEFAULTS, "seed": 0, "max_epochs": 20, "batch": 64, "d": 4, "hidden": [16]}
    return train, tune, cfg


@pytest.fixture
def scripted_tune(monkeypatch):
    """Replace m.mae: scripted values on the tune set, the real MAE elsewhere."""
    real_mae, script = m.mae, list(TUNE_SCRIPT)

    def fake_mae(pred, y):
        return script.pop(0) if len(y) == N_TUNE else real_mae(pred, y)

    monkeypatch.setattr(m, "mae", fake_mae)


def run_fit(train, cfg, **kwargs):
    X, x, y = train
    return m.fit(X, x, y, N_CODES, NAMES, cfg, float(np.median(y)), **kwargs)


def test_stops_after_patience(setup, scripted_tune):
    train, tune, cfg = setup
    _, history = run_fit(train, cfg, tune_data=tune, patience=2)
    assert len(history) == 5  # best at epoch 3, two epochs without improvement -> stop at 5
    assert min(history, key=lambda r: r["tune_mae"])["epoch"] == 3


def test_restores_best_weights(setup, scripted_tune, tmp_path):
    train, tune, cfg = setup
    path = tmp_path / "best.pt"
    model, _ = run_fit(train, cfg, tune_data=tune, patience=2, checkpoint=path)
    saved = torch.load(path)  # written at epoch 3, the last improvement
    for name, value in model.state_dict().items():
        assert torch.equal(value.cpu(), saved[name])


def test_without_tune_runs_all_epochs(setup):
    train, _, cfg = setup
    _, history = run_fit(train, cfg)
    assert len(history) == cfg["max_epochs"]
    assert "tune_mae" not in history[0]


def test_tune_mae_uses_the_validation_clipping(setup):
    train, tune, cfg = setup
    X_tu, x_tu, _ = tune
    y_tu = np.zeros(len(X_tu), dtype=np.float32)
    lower = np.full(len(X_tu), -1.0, dtype=np.float32)  # -start_rtt with start_rtt = 1
    cfg = {**cfg, "lr": 0.0, "max_epochs": 1}  # lr 0: the model keeps predicting -10
    X, x, y = train
    _, history = m.fit(X, x, y, N_CODES, NAMES, cfg, -10.0, tune_data=(X_tu, x_tu, y_tu, lower))
    assert history[0]["tune_mae"] == 1.0  # clipped to -1; without clipping it would be 10
