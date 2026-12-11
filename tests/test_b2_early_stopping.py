"""B2 keeps the epoch with the lowest tune MAE, even when the improvement is tiny."""

import numpy as np

from flowtok.models import b2_linear as m

TUNE_SCRIPT = [2.0, 1.99995, 1.9999, 3.0, 3.0, 3.0, 3.0, 3.0]  # best at epoch 3, tiny steps


def test_tiny_improvement_is_kept(monkeypatch):
    script = list(TUNE_SCRIPT)
    # predictions on the tune set give the scripted MAE (y_tune is zero)
    monkeypatch.setattr(m, "predict", lambda model, X, x: np.full(len(X), script.pop(0)))
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, size=(100, 2))
    x = rng.normal(size=100).astype(np.float32)
    y = rng.normal(size=100).astype(np.float32)
    X_tu, x_tu, y_tu = X[:20], x[:20], np.zeros(20, dtype=np.float32)
    _, best_epoch, history = m.fit(
        X, x, y, [4, 4], 0.0, 8, 1e-2, 1.0, 32, 0, 0.0,
        X_tune=X_tu, x_tune=x_tu, y_tune=y_tu, patience=3,
    )  # fmt: skip
    assert best_epoch == 3
    assert len(history) == 6  # three epochs without improvement after epoch 3
