"""B5 transformer: starts as the median, same UNK rule as B3, trains with the B3 loop."""

import numpy as np
import torch

from flowtok.models import b3_mlp
from flowtok.models import b5_transformer as m
from flowtok.prepare import RARE, UNK

NAMES = ["a", "b", "b"]  # two columns share table "b"
CFG = {**m.DEFAULTS, "d": 8, "n_heads": 2, "ff": 16, "batch": 32, "max_epochs": 2, "seed": 0}


def make(flags=None):
    torch.manual_seed(0)
    return m.Transformer([6, 6, 6], NAMES, 2, 0.5, CFG, flags).eval()


def test_untrained_model_predicts_the_median():
    out = make()(torch.randint(0, 6, (5, 3)), torch.randn(5, 2))
    assert torch.allclose(out, torch.full((5,), 0.5))


def test_unk_uses_the_rare_row():
    model = make([True, True, True])
    torch.nn.init.normal_(model.out.weight)  # non-constant output
    x_num = torch.zeros(1, 2)
    unk = model(torch.tensor([[UNK, 4, 4]]), x_num)
    assert torch.allclose(unk, model(torch.tensor([[RARE, 4, 4]]), x_num))
    assert not torch.allclose(unk, model(torch.tensor([[4, 4, 4]]), x_num))


def test_trains_with_the_b3_loop():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 6, size=(300, 3))
    x = rng.normal(size=(300, 2)).astype(np.float32)
    y = rng.normal(size=300).astype(np.float32)
    model, history = b3_mlp.fit(
        X, x, y, [6, 6, 6], NAMES, CFG, float(np.median(y)),
        tune_data=(X[:60], x[:60], y[:60]), patience=5, build_model=m.build,
    )  # fmt: skip
    assert isinstance(model, m.Transformer) and len(history) == 2
    assert np.isfinite([r["tune_mae"] for r in history]).all()


def test_block_size_does_not_change_the_predictions():
    model = make([True, True, True])
    torch.nn.init.normal_(model.out.weight)  # non-constant output
    rng = np.random.default_rng(0)
    X = rng.integers(0, 6, size=(50, 3))
    x = rng.normal(size=(50, 2)).astype(np.float32)
    whole = b3_mlp.predict(model, X, x, block=50)
    pieces = b3_mlp.predict(model, X, x, block=7)  # 8 blocks, the last one shorter
    np.testing.assert_allclose(pieces, whole, rtol=1e-5, atol=1e-6)
