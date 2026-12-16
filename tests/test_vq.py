"""VQ module: nearest code, UNK rule, token medians, early stopping, dead-code resets, HPO.

The tune MAE is replaced by a scripted sequence in the early-stopping tests, so the expected
best and stop epochs are known in advance: the tests check the logic, not how well it learns.
"""

import numpy as np
import pytest
import torch

from flowtok.models import b3_mlp
from flowtok.models import vq as m
from flowtok.prepare import RARE, UNK

N_TRAIN, N_TUNE = 200, 50  # different sizes: the fake mae recognises the tune set by its length
N_CODES = [4, 6, 6]  # codes per categorical column
NAMES = ["orientation", "site", "site"]  # embedding table of each column (two share "site")
TUNE_SCRIPT = [5.0, 4.0, 3.0, 3.5, 3.6, 3.7, 3.8, 3.9]  # best at epoch 3
CFG = {
    **m.DEFAULTS,
    "n_codes": 8,
    "code_dim": 2,
    "d": 4,
    "hidden": 16,
    "batch": 64,
    "max_epochs": 20,
    "reset_every": 5,
    "unk": "as_is",
    "seed": 0,
}


def make_data(n, rng):
    X = np.stack([rng.integers(0, k, n) for k in N_CODES], axis=1).astype(np.int64)
    x = rng.normal(size=(n, 2)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    return X, x, y


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    return make_data(N_TRAIN, rng), make_data(N_TUNE, rng)


@pytest.fixture
def scripted_tune(monkeypatch):
    """Replace b3_mlp.mae: scripted values on the tune set, the real MAE elsewhere."""
    real_mae, script = b3_mlp.mae, list(TUNE_SCRIPT)

    def fake_mae(pred, y):
        return script.pop(0) if len(y) == N_TUNE else real_mae(pred, y)

    monkeypatch.setattr(b3_mlp, "mae", fake_mae)


def run_fit(train, cfg, **kwargs):
    X, x, y = train
    return m.fit(X, x, y, N_CODES, NAMES, cfg, **kwargs)


def make_model(flags=None, **cfg):
    torch.manual_seed(0)
    return m.FlowVQ(N_CODES, NAMES, 2, {**CFG, **cfg}, 0.0, flags).eval()


def test_nearest_picks_the_closest_code():
    quantizer = m.VectorQuantizer(3, 2)
    quantizer.codebook.copy_(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    z = torch.tensor([[0.9, 0.1], [0.1, 0.8], [-0.2, -0.1]])
    assert quantizer.nearest(z).tolist() == [1, 2, 0]


def test_unk_uses_rare_row_or_zero_vector():
    model, x_num = make_model([True, False, False]), torch.zeros(1, 2)

    def z(codes):
        return model.encode(torch.tensor([codes]), x_num)

    assert torch.allclose(z([UNK, 4, 4]), z([RARE, 4, 4]))  # table orientation: UNK == RARE
    plain = make_model(None)  # same weights, no rule
    plain.emb["site"].weight.data[UNK] = 0.0
    expected = plain.encode(torch.tensor([[1, UNK, 4]]), x_num)
    assert torch.allclose(z([1, UNK, 4]), expected)  # table site: UNK -> zero vector


def test_target_head_only_for_specific_tokens():
    X, x, _ = make_data(10, np.random.default_rng(0))
    for w_target, expected in [(1.0, True), (0.0, False)]:
        out = make_model(w_target=w_target).train()(torch.from_numpy(X), torch.from_numpy(x))
        assert ("target" in out) is expected
        assert len(out["field_logits"]) == len(N_CODES)


def test_token_medians_with_an_empty_token():
    codes = np.array([0, 0, 2, 2, 2])
    medians = m.token_medians(codes, np.array([1.0, 3.0, 5.0, 7.0, 9.0]), 4, 100.0)
    np.testing.assert_allclose(medians, [2.0, 100.0, 7.0, 100.0])


def test_final_checkpoint_reproduces_predictions(setup, tmp_path, monkeypatch):
    train, tune = setup
    monkeypatch.setattr(b3_mlp, "device", lambda: torch.device("cpu"))
    meta = {"id_columns": ["id_a", "id_b", "id_c"]}
    monkeypatch.setattr(m.data, "load_meta", lambda: meta)
    monkeypatch.setattr(m.data, "n_codes_per_column", lambda meta: N_CODES)

    def load(name, meta, train_size=None):
        X, x, y = train if name == "train_enc" else tune
        return np.arange(len(y)), X, np.exp(x[:, 0]), y

    monkeypatch.setattr(m.b2_linear, "load", load)
    monkeypatch.setattr(
        m.evaluation, "register_numpy_predictions", lambda con, split, ids, p, tag: p
    )
    cfg = {**CFG, "shared_tables": False, "max_epochs": 2}
    pred, _, _ = m.run(None, cfg, "val", tmp_path)

    saved = torch.load(tmp_path / "vq.pt", map_location="cpu", weights_only=True)
    model = m.FlowVQ(saved["n_codes"], saved["table_names"], 2, saved["cfg"])
    model.load_state_dict(saved["state_dict"])
    _, X, rtt, _ = load("val_enc", meta)
    x = b3_mlp.numeric_inputs(rtt, saved["mu"], saved["sigma"], saved["s_lin"])
    medians = saved["token_medians"].numpy()
    np.testing.assert_allclose(np.maximum(medians[m.tokens(model, X, x)], -rtt), pred)


def test_stops_after_patience(setup, scripted_tune):
    train, tune = setup
    _, history = run_fit(train, CFG, tune_data=tune, patience=2)
    assert len(history) == 5  # best at epoch 3, two epochs without improvement -> stop at 5
    assert min(history, key=lambda r: r["tune_mae"])["epoch"] == 3


def test_restores_best_weights(setup, scripted_tune, tmp_path):
    train, tune = setup
    path = tmp_path / "best.pt"
    model, _ = run_fit(train, CFG, tune_data=tune, patience=2, checkpoint=path)
    saved = torch.load(path)  # written at epoch 3, the last improvement
    for name, value in model.state_dict().items():
        assert torch.equal(value.cpu(), saved[name])


def test_without_tune_runs_all_epochs(setup):
    train, _ = setup
    _, history = run_fit(train, {**CFG, "max_epochs": 3})
    assert len(history) == 3
    assert "tune_mae" not in history[0]


def test_dead_codes_are_reset_only_while_reset_until_allows(setup):
    train, _ = setup
    cfg = {**CFG, "max_epochs": 4, "dead_frac": 5.0}  # threshold above any count: all are dead
    _, history = run_fit(train, cfg)
    assert sum(r["codes_reset"] for r in history) > 0
    _, history = run_fit(train, {**cfg, "reset_until": 0.0})
    assert sum(r["codes_reset"] for r in history) == 0


def test_block_size_does_not_change_the_tokens(setup):
    train, _ = setup
    model, _ = run_fit(train, {**CFG, "max_epochs": 2})
    X, x, _ = train
    whole = m.tokens(model, X, x, block=len(X))
    pieces = m.tokens(model, X, x, block=7)  # 29 blocks, the last one shorter
    np.testing.assert_array_equal(pieces, whole)
    assert whole.min() >= 0 and whole.max() < CFG["n_codes"]


def test_hpo_objective(setup, monkeypatch):
    (X, x, y), tune = setup
    d = {"meta": None, "n_codes": N_CODES, "X": X, "x": x, "y": y, "tune": tune, "initial": 0.0}
    monkeypatch.setattr(b3_mlp, "load_tuning_data", lambda cfg: d)
    monkeypatch.setattr(b3_mlp, "table_names", lambda meta, shared: NAMES)
    objective = m.hpo_objective({**CFG, "max_epochs": 2}, {})
    assert objective.n_train_flows == N_TRAIN
    value, history = objective({"lr": 3e-3})
    assert np.isfinite(value) and len(history) == 2
    with pytest.raises(ValueError, match="n_codes"):
        objective({"n_codes": 128})
