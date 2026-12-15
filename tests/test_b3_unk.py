"""B3: unseen values (UNK) use the RARE row if the table saw RARE in training, else a zero vector."""

import numpy as np
import pytest
import torch

from flowtok.models import b3_mlp as m
from flowtok.prepare import RARE, UNK

NAMES = ["a", "b", "b"]  # two columns share table "b"


def test_rule_per_table():
    # table b saw RARE only in its second column: both its columns use RARE
    assert m.unk_to_rare(np.array([[4, 4, RARE], [RARE, 4, 4]]), NAMES) == [True, True, True]
    assert m.unk_to_rare(np.array([[RARE, 4, 4]]), NAMES) == [True, False, False]


def make_model(flags):
    torch.manual_seed(0)
    model = m.MLP([6, 6, 6], 4, [8], 0.0, NAMES, 1, unk_to_rare=flags)
    torch.nn.init.normal_(model.out.weight)  # non-constant output
    return model


def test_unk_uses_rare_row_or_zero_vector():
    model, x_num = make_model([True, False, False]), torch.zeros(1, 1)

    def out(codes):
        return model(torch.tensor([codes]), x_num)

    assert torch.allclose(out([UNK, 4, 4]), out([RARE, 4, 4]))  # table a: UNK == RARE
    plain = make_model(None)  # same weights, no rule
    plain.emb["b"].weight.data[UNK] = 0.0
    expected = plain(torch.tensor([[4, UNK, 4]]), x_num)
    assert torch.allclose(out([4, UNK, 4]), expected)  # table b: UNK -> zero vector


def test_packed_lookup_matches_separate_tables_and_shared_gradients():
    torch.manual_seed(0)
    model = m.MLP([6, 8, 8], 4, [8], 0.0, NAMES, 1, unk_to_rare=[True, False, False])
    torch.nn.init.normal_(model.out.weight)
    codes = torch.tensor([[4, 7, 7], [UNK, 6, UNK], [RARE, UNK, 6]], dtype=torch.int32)
    x = torch.randn(3, 1)
    a = model.emb["a"](torch.tensor([4, RARE, RARE]))
    b = model.emb["b"](codes[:, 1]) * (codes[:, 1:2] != UNK)
    c = model.emb["b"](codes[:, 2]) * (codes[:, 2:3] != UNK)
    expected = model.out(model.body(torch.cat([a, b, c, x], dim=1))).squeeze(1)
    actual = model(codes, x)
    torch.testing.assert_close(actual, expected)
    params = tuple(model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params)
    )
    # A code outside its own field must never select an embedding from the next one.
    codes[0, 0] = 6
    with pytest.raises(IndexError):
        model(codes, x)


def test_gpu_job_refuses_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("FLOWTOK_REQUIRE_CUDA", raising=False)
    assert m.device().type == "cpu"
    monkeypatch.setenv("FLOWTOK_REQUIRE_CUDA", "1")
    with pytest.raises(RuntimeError, match="requires CUDA"):
        m.device()
