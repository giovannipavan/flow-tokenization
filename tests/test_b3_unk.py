"""B3: unseen values (UNK) use the RARE row if the table saw RARE in training, else a zero vector."""

import numpy as np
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
