import math

import pytest

from flowtok import data

N_FIRST = 42_057_617  # flows in the first 90 % of train (current data)


def test_train_size_selecting_no_flow_is_rejected():
    with pytest.raises(ValueError, match="Increase train_size to at least 421"):
        data.train_hash_threshold(100, {"n_train_first_90": N_FIRST})


def test_smallest_suggested_train_size_keeps_one_bucket():
    min_size = math.ceil(N_FIRST / data.HASH_BUCKETS)
    assert data.train_hash_threshold(min_size, {"n_train_first_90": N_FIRST}) == 1


def test_minimum_grows_with_a_larger_dataset():
    with pytest.raises(ValueError, match="at least 4,200"):
        data.train_hash_threshold(1_000, {"n_train_first_90": 420_000_000})
