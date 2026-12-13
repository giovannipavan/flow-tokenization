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


META = {"rows": {"train_enc": 1, "tune_enc": 1, "val_enc": 1}, "target": "delta_rtt",
        "num_features": ["start_rtt"], "id_columns": ["id_application"]}  # fmt: skip


def test_set_from_an_older_preparation_is_rejected():
    """#25: test_enc exists on disk but the current preparation skipped it."""
    with pytest.raises(ValueError, match="ENCODE_TEST = True"):
        data.check_current("test_enc", META)
    with pytest.raises(ValueError, match="not written by the current preparation"):
        data.load_encoded("test_enc", META)  # refused before reading any file
    data.check_current("val_enc", META)  # sets of the current preparation are accepted
