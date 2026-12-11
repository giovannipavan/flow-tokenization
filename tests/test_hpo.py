"""flowtok.hpo reads train_size like run_baselines."""

from flowtok import hpo


def test_top_level_train_size_reaches_the_model():
    cfg = {"train_size": 1_000_000, "b3": {"seed": 0}}
    assert hpo.model_block(cfg, "b3") == {"seed": 0, "train_size": 1_000_000}


def test_without_train_size_the_block_is_unchanged():
    cfg = {"train_size": None, "b3": {"seed": 0}}
    assert hpo.model_block(cfg, "b3") == {"seed": 0}
