"""Tests for the command line of flowtok.run_baselines (argument parsing and seed choice)."""

import pytest

from flowtok import run_baselines

CFG = {"seeds": [10, 11, 12]}


def test_seed_overrides_config():
    args = run_baselines.parse_args(["configs/quick.yaml", "--seed", "42"])
    assert run_baselines.resolve_seed(CFG, args) == 42


def test_seed_index_picks_from_the_list():
    args = run_baselines.parse_args(["configs/quick.yaml", "--seed-index", "2"])
    assert run_baselines.resolve_seed(CFG, args) == 12


def test_no_seed_means_model_defaults():
    args = run_baselines.parse_args(["configs/quick.yaml"])
    assert run_baselines.resolve_seed(CFG, args) is None


def test_seed_index_out_of_range():
    args = run_baselines.parse_args(["configs/quick.yaml", "--seed-index", "3"])
    with pytest.raises(SystemExit):
        run_baselines.resolve_seed(CFG, args)


def test_seed_and_seed_index_together_are_rejected():
    with pytest.raises(SystemExit):
        run_baselines.parse_args(["configs/quick.yaml", "--seed", "1", "--seed-index", "0"])


def test_models_option_is_a_list():
    args = run_baselines.parse_args(["configs/quick.yaml", "--models", "b3", "b4"])
    assert args.models == ["b3", "b4"]
