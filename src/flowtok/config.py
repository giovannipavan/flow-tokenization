"""Reading and checking an experiment config (a YAML file in configs/).

JSON configs are still accepted, but new configs should be YAML.
"""

import json
from pathlib import Path

import yaml

from flowtok import models

SPLITS = ("val", "test")


def model_block(cfg, name):
    """Use the same training sample for grid search, Optuna and final training."""
    block = dict(cfg.get(name, {}))
    if cfg.get("train_size") is not None and name not in ("b0", "b1"):
        block["train_size"] = cfg["train_size"]
    return block


def read_file(path):
    """Content of a .yaml/.yml or .json config file as a dict."""
    with open(path, encoding="utf-8") as f:
        if path.suffix in (".yaml", ".yml"):
            return yaml.safe_load(f) or {}
        if path.suffix == ".json":
            return json.load(f)
    raise SystemExit(f"Config must be a .yaml or .json file: {path}")


def load(path):
    """Read a YAML config, fill in the defaults (name, split, models, seeds) and check split and model
    names.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Config not found: {path}")
    cfg = read_file(path)

    cfg.setdefault("name", path.stem)
    cfg.setdefault("split", "val")
    cfg.setdefault("models", [])
    cfg.setdefault("seeds", [0])
    if cfg["split"] not in SPLITS:
        raise SystemExit(f"split must be one of {SPLITS}, not '{cfg['split']}'")
    for m in cfg["models"]:
        if m not in models.MODULES:
            raise SystemExit(f"Unknown model '{m}'. Available: {list(models.MODULES)}")
    if not cfg["seeds"] or not all(isinstance(s, int) for s in cfg["seeds"]):
        raise SystemExit(f"seeds must be a non-empty list of integers, not {cfg['seeds']}")

    cfg.setdefault("train_size", None)  # None: train_enc as before
    size = cfg["train_size"]
    if size is not None and size != "all":
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise SystemExit(
                f"train_size must be a positive integer (e.g. 10_000_000) or 'all', not {size!r}"
            )
    return cfg
