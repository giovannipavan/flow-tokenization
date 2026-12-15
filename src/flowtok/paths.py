"""Project folders and file locations, found from the position of this file."""

import os
from pathlib import Path


def find_root():
    """Walk up from this file until the folder containing pyproject.toml."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "pyproject.toml").is_file():
            return p
    raise FileNotFoundError(
        "pyproject.toml not found above src/flowtok: is the repository complete?"
    )


PROJECT_ROOT = find_root()


def find_data_root():
    """Folder with the data: $FLOWTOK_DATA_DIR if set (e.g. a large disk on a cluster), else <repo>/data."""
    value = os.environ.get("FLOWTOK_DATA_DIR")
    if not value:
        return PROJECT_ROOT / "data"
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"FLOWTOK_DATA_DIR={value} is not an existing folder "
            "(it must contain student_dataset/ with flows.parquet and splits.json)."
        )
    return root


# Data (not committed): <data root>/student_dataset and <data root>/encoded
DATA_ROOT = find_data_root()
DATA_DIR = DATA_ROOT / "student_dataset"
PREPARED = DATA_DIR / "flows_prepared.parquet"
ENC_DIR = DATA_ROOT / "encoded"
DUCKDB_TMP = DATA_ROOT / "duckdb_tmp"  # DuckDB spill files can be large: keep them next to the data

# Configurations
CONFIG_DIR = PROJECT_ROOT / "configs"

# Keep cluster jobs separate from one another and from the checked-in results.
RESULTS_DIR = (
    Path(os.environ.get("FLOWTOK_RESULTS_DIR") or PROJECT_ROOT / "results").expanduser().resolve()
)
METRICS_DIR = RESULTS_DIR / "metrics"  # committed
TUNING_DIR = RESULTS_DIR / "tuning"  # committed
MODELS_DIR = RESULTS_DIR / "models"  # not committed
PREDICTIONS_DIR = RESULTS_DIR / "predictions"  # not committed
SUMMARY_FILE = RESULTS_DIR / "summary.csv"  # committed
