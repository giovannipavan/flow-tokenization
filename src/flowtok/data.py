"""Loading of the encoded sets (data/encoded/) for the models that use them (B2, B4)."""

import json
import math

import numpy as np
import pandas as pd

from flowtok import paths


def load_meta():
    """meta.json written by prepare: features, vocabulary sizes, row counts."""
    path = paths.ENC_DIR / "meta.json"
    if not path.exists():
        raise ValueError("No complete encoding found. Run `python -m flowtok.prepare` first.")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if not {"n_train_label_late", "n_tune_label_late"} <= meta.keys():
        raise ValueError(
            "These encodings predate the label cutoffs. Rebuild with "
            "`python -m flowtok.build_prepared --overwrite` and `python -m flowtok.prepare`."
        )
    return meta


def load_vocabularies():
    """vocabularies.json written by prepare: value -> code for each vocabulary."""
    with open(paths.ENC_DIR / "vocabularies.json", encoding="utf-8") as f:
        return json.load(f)


HASH_BUCKETS = 100_000  # flows are spread over this many hash buckets (see prepare.py)


def train_hash_threshold(train_size, meta):
    """Hash-bucket threshold that keeps about `train_size` flows of the first 90 % of train.

    Same rule as prepare.py: with the train_enc size it gives exactly train_enc, and the samples
    are nested (a smaller size keeps a subset of the flows of a larger one). "all" keeps all of them.
    """
    info = meta.get("split_info", meta)  # the split information is stored in meta.json by prepare
    n_first = info["n_train_first_90"]
    if train_size == "all":
        return HASH_BUCKETS
    if not isinstance(train_size, int) or not 0 < train_size <= n_first:
        raise ValueError(
            f"train_size must be 'all' or an integer between 1 and {n_first:,}, not {train_size!r}"
        )
    threshold = round(train_size / n_first * HASH_BUCKETS)
    if threshold == 0:
        min_size = math.ceil(n_first / HASH_BUCKETS)  # one hash bucket
        raise ValueError(
            f"train_size={train_size:,} selects no flow: with {n_first:,} training flows one hash "
            f"bucket holds about {min_size:,} flows. Increase train_size to at least {min_size:,}."
        )
    return threshold


def check_current(name, meta):
    """The encoded set `name` must have been written by the current preparation (it is listed
    in meta.json): a file left by an older run of prepare can have different codes (#25)."""
    if name not in meta.get("rows", {}):
        hint = "Set ENCODE_TEST = True in prepare.py and run" if name == "test_enc" else "Run"
        raise ValueError(
            f"{name}.parquet was not written by the current preparation, so its codes may be "
            f"out of date. {hint} `python -m flowtok.prepare` again."
        )


def load_encoded(name, meta=None, train_size=None):
    """Load one encoded set as a DataFrame with only the columns the models need.

    name: "train_enc", "tune_enc", "val_enc" or "test_enc".
    Columns: row_id, target, start_rtt and the integer codes id_* (in meta order).
    train_size (only for "train_enc"): None for train_enc itself; an integer or "all" for a nested
    sample of that size from train_full_enc (same flows as train_enc for its own size).
    """
    meta = meta or load_meta()
    check_current(
        "train_full_enc" if name == "train_enc" and train_size is not None else name, meta
    )
    columns = ["row_id", meta["target"], *meta["num_features"], *meta["id_columns"]]
    if name == "train_enc" and train_size is not None:
        f = paths.ENC_DIR / "train_full_enc.parquet"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: run `python -m flowtok.prepare` again.")
        threshold = train_hash_threshold(train_size, meta)
        return pd.read_parquet(f, columns=columns, filters=[("hash_bucket", "<", threshold)])
    f = paths.ENC_DIR / f"{name}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `python -m flowtok.prepare` first.")
    return pd.read_parquet(f, columns=columns)


def to_arrays(df, meta):
    """Split a loaded set into numpy arrays: X (codes, int32), rtt (float32), y (float32)."""
    X = df[meta["id_columns"]].to_numpy(np.int32)
    rtt = df["start_rtt"].to_numpy(np.float32)
    y = df[meta["target"]].to_numpy(np.float32)
    return X, rtt, y


def n_codes_per_column(meta):
    """Size of the code table of each id_* column (4 reserved codes + frequent values)."""
    vocab = load_vocabularies()
    column_vocab = {c: name for name, cols in vocab["columns"].items() for c in cols}
    return [meta["n_codes"][column_vocab[c.removeprefix("id_")]] for c in meta["id_columns"]]
