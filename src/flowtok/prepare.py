"""
prepare.py - Encode the flows for the models (B2, B3, B4).

Reads flows_prepared.parquet and writes, in data/encoded/:
    train_enc.parquet      ~3 M flows from the first 90 % of train  (training)
    train_full_enc.parquet ~42 M flows: all of the first 90 % of train, with hash_bucket (any training size)
    tune_enc.parquet       ~1 M flows from the last 10 % of train   (early stopping, tuning)
    val_enc.parquet        the whole validation split, 10.07 M flows (results)
    value_map.parquet      table vocabulary / value / code
    vocabularies.json      value -> code vocabularies, reserved codes, N_MIN
    meta.json              parameters, tune boundary, row counts, vocabulary sizes
    quality.csv            MISSING / RARE / UNK shares per column and per split

Design choices:
    - check that the columns used contain no NULL (a NULL would end up as UNK instead of MISSING);
    - codes with equal frequency are assigned in alphabetical order, so vocabularies are deterministic;
    - `row_id` is numbered in (t_start, flow_id) order, so it is stable across runs;
    - flow_id and t_start are kept in the output files, as a key to join predictions back to flows.

The robust-RMSE thresholds (quantiles of delta_rtt on the full training split) are
also computed here and stored in meta.json, so the evaluation never reads the 5 GB file.

The test split is read only if ENCODE_TEST = True (same vocabularies, fitted on train).
Usage:  python -m flowtok.prepare
"""

import json
import time

import duckdb
import pandas as pd

from flowtok import db, paths

# =============================================================================
# Parameters
# =============================================================================

N_MIN = 1000  # minimum number of training flows for a value to get its own code
N_TRAIN = 3_000_000  # target size of train_enc
N_TUNE = 1_000_000  # target size of tune_enc
TUNE_FRACTION = db.TUNE_FRACTION  # defined in db.py, shared with build_prepared

ENCODE_TEST = False  # True only at the end of the project, to evaluate on the test split

# Robust RMSE: only flows with delta_rtt between these quantiles of the training split
ROBUST_QUANTILES = (0.0005, 0.9995)

PAD, MISSING, RARE, UNK = 0, 1, 2, 3

# Reproducible sampling: a flow is kept if its hash falls below a threshold.
# The sample is identical for a given DuckDB version. Once the files are written,
# the whole group uses those files, so the version no longer matters.
HASH = "hash(f.flow_id || CAST(f.t_start AS VARCHAR)) % 100000"
# train_full_enc: all flows of the first 90 % of train, with the hash bucket of each flow,
# so that any training size can be sampled later with the same rule (nested samples)
EXTRA_COLUMNS = {"train_full_enc": [f"{HASH} AS hash_bucket"]}

# vocabulary -> columns that use it (sites and L2 prefixes: vocabulary shared by server and client)
VOCAB_COLUMNS = {
    "ip_version": ["ip_version"],
    "experiment": ["experiment"],
    "exp_act": ["exp_act"],
    "application": ["application"],
    "hostname": ["hostname"],
    "site": ["server_site", "client_site"],
    "L2": ["server_L2", "client_L2"],
    "service_port": ["service_port"],
    "client_port_band": ["client_port_band"],
    "orientation": ["orientation"],
    "orientation_ambiguous": ["orientation_ambiguous"],
}
CAT_FEATURES = [c for columns in VOCAB_COLUMNS.values() for c in columns]
NUM_FEATURES = ["start_rtt"]
TARGET = "delta_rtt"

# raw columns kept ONLY for the subgroup evaluation: they are NOT model inputs
EVAL_COLUMNS = ["server_site", "client_site", "orientation_ambiguous", "an_duration_s"]

# =============================================================================
# Paths
# =============================================================================

PREPARED = paths.PREPARED
ENC_DIR = paths.ENC_DIR


# =============================================================================
# Steps
# =============================================================================


def check_nulls(con):
    """No NULL in the columns used (a NULL would never find its row in the value map)."""
    columns = CAT_FEATURES + NUM_FEATURES + [TARGET, "flow_id", "t_start"]
    counts = ", ".join(f"COUNT(*) FILTER (WHERE {c} IS NULL) AS {c}" for c in columns)
    splits = "('train', 'val', 'test')" if ENCODE_TEST else "('train', 'val')"
    nulls = con.execute(f"SELECT {counts} FROM fp WHERE split IN {splits}").df().iloc[0]
    nulls = nulls[nulls > 0]
    if len(nulls) > 0:
        raise ValueError(f"NULL values found (replace them with 'MISSING' upstream):\n{nulls}")
    print("NULL check: no NULL in the columns used.")


def build_vocabularies(con, cutoff, n_min=N_MIN, vocab_columns=VOCAB_COLUMNS, table="fp"):
    """For each vocabulary: values with >= n_min training flows before the tune cutoff -> codes
    from 4, by frequency. Values seen only after the cutoff are not in `seen` (-> UNK)."""
    vocab, seen = {}, {}
    for name, columns in vocab_columns.items():
        parts = [
            f"SELECT CAST({c} AS VARCHAR) AS value FROM {table} "
            f"WHERE split = 'train' AND epoch(t_start) < {cutoff}"
            for c in columns
        ]
        counts = con.execute(f"""
            SELECT value, COUNT(*) AS n
            FROM ({" UNION ALL ".join(parts)})
            GROUP BY value
            ORDER BY n DESC, value          -- ties broken alphabetically: deterministic
        """).df()

        frequent = counts.loc[(counts["n"] >= n_min) & (counts["value"] != "MISSING"), "value"]
        vocab[name] = {v: i + 4 for i, v in enumerate(frequent)}
        seen[name] = set(counts["value"])
        print(
            f"  {name:22s} values in train: {len(counts):6d} | with >= {n_min} flows: {len(vocab[name]):5d}"
        )
    return vocab, seen


def build_value_map(con, vocab, seen):
    """DuckDB table (vocab, value, code) for every value seen in train."""
    rows = []
    for name in VOCAB_COLUMNS:
        for value in sorted(seen[name]):
            if value == "MISSING":
                code = MISSING
            elif value in vocab[name]:
                code = vocab[name][value]
            else:
                code = RARE
            rows.append((name, value, code))
    map_df = pd.DataFrame(rows, columns=["vocab", "value", "code"])
    con.register("map_df", map_df)
    con.execute("CREATE OR REPLACE TABLE value_map AS SELECT * FROM map_df")
    print(f"  rows in the value map: {len(map_df):,}")
    return map_df


def encoded_query(condition, extra_columns=()):
    """Query returning the flows that satisfy `condition`, with one integer code per categorical
    (plus `extra_columns`, SQL expressions added at the end of the SELECT)."""
    """Query returning the flows that satisfy `condition`, with one integer code per categorical."""
    id_columns, joins = [], []
    pairs = [(n, c) for n, cols in VOCAB_COLUMNS.items() for c in cols]
    for k, (name, c) in enumerate(pairs):
        id_columns.append(f"CAST(COALESCE(m{k}.code, {UNK}) AS INTEGER) AS id_{c}")
        joins.append(
            f"LEFT JOIN value_map AS m{k} "
            f"ON m{k}.vocab = '{name}' AND m{k}.value = CAST(f.{c} AS VARCHAR)"
        )
    raw = ", ".join(f"f.{c}" for c in EVAL_COLUMNS)
    return f"""
        SELECT ROW_NUMBER() OVER (ORDER BY f.t_start, f.flow_id) AS row_id,
               f.flow_id, f.t_start,
               f.{TARGET}, f.start_rtt,
               {", ".join(id_columns)},
                {raw}{"".join(f", {e}" for e in extra_columns)}
        FROM fp AS f
        {" ".join(joins)}
        WHERE {condition}
    """


def ended_by(limit, alias="f."):
    """SQL: the flow had ended, so its delta_rtt was known, by `limit` (epoch seconds) (#26)."""
    return f"epoch({alias}t_start) + {alias}an_duration_s <= {limit}"


def validation_start(con):
    """First validation start time, in epoch seconds."""
    start = con.execute("SELECT MIN(epoch(t_start)) FROM fp WHERE split = 'val'").fetchone()[0]
    if start is None:
        raise ValueError("Cannot determine the label cutoff without validation flows.")
    return start


def training_labels_at_validation(con):
    """B0 and B1 use all training flows that finished by the start of validation."""
    return f"split = 'train' AND {ended_by(validation_start(con), '')}"


def split_conditions(con, tune_start):
    """Tune boundary and SQL conditions of the sets.

    A flow is used for training only if it had ended by the start of tune, and for tune
    (checkpoint selection) only if it had ended by the start of validation: its label must be
    known at that time (#26). The split dates do not change.
    """
    val_start = validation_start(con)
    train_ok, tune_ok = ended_by(tune_start, ""), ended_by(val_start, "")
    n_first, n_last, n_late_train, n_late_tune = con.execute(f"""
        SELECT COUNT(*) FILTER (WHERE epoch(t_start) <  {tune_start} AND {train_ok}),
               COUNT(*) FILTER (WHERE epoch(t_start) >= {tune_start} AND {tune_ok}),
               COUNT(*) FILTER (WHERE epoch(t_start) <  {tune_start} AND NOT ({train_ok})),
               COUNT(*) FILTER (WHERE epoch(t_start) >= {tune_start} AND NOT ({tune_ok}))
        FROM fp WHERE split = 'train'
    """).fetchone()

    threshold_train = round(N_TRAIN / n_first * 100_000)
    threshold_tune = round(N_TUNE / n_last * 100_000)

    train_cond = (
        f"f.split = 'train' AND epoch(f.t_start) <  {tune_start} AND {ended_by(tune_start)}"
    )
    tune_cond = f"f.split = 'train' AND epoch(f.t_start) >= {tune_start} AND {ended_by(val_start)}"
    conditions = {
        "train_enc": f"{train_cond} AND {HASH} < {threshold_train}",
        "train_full_enc": train_cond,
        "tune_enc": f"{tune_cond} AND {HASH} < {threshold_tune}",
        "val_enc": "f.split = 'val'",
    }
    if ENCODE_TEST:
        conditions["test_enc"] = "f.split = 'test'"
    info = {
        "tune_start_epoch": float(tune_start),
        "tune_start_utc": str(pd.to_datetime(tune_start, unit="s", utc=True)),
        "n_train_first_90": int(n_first),
        "n_train_last_10": int(n_last),
        "hash_threshold_train": threshold_train,
        "hash_threshold_tune": threshold_tune,
        "val_start_epoch": float(val_start),
        "n_train_label_late": int(n_late_train),
        "n_tune_label_late": int(n_late_tune),
    }
    print(
        f"  tune start: {info['tune_start_utc']} | hash thresholds: "
        f"{threshold_train} / {threshold_tune} out of 100,000"
    )
    print(f"  left out, label not known yet: {n_late_train:,} train / {n_late_tune:,} tune flows")
    return conditions, info


def write_sets(con, conditions):
    """Write the three sets straight from DuckDB to parquet (without going through Python)."""
    rows = {}
    for name, cond in conditions.items():
        out = (ENC_DIR / f"{name}.parquet").as_posix()
        t0 = time.time()
        query = encoded_query(cond, EXTRA_COLUMNS.get(name, ()))
        con.execute(f"COPY ({query}) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
        rows[name] = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out}')").fetchone()[0]
        print(f"  {name:10s} {rows[name]:>12,} rows  ({time.time() - t0:.1f} s)  -> {out}")
    return rows


def robust_thresholds(con):
    """Quantiles of delta_rtt on the full training split, used by the robust RMSE."""
    q_lo, q_hi = ROBUST_QUANTILES
    lo, hi = con.execute(f"""
        SELECT quantile_cont({TARGET}, [{q_lo}, {q_hi}]) FROM fp WHERE split = 'train'
    """).fetchone()[0]
    print(f"  robust RMSE thresholds: [{lo:.2f}, {hi:.2f}] ms (quantiles {q_lo}, {q_hi} of train)")
    return [float(lo), float(hi)]


def quality_checks(con, vocab, set_names):
    """MISSING / RARE / UNK shares per column and set; frequent codes with no example in train_enc."""
    tables = []
    for name in set_names:
        f = (ENC_DIR / f"{name}.parquet").as_posix()
        parts = [
            f"""
            SELECT '{name}' AS split, '{c}' AS column_name,
                   100 * AVG(CASE WHEN id_{c} = {MISSING} THEN 1 ELSE 0 END) AS pct_missing,
                   100 * AVG(CASE WHEN id_{c} = {RARE}    THEN 1 ELSE 0 END) AS pct_rare,
                   100 * AVG(CASE WHEN id_{c} = {UNK}     THEN 1 ELSE 0 END) AS pct_unk
            FROM read_parquet('{f}')"""
            for c in CAT_FEATURES
        ]
        tables.append(con.execute(" UNION ALL ".join(parts)).df())
    quality = pd.concat(tables, ignore_index=True)

    # "Frequent" codes (>= N_MIN in train before the tune cutoff) that never appear in train_enc:
    # the model has no example to learn their coefficient / embedding.
    f_train = (ENC_DIR / "train_enc.parquet").as_posix()
    without_examples = {}
    for name, columns in VOCAB_COLUMNS.items():
        parts = [f"SELECT id_{c} AS id FROM read_parquet('{f_train}')" for c in columns]
        present = con.execute(f"""
            SELECT COUNT(DISTINCT id) FROM ({" UNION ALL ".join(parts)}) WHERE id >= 4
        """).fetchone()[0]
        without_examples[name] = len(vocab[name]) - int(present)
    return quality, without_examples


# =============================================================================
# Main
# =============================================================================


def main():
    """Command line: build the vocabularies on training flows before the tune cutoff and write the
    encoded sets to data/encoded/.
    """
    t_start = time.time()
    print(f"Project: {paths.PROJECT_ROOT}")
    if not PREPARED.exists():
        raise FileNotFoundError(PREPARED)
    ENC_DIR.mkdir(parents=True, exist_ok=True)

    con = db.connect()
    db.register_prepared(con)
    print("DuckDB", duckdb.__version__)

    print("\n[1/7] NULL check")
    check_nulls(con)

    print("\n[2/7] Vocabularies (training flows before the tune cutoff)")
    tune_start = db.tune_cutoff(con, "fp")
    vocab, seen = build_vocabularies(con, tune_start)

    print("\n[3/7] Value map")
    map_df = build_value_map(con, vocab, seen)
    # Invalidate the previous run before writing any new files. A failed rebuild must
    # not leave a mix of old and new codes that looks ready to train on.
    (ENC_DIR / "meta.json").unlink(missing_ok=True)
    map_df.to_parquet(ENC_DIR / "value_map.parquet", index=False)

    print("\n[4/7] Tune boundary and samples")
    conditions, tune_info = split_conditions(con, tune_start)

    print("\n[5/7] Writing the encoded sets")
    rows = write_sets(con, conditions)

    print("\n[6/7] Quality checks")
    quality, without_examples = quality_checks(con, vocab, list(rows))
    quality.round(4).to_csv(ENC_DIR / "quality.csv", index=False)
    with pd.option_context("display.max_rows", 100, "display.width", 120):
        print(quality.round(3).to_string(index=False))
    print("Frequent codes with no example in train_enc:", without_examples)

    print("\n[7/7] Robust RMSE thresholds")
    thresholds = robust_thresholds(con)

    # --- Vocabularies and metadata as JSON ---
    with open(ENC_DIR / "vocabularies.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "reserved": {"PAD": PAD, "MISSING": MISSING, "RARE": RARE, "UNK": UNK},
                "N_MIN": N_MIN,
                "columns": VOCAB_COLUMNS,
                "vocabularies": vocab,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    meta = {
        "source": PREPARED.name,
        "duckdb": duckdb.__version__,
        "target": TARGET,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "id_columns": ["id_" + c for c in CAT_FEATURES],
        "eval_only_columns": EVAL_COLUMNS,
        # embedding table sizes: 4 reserved codes + frequent values
        "n_codes": {name: 4 + len(v) for name, v in vocab.items()},
        "N_MIN": N_MIN,
        "N_TRAIN": N_TRAIN,
        "N_TUNE": N_TUNE,
        "TUNE_FRACTION": TUNE_FRACTION,
        "hash": HASH,
        **tune_info,
        "rows": {k: int(v) for k, v in rows.items()},
        "robust_quantiles": list(ROBUST_QUANTILES),
        "robust_rmse_thresholds": thresholds,
        "frequent_codes_without_examples_in_train_enc": without_examples,
    }
    with open(ENC_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone in {time.time() - t_start:.0f} s. Files in {ENC_DIR}")


if __name__ == "__main__":
    main()
