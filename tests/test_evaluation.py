"""Tests for flowtok.evaluation.

`check_predictions` must accept a prediction table only if it contains exactly one finite
prediction for every flow of the evaluated split: no missing flows, no flows outside the
split, no duplicated (flow_id, t_start) keys, no NaN or infinite values. A duplicated key
would otherwise be counted twice by the join in `evaluate` and bias every metric.

`evaluate` is checked on a small example computed by hand (targets [2, 5], predictions
[3, 3]: MAE 1.5, RMSE sqrt(2.5) ~ 1.58).

The tests use a tiny in-memory DuckDB database instead of the real data, so they run in
a fraction of a second and need no files in data/.

Run from the repository root:  python -m pytest -v
"""

import math  # NEW

import duckdb
import pytest

from flowtok import evaluation

# Fake split with two flows, identified by the key (flow_id, t_start):
#   A = (1, 100) with target delta_rtt = 2
#   B = (2, 200) with target delta_rtt = 5
# Prediction rows are (flow_id, t_start, pred); every prediction is 3.
A = (1, 100, 3.0)
B = (2, 200, 3.0)
C = (3, 300, 3.0)  # a flow that is not in the split


@pytest.fixture
def con():
    """Fresh in-memory DuckDB connection with a fake `val_enc` table (flows A and B).

    The table has the target and the columns used by the subgroups of `evaluate`; both
    flows belong only to the 'overall' subgroup. pytest creates a new connection for every
    test that takes `con` as an argument, so tests cannot affect each other.
    """
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE val_enc AS
        SELECT * FROM (VALUES
            (1, 100, 2.0, 'SITE-X', 'SITE-Y', FALSE, 10.0),
            (2, 200, 5.0, 'SITE-X', 'SITE-Y', FALSE, 10.0)
        ) AS t(flow_id, t_start, delta_rtt,
               server_site, client_site, orientation_ambiguous, an_duration_s)
    """)  # NEW: subgroup columns added
    yield con
    con.close()


def make_predictions(con, rows, name="pred"):
    """Create (or replace) the table `name` with the given (flow_id, t_start, pred) rows
    and return its name, in the same format the models produce."""
    con.execute(f"CREATE OR REPLACE TABLE {name} (flow_id INTEGER, t_start INTEGER, pred DOUBLE)")
    con.executemany(f"INSERT INTO {name} VALUES (?, ?, ?)", rows)
    return name


# ---------------------------------------------------------------- check_predictions


def test_one_prediction_per_flow_passes(con):
    """Exactly one finite prediction per flow: no error."""
    evaluation.check_predictions(con, make_predictions(con, [A, B]), "val")


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([A], id="missing"),  # B has no prediction
        pytest.param([A, B, C], id="extra"),  # C is not in the split
        pytest.param([A, A, B], id="duplicate"),  # A would be counted twice
        pytest.param([A, A], id="duplicate_and_missing"),  # right row count, wrong flows
        pytest.param([A, (2, 200, float("nan"))], id="nan"),  # non-finite prediction
    ],
)
def test_invalid_predictions_are_rejected(con, rows):
    """Every invalid prediction table must raise a ValueError."""
    with pytest.raises(ValueError):
        evaluation.check_predictions(con, make_predictions(con, rows), "val")


# ---------------------------------------------------------------- metrics  (NEW)


def overall_metrics(con, rows, thresholds):
    """Run `evaluate` on the given prediction rows and return the 'overall' row."""
    result = evaluation.evaluate(con, make_predictions(con, rows), "val", thresholds)
    return result.set_index("subgroup").loc["overall"]


def test_metrics_small_example(con):
    """Targets [2, 5], predictions [3, 3]: absolute errors [1, 2]."""
    m = overall_metrics(con, [A, B], thresholds=[-100.0, 100.0])
    assert m["n"] == 2
    assert m["mae"] == pytest.approx(1.5)
    assert m["rmse"] == pytest.approx(math.sqrt(2.5))  # about 1.5811
    assert m["rmse_robust"] == pytest.approx(math.sqrt(2.5))  # both flows inside the thresholds
    assert m["p90_abs"] == pytest.approx(1.9)  # linear interpolation between 1 and 2
    assert m["p99_abs"] == pytest.approx(1.99)


def test_robust_rmse_excludes_targets_outside_thresholds(con):
    """With thresholds [0, 3] flow B (target 5) is excluded: only A (error 1) remains."""
    m = overall_metrics(con, [A, B], thresholds=[0.0, 3.0])
    assert m["rmse_robust"] == pytest.approx(1.0)
    assert m["mae"] == pytest.approx(1.5)  # the other metrics use all flows


def test_duplicated_flow_in_split_is_rejected(con):
    """The same flow twice in the evaluation data, with one prediction, must raise before
    any metric is computed (otherwise its error would be counted twice)."""
    con.execute("INSERT INTO val_enc SELECT * FROM val_enc WHERE flow_id = 1")  # A twice
    with pytest.raises(ValueError, match="1 flows duplicated in the val split"):
        evaluation.check_predictions(con, make_predictions(con, [A, B]), "val")
