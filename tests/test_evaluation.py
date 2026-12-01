"""Tests for flowtok.evaluation.

`check_predictions` must accept a prediction table only if it contains exactly one finite
prediction for every flow of the evaluated split: no missing flows, no flows outside the
split, no duplicated (flow_id, t_start) keys, no NaN or infinite values. A duplicated key
would otherwise be counted twice by the join in `evaluate` and bias every metric.

The tests use a tiny in-memory DuckDB database instead of the real data, so they run in
a fraction of a second and need no files in data/.

Run from the repository root:  python -m pytest -v
"""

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

    pytest creates a new one for every test that takes `con` as an argument, so tests
    cannot affect each other; the connection is closed after the test.
    """
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE val_enc AS
        SELECT * FROM (VALUES (1, 100, 2.0), (2, 200, 5.0)) AS t(flow_id, t_start, delta_rtt)
    """)
    yield con
    con.close()


def make_predictions(con, rows, name="pred"):
    """Create (or replace) the table `name` with the given (flow_id, t_start, pred) rows
    and return its name, in the same format the models produce."""
    con.execute(f"CREATE OR REPLACE TABLE {name} (flow_id INTEGER, t_start INTEGER, pred DOUBLE)")
    con.executemany(f"INSERT INTO {name} VALUES (?, ?, ?)", rows)
    return name


def test_one_prediction_per_flow_passes(con):
    """Exactly one finite prediction per flow: no error."""
    evaluation.check_predictions(con, make_predictions(con, [A, B]), "val")


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([A], id="missing"),                          # B has no prediction
        pytest.param([A, B, C], id="extra"),                      # C is not in the split
        pytest.param([A, A, B], id="duplicate"),                  # A would be counted twice
        pytest.param([A, A], id="duplicate_and_missing"),         # right row count, wrong flows
        pytest.param([A, (2, 200, float("nan"))], id="nan"),      # non-finite prediction
    ],
)
def test_invalid_predictions_are_rejected(con, rows):
    """Every invalid prediction table must raise a ValueError."""
    with pytest.raises(ValueError):
        evaluation.check_predictions(con, make_predictions(con, rows), "val")