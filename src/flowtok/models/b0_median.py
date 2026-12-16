"""B0 - Global median.

Predicts the median of the training labels available when validation starts.
It is the best constant prediction under the MAE: the floor, i.e. the error made
without using any information about the flow.
"""

import json
import time

from flowtok import prepare

DEFAULTS = {}


def train_median(con):
    """Median delta_rtt of the training flows whose label is known when validation starts."""
    condition = prepare.training_labels_at_validation(con)
    return float(con.execute(f"SELECT MEDIAN(delta_rtt) FROM fp WHERE {condition}").fetchone()[0])


def run(con, cfg, split, model_dir):
    """B0: predict the training median for every flow of `split`; returns the prediction table and run
    info.
    """
    t0 = time.time()
    median = train_median(con)
    train_time = time.time() - t0

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pred_b0 AS
        SELECT flow_id, t_start, CAST({median} AS DOUBLE) AS pred
        FROM fp
        WHERE split = '{split}'
    """)

    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "b0.json", "w", encoding="utf-8") as f:
        json.dump({"train_median": median}, f, indent=2)

    info = {
        "model": "B0 global median",
        "n_params": 1,
        "train_time_s": round(train_time, 1),
        "train_median": median,
    }
    return "pred_b0", info, {}
