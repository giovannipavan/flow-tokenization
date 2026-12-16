"""B4 - Gradient boosting with regression trees (LightGBM), L1 objective.

Inputs: the 13 integer codes id_* (declared as categorical, so LightGBM can group several
categories in one split) and start_rtt. Unlike B2, trees capture interactions between fields.

The number of trees is chosen in `run` by early stopping on tune_enc; copy the other
chosen values into the config.
"""

import time
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd

from flowtok import data, evaluation

DEFAULTS = {
    "max_trees": 5000,
    "early_stopping": 100,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "min_data_per_group": 50,
    "cat_smooth": 10,
    "max_cat_threshold": 32,
    "seed": 0,
    "train_size": None,
}

NON_LGB_KEYS = {
    "max_trees",
    "early_stopping",
    "train_size",
}  # pipeline settings, not LightGBM parameters

TUNING_DEFAULTS = {
    "grid": {"num_leaves": [31, 63, 127], "min_data_in_leaf": [50, 100, 1000]},
    "max_trees": 5000,
    "early_stopping": 100,
}


def lgb_params(cfg):
    """LightGBM parameters from a config block (everything except the pipeline settings)."""
    params = {k: v for k, v in cfg.items() if k not in NON_LGB_KEYS}
    return {"objective": "l1", "metric": "l1", "verbose": -1, **params}


def features(meta):
    """Input columns, in the same order for every run: codes (meta order), then start_rtt."""
    cat = list(meta["id_columns"])
    return cat, cat + list(meta["num_features"])


def dataset(df, meta, reference=None):
    """LightGBM dataset of an encoded set, with the categorical columns declared as such."""
    cat, feat = features(meta)
    return lgb.Dataset(
        df[feat],
        label=df[meta["target"]].to_numpy(),
        categorical_feature=cat,
        reference=reference,
        params={"feature_pre_filter": False},
        free_raw_data=False,
    )


# =============================================================================
# Final model (used by run_baselines)
# =============================================================================


def run(con, cfg, split, model_dir):
    """Final model: trained on train_enc; the number of trees is chosen by early stopping on
    tune_enc and only the trees up to the best one are used."""
    cfg = {**DEFAULTS, **cfg}
    meta = data.load_meta()
    _, feat = features(meta)

    print("  loading train_enc and tune_enc ...", flush=True)
    train = data.load_encoded("train_enc", meta, cfg.get("train_size"))
    tune_df = data.load_encoded("tune_enc", meta)
    d_train = dataset(train, meta)
    d_tune = dataset(tune_df, meta, reference=d_train)
    n_train, n_tune = len(train), len(tune_df)

    print(
        f"  training up to {int(cfg['max_trees'])} trees (early stopping "
        f"{int(cfg['early_stopping'])}) on {n_train:,} flows, early stopping on tune_enc "
        f"({n_tune:,} flows) ...",
        flush=True,
    )
    evals = {}
    t0 = time.time()
    model = lgb.train(
        lgb_params(cfg),
        d_train,
        num_boost_round=int(cfg["max_trees"]),
        valid_sets=[d_tune],
        valid_names=["tune"],
        callbacks=[
            lgb.early_stopping(int(cfg["early_stopping"]), verbose=False),
            lgb.record_evaluation(evals),
        ],
    )
    train_time = time.time() - t0
    best_trees, stopped_trees = model.best_iteration, len(evals["tune"]["l1"])
    best_tune_mae = float(model.best_score["tune"]["l1"])
    del train, tune_df, d_train, d_tune
    print(
        f"  best number of trees {best_trees} (tune MAE {best_tune_mae:.4f}), stopped after "
        f"{stopped_trees} trees; trained in {train_time:.0f} s",
        flush=True,
    )

    print(f"  predicting on {split}_enc with the first {best_trees} trees ...", flush=True)
    ev = data.load_encoded(f"{split}_enc", meta)
    pred = model.predict(ev[feat], num_iteration=best_trees)
    table = evaluation.register_numpy_predictions(
        con, split, ev["row_id"].to_numpy(), pred, "pred_b4"
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_dir / "b4.txt"), num_iteration=best_trees)

    importance = pd.DataFrame(
        {
            "feature": model.feature_name(),
            "gain": model.feature_importance(importance_type="gain", iteration=best_trees),
            "split": model.feature_importance(importance_type="split", iteration=best_trees),
        }
    )
    importance["gain_pct"] = (100 * importance["gain"] / importance["gain"].sum()).round(1)
    importance["split_pct"] = (100 * importance["split"] / importance["split"].sum()).round(1)
    importance = importance.sort_values("gain", ascending=False).reset_index(drop=True)

    history = pd.DataFrame(
        {"tree": range(1, len(evals["tune"]["l1"]) + 1), "tune_mae": evals["tune"]["l1"]}
    )

    tree_info = model.dump_model(num_iteration=best_trees)["tree_info"]
    info = {
        "model": "B4 LightGBM (L1)",
        "n_params": int(sum(t["num_leaves"] for t in tree_info)),
        "n_params_note": "total number of leaves; split structure not counted",
        "train_time_s": round(train_time, 1),
        "n_train_flows": int(n_train),
        "n_tune_flows": int(n_tune),
        "best_trees": int(best_trees),
        "stopped_trees": int(stopped_trees),
        "best_tune_mae": best_tune_mae,
        **cfg,
    }
    return table, info, {"feature_importance": importance, "history": history}


# =============================================================================
# Hyperparameter search (used by tune)
# =============================================================================


def tune(cfg, tuning):
    """Grid search: every combination of the values in tuning["grid"] (the other parameters
    come from the config) is trained on train_enc with early stopping on tune_enc.

    Returns one row per combination with the best number of trees and the tune MAE.
    Copy the chosen values, with best_trees as `n_trees`, into the config.
    """
    cfg = {**DEFAULTS, **cfg}
    tuning = {**TUNING_DEFAULTS, **tuning}
    meta = data.load_meta()
    train, tune_set = (
        data.load_encoded("train_enc", meta, cfg.get("train_size")),
        data.load_encoded("tune_enc", meta),
    )
    d_train = dataset(train, meta)
    d_tune = dataset(tune_set, meta, reference=d_train)

    y_tr, y_tu = train[meta["target"]].to_numpy(), tune_set[meta["target"]].to_numpy()
    print(f"  reference B0 on tune: MAE = {np.abs(np.median(y_tr) - y_tu).mean():.4f}")

    names = list(tuning["grid"])
    rows = []
    for values in product(*tuning["grid"].values()):
        setting = dict(zip(names, values, strict=True))
        t0 = time.time()
        model = lgb.train(
            lgb_params({**cfg, **setting}),
            d_train,
            num_boost_round=int(tuning["max_trees"]),
            valid_sets=[d_tune],
            valid_names=["tune"],
            callbacks=[lgb.early_stopping(int(tuning["early_stopping"]), verbose=False)],
        )
        row = {
            **setting,
            "n_train_flows": len(train),
            "best_trees": model.best_iteration,
            "tune_mae": round(model.best_score["tune"]["l1"], 4),
            "seconds": round(time.time() - t0),
        }
        print(f"    {row}")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("tune_mae").reset_index(drop=True)


# =============================================================================
# Objective for the hyperparameter search (used by flowtok.hpo)
# =============================================================================


def hpo_objective(cfg, settings):
    """Build the objective of the hyperparameter search; the data are prepared once, here.

    Every trial is trained like the final model: on train_enc, trees are added until the tune MAE
    has not improved for `early_stopping` trees (at most `max_trees`); the score is the best tune
    MAE. settings (the `hpo` block of the config): max_trees, early_stopping, report_every (trees
    between two reports to the pruner, default 25), seed.
    Returns objective(params, report=None) -> (best tune MAE, history). In the history "epoch" is
    the number of trees, so flowtok.hpo logs best_epoch and stopped_epoch as numbers of trees.
    """
    cfg = {**DEFAULTS, **cfg}
    meta = data.load_meta()
    print("  loading and preparing train_enc and tune_enc ...", flush=True)
    train = data.load_encoded("train_enc", meta, cfg.get("train_size"))
    d_train = dataset(train, meta)
    d_tune = dataset(data.load_encoded("tune_enc", meta), meta, reference=d_train)
    max_trees = int(settings.get("max_trees", cfg["max_trees"]))
    early_stopping = int(settings.get("early_stopping", cfg["early_stopping"]))
    report_every = int(settings.get("report_every", 25))
    seed = int(settings.get("seed", cfg["seed"]))

    def objective(params, report=None):
        """Train B4 with the proposed hyperparameters and early stopping on tune; returns (best tune
        MAE, per-tree history).
        """
        history = []

        def log_tree(env):  # called by LightGBM after every tree
            """LightGBM callback: record the tune MAE after every tree and report it to Optuna."""
            tree = env.iteration + 1
            tune_mae = env.evaluation_result_list[0][2]  # ("tune", "l1", value, higher_better)
            history.append({"epoch": tree, "tune_mae": tune_mae})
            if report is not None and tree % report_every == 0:
                report(tree, history[-1])  # Optuna pruning; may raise to stop the training

        # a value proposed by the search wins over the config (early_stopping, max_trees)
        trial_stop = int(params.get("early_stopping", early_stopping))
        trial_trees = int(params.get("max_trees", max_trees))

        lgb.train(
            lgb_params({**cfg, **params, "seed": seed}),
            d_train,
            num_boost_round=trial_trees,
            valid_sets=[d_tune],
            valid_names=["tune"],
            callbacks=[lgb.early_stopping(trial_stop, verbose=False), log_tree],
        )
        best = min(history, key=lambda r: r["tune_mae"])
        return best["tune_mae"], history

    objective.n_train_flows = len(train)  # logged by flowtok.hpo
    return objective
