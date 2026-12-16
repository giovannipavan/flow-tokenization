"""Train, evaluate and save the models listed in a config.

Usage:  uv run python -m flowtok.run_baselines configs/default.yaml [--seed N | --seed-index I] [--models b3 ...]

For each model in cfg["models"]:
    1. train the final model (run) and predict the split cfg["split"];
    2. evaluate the predictions with the shared metrics (overall and per subgroup);
    3. save metrics, model and predictions, and add a row to results/summary.csv.

Each model runs in its own Python process. On macOS, torch (B2) and LightGBM (B4) each
ship their own copy of OpenMP, and loading both in the same process can crash it
(segmentation fault). Separate processes avoid the conflict, and a crash of one model
does not stop the others.
"""

import argparse
import json
import multiprocessing as mp
import random
import subprocess
import time
from datetime import datetime

import numpy as np

from flowtok import config, data, db, evaluation, models, paths


def parse_args(argv=None):
    """Command-line arguments. `argv=None` means the real command line (used by the tests too)."""
    parser = argparse.ArgumentParser(
        description="Train, evaluate and save the models listed in a config.",
    )
    parser.add_argument("config", help="path of the YAML config, e.g. configs/quick.yaml")
    seed = parser.add_mutually_exclusive_group()
    seed.add_argument("--seed", type=int, help="seed for this run (overrides the config)")
    seed.add_argument(
        "--seed-index",
        type=int,
        help="use the i-th seed of the config list `seeds` (for job arrays: 0, 1, ...)",
    )
    parser.add_argument("--models", nargs="+", help="run only these models of the config")
    return parser.parse_args(argv)


def resolve_seed(cfg, args):
    """The seed of this run: --seed, else seeds[--seed-index], else None (models use their defaults)."""
    if args.seed is not None:
        return args.seed
    if args.seed_index is not None:
        if not 0 <= args.seed_index < len(cfg["seeds"]):
            raise SystemExit(
                f"--seed-index {args.seed_index} out of range: the config has {len(cfg['seeds'])} seeds"
            )
        return cfg["seeds"][args.seed_index]
    return None


def run_dirs(cfg):
    """Output folders of this run; with a seed, one subfolder per seed (seed_<k>)."""
    name, split = cfg["name"], cfg["split"]
    sub = [] if cfg["seed"] is None else [f"seed_{cfg['seed']}"]
    return {
        "metrics": paths.METRICS_DIR.joinpath(name, split, *sub),
        "models": paths.MODELS_DIR.joinpath(name, *sub),
        "predictions": paths.PREDICTIONS_DIR.joinpath(name, split, *sub),
    }


def model_config(cfg, m):
    """Config block of model m, with the seed and the training size of this run if the model uses them."""
    block = config.model_block(cfg, m)
    defaults = getattr(models.get(m), "DEFAULTS", {})
    if cfg["seed"] is not None and "seed" in defaults:
        block["seed"] = cfg["seed"]
    return block


def git_commit():
    """Short hash of the current git commit (to trace every result back to its code), or None."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=paths.PROJECT_ROOT,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_model(cfg, m):
    """Train, evaluate and save one model. Runs in a separate process (see module docstring)."""
    split = cfg["split"]
    dirs = run_dirs(cfg)
    metrics_dir, model_dir, predictions_dir = dirs["metrics"], dirs["models"], dirs["predictions"]
    block = model_config(cfg, m)
    if (
        cfg["seed"] is not None
    ):  # Python and NumPy randomness (torch and LightGBM get the seed from block)
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])

    t0 = time.time()
    con = db.connect()
    db.register_prepared(con)
    db.register_encoded(con)
    thresholds = evaluation.robust_thresholds(con, data.load_meta())

    pred_table, info, extras = models.get(m).run(con, block, split, model_dir)
    print("  evaluating ...", flush=True)
    result = evaluation.evaluate(con, pred_table, split, thresholds)
    overall = result.iloc[0]

    # metrics
    result.to_csv(metrics_dir / f"{m}_subgroups.csv", index=False)
    for extra_name, table in extras.items():
        table.to_csv(metrics_dir / f"{m}_{extra_name}.csv", index=False)
    summary = {
        **{k: float(overall[k]) for k in evaluation.METRICS},
        "seed": cfg["seed"],
        "train_size": block.get("train_size"),
        "git_commit": git_commit(),
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_flows": int(overall["n"]),
        "robust_rmse_thresholds": thresholds,
        **info,
    }
    with open(metrics_dir / f"{m}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # predictions (not committed): saved only with "save_predictions": true in the config
    if cfg.get("save_predictions", False):
        out = (predictions_dir / f"{m}.parquet").as_posix()
        con.execute(
            f"COPY (SELECT flow_id, t_start, pred FROM {pred_table}) TO '{out}' (FORMAT parquet)"
        )

    print(result.round(3).to_string(index=False))
    print(f"({time.time() - t0:.0f} s)", flush=True)


def main():
    """Command line: train and evaluate the models of a config (one seed per call) and save metrics,
    models and predictions.
    """
    args = parse_args()
    cfg = config.load(args.config)
    if args.models:
        unknown = [m for m in args.models if m not in cfg["models"]]
        if unknown:
            raise SystemExit(f"--models {unknown} not in the config models {cfg['models']}")
        cfg["models"] = args.models
    cfg["seed"] = resolve_seed(cfg, args)
    name, split = cfg["name"], cfg["split"]
    if not cfg["models"]:
        raise SystemExit('No models to run: add a "models" list to the config.')
    print(
        f"Run '{name}' | split: {split} | models: {cfg['models']} | seed: {cfg['seed']}"
        f" | train_size: {cfg['train_size'] or 'train_enc'}"
    )
    if split == "test":
        print("\n" + "!" * 78)
        print("  WARNING: evaluating on the TEST split. Use it once, at the end of the project,")
        print("  with frozen configs: choices made after looking at it bias the final result.")
        print("!" * 78 + "\n")
    if not (paths.ENC_DIR / f"{split}_enc.parquet").exists():
        raise SystemExit(
            f"data/encoded/{split}_enc.parquet not found: run `python -m flowtok.prepare`."
        )
    try:
        data.check_current(f"{split}_enc", data.load_meta())
    except ValueError as e:
        raise SystemExit(str(e)) from None

    dirs = run_dirs(cfg)
    metrics_dir = dirs["metrics"]
    for d in (metrics_dir, dirs["predictions"]):
        d.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # one fresh Python process per model ("spawn": nothing is inherited from this process)
    ctx = mp.get_context("spawn")
    failed = []
    for m in cfg["models"]:
        print(f"\n=== {m} ===", flush=True)
        p = ctx.Process(target=run_model, args=(cfg, m))
        p.start()
        p.join()
        if p.exitcode != 0:
            reason = (
                "crashed (segmentation fault)"
                if p.exitcode == -11
                else f"failed (exit code {p.exitcode})"
            )
            print(f"  !! {m} {reason}: no results saved for this model.", flush=True)
            failed.append(m)

    print(f"\nMetrics in {metrics_dir}")
    # summary.csv is not rebuilt here: parallel jobs would overwrite each other (issue #14)
    print(
        f"{paths.SUMMARY_FILE} not updated. When all jobs have finished, rebuild it once with:\n"
        "  uv run python -m flowtok.summarize"
    )
    if failed:
        raise SystemExit(f"\nModels that did not finish: {failed}")


if __name__ == "__main__":
    main()
