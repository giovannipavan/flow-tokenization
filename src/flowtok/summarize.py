"""Rebuild results/summary.csv from the metric files of all runs.

Usage:  uv run python -m flowtok.summarize

Every run writes its metrics to results/metrics/<run>/<split>/[seed_<k>/]<model>.json. This module
reads all of them and writes summary.csv from scratch, with one row per run, split, model and seed.
Rebuilding (instead of appending one row per run) is safe when many jobs finish at the same time:
each job only writes its own folder, and summary.csv is replaced in one step.
"""

import json
import os

import pandas as pd

from flowtok import evaluation, paths

COLUMNS = [
    "run",
    "split",
    "model",
    "seed",
    "description",
    *evaluation.METRICS,
    "n_params",
    "train_time_s",
    "git_commit",
    "date",
]


def collect(metrics_dir=None):
    """One row per metrics file <model>.json under results/metrics/."""
    metrics_dir = metrics_dir or paths.METRICS_DIR
    rows = []
    for path in sorted(metrics_dir.rglob("*.json")):
        if path.name == "config.json":
            continue
        parts = path.relative_to(metrics_dir).parts  # (run, split, [seed_k], model.json)
        if len(parts) == 3:
            run, split, seed = parts[0], parts[1], "default"
        elif len(parts) == 4 and parts[2].startswith("seed_"):
            run, split, seed = parts[0], parts[1], parts[2].removeprefix("seed_")
        else:
            continue  # files in other places are not results of run_baselines
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        rows.append(
            {
                "run": run,
                "split": split,
                "model": path.stem,
                "seed": seed,
                "description": content.get("model", path.stem),
                **{k: content.get(k) for k in evaluation.METRICS},
                "n_params": content.get("n_params"),
                "train_time_s": content.get("train_time_s"),
                "git_commit": content.get("git_commit"),
                "date": content.get("date"),
            }
        )
    table = pd.DataFrame(rows, columns=COLUMNS)
    return table.sort_values(["run", "split", "model", "seed"], ignore_index=True)


def rebuild(metrics_dir=None, out=None):
    """Write summary.csv from scratch (to a temporary file first, then replace in one step)."""
    out = out or paths.SUMMARY_FILE
    table = collect(metrics_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    table.to_csv(tmp, index=False)
    os.replace(tmp, out)  # atomic: readers see the old or the new file, never half of it
    return table


def main():
    """Command line: rebuild results/summary.csv from the metric files and print it."""
    table = rebuild()
    print(table.to_string(index=False))
    print(f"\n{len(table)} rows in {paths.SUMMARY_FILE}")


if __name__ == "__main__":
    main()
