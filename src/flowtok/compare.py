"""Paired comparison of models over seeds (MAE overall and per subgroup).

Usage:  uv run python -m flowtok.compare --run default --models b3 b4 [--split val]

For two models A and B of the same run, the seeds run for both are paired and the difference
d_k = MAE_A,k - MAE_B,k is computed for every seed k. Reported per subgroup: mean and standard
deviation of each model's MAE, mean and standard deviation of the differences, the 95% confidence
interval of the mean difference (t distribution with n-1 degrees of freedom) and how many seeds
favour A (d_k < 0). Pairing removes the variability shared by the two models (same data, same
seed). With more than two models, all pairs are compared. The table is saved to
results/metrics/<run>/<split>/comparison.csv.
"""

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from flowtok import evaluation, paths


def load_seeds(run, split, metrics_dir=None):
    """MAE of every model, seed and subgroup from results/metrics/<run>/<split>/seed_<k>/."""
    base = (metrics_dir or paths.METRICS_DIR) / run / split
    parts = []
    for seed_dir in sorted(base.glob("seed_*")):
        seed = int(seed_dir.name.removeprefix("seed_"))
        for f in sorted(seed_dir.glob("*_subgroups.csv")):
            table = pd.read_csv(f)[["subgroup", "n", "mae"]]
            name = f.name.removesuffix("_subgroups.csv")
            table["model"] = name
            if name not in ("b0", "b1"):  # medians intentionally use the full eligible period
                info = json.loads((seed_dir / f"{name}.json").read_text())
                for key in ("n_train_flows", "n_tune_flows"):
                    table[key] = info.get(key)
            table["seed"] = seed
            parts.append(table)
    if not parts:
        raise SystemExit(f"No results with seeds in {base} (run with --seed or --seed-index).")
    return pd.concat(parts, ignore_index=True)


def paired(results, a, b):
    """Paired comparison of models a and b, one row per subgroup."""
    common = set(results.loc[results.model == a, "seed"]) & set(
        results.loc[results.model == b, "seed"]
    )
    if not common:
        raise SystemExit(f"No common seeds for {a} and {b}.")
    pair = results[results.model.isin([a, b]) & results.seed.isin(common)]
    for key in ("n_train_flows", "n_tune_flows"):
        if key in pair and pair[key].nunique() > 1:
            raise SystemExit(
                f"{a} and {b} have different {key} counts. Use a separate run name per sample."
            )
    if pair.groupby("subgroup")["n"].nunique().gt(1).any():
        raise SystemExit(
            f"{a} and {b} have different evaluation counts. Check the splits and subgroups."
        )
    wide = pair.pivot(index=["subgroup", "seed"], columns="model", values="mae")
    wide = wide[[a, b]].dropna()  # only the seeds run for both models
    rows = []
    for subgroup in evaluation.SUBGROUPS:
        if subgroup not in wide.index.get_level_values("subgroup"):
            continue
        w = wide.loc[subgroup]
        d = w[a] - w[b]
        n = len(d)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "subgroup": subgroup,
                "n_seeds": n,
                "mae_a_mean": w[a].mean(),
                "mae_a_std": w[a].std(ddof=1),
                "mae_b_mean": w[b].mean(),
                "mae_b_std": w[b].std(ddof=1),
                "diff_mean": d.mean(),
                "diff_std": d.std(ddof=1),
                "ci95_low": d.mean() - half,
                "ci95_high": d.mean() + half,
                "a_better": int((d < 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def main():
    """Command line: paired comparison of the models of one run over the seeds they share; writes
    comparison.csv.
    """
    parser = argparse.ArgumentParser(description="Paired comparison of models over seeds.")
    parser.add_argument("--run", required=True, help="run name, e.g. default")
    parser.add_argument("--split", default="val", help="val (default) or test")
    parser.add_argument("--models", nargs="+", help="models to compare (default: all found)")
    args = parser.parse_args()

    results = load_seeds(args.run, args.split)
    names = args.models or sorted(results["model"].unique())
    table = pd.concat([paired(results, a, b) for a, b in combinations(names, 2)], ignore_index=True)

    out = paths.METRICS_DIR / args.run / args.split / "comparison.csv"
    table.to_csv(out, index=False)
    overall = table[table["subgroup"] == "overall"]
    columns = [
        "model_a",
        "model_b",
        "n_seeds",
        "mae_a_mean",
        "mae_b_mean",
        "diff_mean",
        "diff_std",
        "ci95_low",
        "ci95_high",
        "a_better",
    ]
    print(f"Paired comparison, run '{args.run}', split {args.split} (MAE in ms, diff = A - B):")
    print(overall[columns].round(4).to_string(index=False))
    print(f"\nAll subgroups in {out}")


if __name__ == "__main__":
    main()
