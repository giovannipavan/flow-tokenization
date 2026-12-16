"""Plots of the training curves written by `flowtok.tune` (B3).

Usage:
    uv run python -m flowtok.plots results/metrics/b3/val/seed_*/b3_history.csv \
        --out results/figures/b3_training_curves.png

Training curves of B3: one b3_history.csv per seed (written by run_baselines), with train MAE
(dashed) and tune MAE (solid) per epoch; a dot marks the best epoch on tune (the weights that
are kept), an x the epoch where early stopping stopped training. The learning rate is shown below.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window: works on a cluster too
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from flowtok import paths  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: one per schedule, fixed order
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REQUIRED_COLUMNS = {"epoch", "lr", "train_mae", "tune_mae"}


def style(ax):
    """Apply the common style of the figures to an axis (no top/right spines, light horizontal grid)."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training_curves(csv_paths, out, ylim=None):
    """One b3_history.csv per seed: train/tune MAE per epoch, best epoch (dot), stop (cross), lr."""
    if len(csv_paths) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} history files per figure.")
    fig, (ax_mae, ax_lr) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 6.5), gridspec_kw={"height_ratios": [3, 1]}
    )
    for color, path in zip(COLORS, csv_paths, strict=False):
        path = Path(path)
        df = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise SystemExit(
                f"{path}: not a training history with tune MAE (missing columns {sorted(missing)})."
            )
        label = path.parent.name.replace("_", " ")  # results/.../seed_0/b3_history.csv -> "seed 0"
        best = df.loc[df["tune_mae"].idxmin()]  # weights kept by early stopping
        last = df.iloc[-1]  # epoch where training stopped
        ax_mae.plot(df["epoch"], df["tune_mae"], color=color, lw=1.5, label=f"{label}: tune MAE")
        ax_mae.plot(
            df["epoch"], df["train_mae"], color=color, lw=1.5, ls="--", label=f"{label}: train MAE"
        )
        ax_mae.plot(best["epoch"], best["tune_mae"], "o", ms=7, color=color)
        ax_mae.plot(last["epoch"], last["tune_mae"], "x", ms=8, mew=2, color=color)
        ax_lr.plot(df["epoch"], df["lr"], color=color, lw=1.5)

    ax_mae.plot([], [], "o", ms=7, color=TEXT_SECONDARY, label="best epoch (weights kept)")
    ax_mae.plot([], [], "x", ms=8, mew=2, color=TEXT_SECONDARY, label="stop")
    ax_mae.set_ylabel("MAE (ms)", color=TEXT)
    ax_mae.set_title(
        "B3 training curves: trained on train_enc, early stopping on tune_enc",
        color=TEXT,
        loc="left",
    )
    if ylim is not None:
        ax_mae.set_ylim(*ylim)
    ax_mae.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    ax_lr.set_ylabel("learning rate", color=TEXT)
    ax_lr.set_xlabel("epoch", color=TEXT)
    for ax in (ax_mae, ax_lr):
        style(ax)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Figure saved to {out}")


def main():
    """Command line: plot the train and tune MAE per epoch of B3 runs, marking the best and the
    stopping epoch.
    """
    parser = argparse.ArgumentParser(
        description="Plot the B3 training curves written by flowtok.tune."
    )
    parser.add_argument("csv", nargs="+", type=Path, help="b3_history.csv files, one per seed")
    parser.add_argument(
        "--out",
        type=Path,
        default=paths.PROJECT_ROOT / "results" / "figures" / "b3_training_curves.png",
        help="output image",
    )
    parser.add_argument("--patience", type=int, default=5, help="patience marked with an x")
    parser.add_argument(
        "--ylim", type=float, nargs=2, help="limits of the MAE axis, e.g. 1.49 1.72"
    )
    args = parser.parse_args()
    plot_training_curves(args.csv, args.out, args.ylim)


if __name__ == "__main__":
    main()
