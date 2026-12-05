"""Plots of the training curves written by `flowtok.tune` (B3).

Usage:
    uv run python -m flowtok.plots results/tuning/b3_epochs25_full/b3.csv \
        results/tuning/b3_epochs50_full/b3.csv --ylim 1.49 1.72

Top panel: train MAE (dashed) and tune MAE (solid) per epoch; thin lines are single seeds,
thick lines the mean over seeds; an x marks where early stopping with the given patience
would have stopped each seed. Bottom panel: learning rate (cosine schedule).
Works only on the per-epoch curves written by b3_mlp.tune (B2 and B4 write grid tables).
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
REQUIRED_COLUMNS = {"seed", "max_epochs", "epoch", "lr", "train_mae", "tune_mae"}


def early_stop_epoch(run, patience):
    """Epoch at which early stopping with this patience stops the run (None if it never stops)."""
    best, best_epoch = float("inf"), 0
    for epoch, mae in zip(run["epoch"], run["tune_mae"], strict=True):
        if mae < best:
            best, best_epoch = mae, epoch
        if epoch - best_epoch >= patience:
            return epoch
    return None


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_training_curves(csv_paths, out, patience=5, ylim=None):
    if len(csv_paths) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} curves files per figure.")
    fig, (ax_mae, ax_lr) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 6.5), gridspec_kw={"height_ratios": [3, 1]}
    )
    for color, path in zip(COLORS, csv_paths, strict=False):
        df = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise SystemExit(
                f"{path}: not a curves table from `flowtok.tune` (missing columns {sorted(missing)})."
            )
        label = f"{int(df['max_epochs'].iloc[0])} epochs"
        for _, run in df.groupby("seed"):
            ax_mae.plot(run["epoch"], run["tune_mae"], color=color, lw=1, alpha=0.35)
            ax_mae.plot(run["epoch"], run["train_mae"], color=color, lw=1, alpha=0.35, ls="--")
            stop = early_stop_epoch(run, patience)
            if stop is not None:
                y = run.loc[run["epoch"] == stop, "tune_mae"].iloc[0]
                ax_mae.plot(stop, y, marker="x", ms=8, mew=2, color=color, ls="none")
        mean = df.groupby("epoch")[["train_mae", "tune_mae", "lr"]].mean()
        ax_mae.plot(mean.index, mean["tune_mae"], color=color, lw=2, label=f"{label}: tune MAE")
        ax_mae.plot(
            mean.index, mean["train_mae"], color=color, lw=2, ls="--", label=f"{label}: train MAE"
        )
        ax_lr.plot(mean.index, mean["lr"], color=color, lw=2, label=label)

    ax_mae.plot(
        [], [], "x", ms=8, mew=2, color=TEXT_SECONDARY, label=f"early stop (patience {patience})"
    )
    ax_mae.set_ylabel("MAE (ms)", color=TEXT)
    ax_mae.set_title(
        "B3 training curves (thin: single seeds, thick: mean over seeds)", color=TEXT, loc="left"
    )
    if ylim is not None:
        ax_mae.set_ylim(*ylim)
    ax_mae.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    ax_lr.set_ylabel("learning rate", color=TEXT)
    ax_lr.set_xlabel("epoch", color=TEXT)
    ax_lr.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    for ax in (ax_mae, ax_lr):
        style(ax)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Figure saved to {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot the B3 training curves written by flowtok.tune."
    )
    parser.add_argument(
        "csv", nargs="+", type=Path, help="curves tables (results/tuning/<name>/b3.csv)"
    )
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
    plot_training_curves(args.csv, args.out, args.patience, args.ylim)


if __name__ == "__main__":
    main()
