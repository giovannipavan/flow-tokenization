"""UNK rule check on the saved 10M B3 models, on the tune set only (Carmen, 11/12).

Rules: as_is (random UNK row), rare_or_zero (UNK -> RARE in tables that saw RARE in
training, zero vector elsewhere), zero (UNK -> zero vector everywhere).
"""

import numpy as np
import pandas as pd

from flowtok import data, infer, paths
from flowtok.models import b3_mlp
from flowtok.prepare import RARE, UNK

TRAIN_SIZE = 10_000_000
MODELS = [paths.MODELS_DIR / "lc_10m" / f"seed_{s}" / "b3.pt" for s in (0, 1, 2)]
RULES = ["as_is", "rare_or_zero", "zero"]


def tune_scores(model, ckpt, X, rtt, y, has_unk):
    """Tune MAE with the validation clipping: all flows and flows with at least one UNK."""
    x = b3_mlp.numeric_inputs(rtt, ckpt["mu"], ckpt["sigma"], ckpt["s_lin"])
    err = np.abs(np.maximum(b3_mlp.predict(model, X, x), -rtt) - y)
    return float(err.mean()), float(err[has_unk].mean()) if has_unk.any() else float("nan")


def main():
    meta = data.load_meta()
    _, first = infer.load_model(MODELS[0])
    cols, names = first["id_columns"], first["table_names"]

    tune = data.load_encoded("tune_enc", meta)
    X_tu = tune[cols].to_numpy(np.int32)
    rtt = tune["start_rtt"].to_numpy(np.float32)
    y = tune[meta["target"]].to_numpy(np.float32)
    has_unk = (X_tu == UNK).any(axis=1)
    share = pd.Series((X_tu == UNK).mean(axis=0), index=cols)
    print(f"tune flows: {len(y):,} | with at least one UNK: {has_unk.sum():,} ({has_unk.mean():.2%})")
    print("UNK share per column on tune:\n" + share[share > 0].round(4).to_string())

    train = data.load_encoded("train_enc", meta, TRAIN_SIZE)
    X_tr = train[cols].to_numpy(np.int32)
    print(f"\ntraining flows: {len(X_tr):,}")
    rare = {}
    for j, k in enumerate(names):
        rare[k] = rare.get(k, 0) + int((X_tr[:, j] == RARE).sum())
    print("RARE codes seen in training per embedding table:")
    print(pd.Series(rare).to_string())
    seen = {k for k, n in rare.items() if n > 0}
    del train, X_tr

    rows = []
    for path in MODELS:
        for rule in RULES:
            model, ckpt = infer.load_model(path)  # fresh weights for every rule
            X = X_tu.copy()
            for j, k in enumerate(names):
                if rule == "rare_or_zero" and k in seen:
                    X[X[:, j] == UNK, j] = RARE
                elif rule != "as_is":
                    model.emb[k].weight.data[UNK] = 0.0
            mae_all, mae_unk = tune_scores(model, ckpt, X, rtt, y, has_unk)
            rows.append({"seed": path.parent.name, "rule": rule, "tune_mae": mae_all, "tune_mae_unk": mae_unk})

    res = pd.DataFrame(rows)
    print("\n" + res.pivot(index="seed", columns="rule", values=["tune_mae", "tune_mae_unk"]).round(4).to_string())
    print("\nmean over seeds:\n" + res.groupby("rule")[["tune_mae", "tune_mae_unk"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
