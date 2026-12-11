"""Validation MAE of saved B4 models, split into flows with and without UNK (diagnostic only)."""

import sys

import lightgbm as lgb
import numpy as np

from flowtok import data
from flowtok.models import b4_lightgbm
from flowtok.prepare import UNK


def main(paths):
    meta = data.load_meta()
    val = data.load_encoded("val_enc", meta)
    cat, feat = b4_lightgbm.features(meta)
    has_unk = (val[cat].to_numpy() == UNK).any(axis=1)
    y = val[meta["target"]].to_numpy()
    for path in paths:
        pred = lgb.Booster(model_file=str(path)).predict(val[feat])
        err = np.abs(pred - y)
        print(
            f"{path}: all {err.mean():.4f} | no UNK {err[~has_unk].mean():.4f} | "
            f"with UNK {err[has_unk].mean():.3f} ({has_unk.mean():.2%} of flows)"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
