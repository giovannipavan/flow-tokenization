"""Validation MAE of saved B3 models, split into flows with and without UNK (diagnostic only)."""

import sys

import numpy as np

from flowtok import data, infer
from flowtok.prepare import UNK


def main(paths):
    meta = data.load_meta()
    val = data.load_encoded("val_enc", meta)
    for path in paths:
        model, ckpt = infer.load_model(path)
        has_unk = (val[ckpt["id_columns"]].to_numpy() == UNK).any(axis=1)
        err = np.abs(infer.predict_flows(model, ckpt, val) - val[meta["target"]].to_numpy())
        print(
            f"{path}: all {err.mean():.4f} | no UNK {err[~has_unk].mean():.4f} | "
            f"with UNK {err[has_unk].mean():.3f} ({has_unk.mean():.2%} of flows) | "
            f"rule {'on' if ckpt.get('unk_to_rare') else 'off'}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
