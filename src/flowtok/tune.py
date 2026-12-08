"""Hyperparameter search on the tune set (tune_enc), never on validation.

Usage:  uv run python -m flowtok.tune configs/<config>.yaml

Runs the search of every model listed in cfg["tuning"] (B2: lambda grid; B3: training curves
with early stopping; B4: grid over LightGBM parameters) and writes one table per model in
results/tuning/<name>/. The chosen values are then copied by hand into the config.
"""

import argparse

from flowtok import config, models, paths


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter search on the tune set.")
    parser.add_argument("config", help="path of the YAML config with a `tuning` block")
    cfg = config.load(parser.parse_args().config)
    tuning = cfg.get("tuning", {})
    if not tuning:
        raise SystemExit(
            'Nothing to tune: add a "tuning" block to the config (see configs/default.json).'
        )

    out_dir = paths.TUNING_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for m, settings in tuning.items():
        module = models.get(m)
        if not hasattr(module, "tune"):
            raise SystemExit(f"Model '{m}' has no hyperparameter search.")
        print(f"\n=== tuning {m} ===")
        table = module.tune(cfg.get(m, {}), {**settings, "out_dir": str(out_dir)})
        table.to_csv(out_dir / f"{m}.csv", index=False)
        if (
            len(table) <= 30
        ):  # small grids (B2, B4): show them; long tables (B3 curves): only the file
            print(table.to_string(index=False))
        else:
            print(f"  {len(table)} rows saved to {out_dir / f'{m}.csv'}")
    print(f"\nTables in {out_dir}")


if __name__ == "__main__":
    main()
