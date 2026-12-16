"""Hyperparameter search on the tune set (tune_enc), never on validation.

Usage:  uv run python -m flowtok.tune configs/<config>.yaml

Runs the search of every model listed in cfg["tuning"] (B2: lambda grid; B3: training curves
with early stopping; B4: grid over LightGBM parameters) and writes one table per model in
results/tuning/<name>/. The chosen values are then copied by hand into the config.
"""

import argparse
import multiprocessing as mp

from flowtok import config, models, paths


def tune_model(name, model_cfg, settings, out_dir):
    """Load the model and run its search inside the child process."""
    module = models.get(name)
    if not hasattr(module, "tune"):
        raise SystemExit(f"Model '{name}' has no hyperparameter search.")
    table = module.tune(model_cfg, {**settings, "out_dir": str(out_dir)})
    table.to_csv(out_dir / f"{name}.csv", index=False)
    if len(table) <= 30:
        print(table.to_string(index=False))
    else:
        print(f"  {len(table)} rows saved to {out_dir / f'{name}.csv'}")


def main():
    """Command line: grid search of the `tuning` block on tune_enc, one process per model; writes
    results/tuning/<name>/.
    """
    parser = argparse.ArgumentParser(description="Hyperparameter search on the tune set.")
    parser.add_argument("config", help="path of the YAML config with a `tuning` block")
    cfg = config.load(parser.parse_args().config)
    tuning = cfg.get("tuning", {})
    if not tuning:
        raise SystemExit(
            'Nothing to tune: add a "tuning" block to the config (see configs/default.yaml).'
        )

    out_dir = paths.TUNING_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # As in run_baselines, keep PyTorch and LightGBM's OpenMP runtimes in separate processes.
    ctx = mp.get_context("spawn")
    for name, settings in tuning.items():
        print(f"\n=== tuning {name} ===", flush=True)
        block = config.model_block(cfg, name)
        process = ctx.Process(target=tune_model, args=(name, block, settings, out_dir))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise SystemExit(f"Tuning {name} failed (exit code {process.exitcode}).")
    print(f"\nTables in {out_dir}")


if __name__ == "__main__":
    main()
