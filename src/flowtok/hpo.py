"""Hyperparameter search with Optuna on the tune set (tune_enc), never on validation.

Usage:  uv run python -m flowtok.hpo configs/b3_hpo.yaml --n-trials 20

The `hpo` block of the config gives the model, the training settings (max_epochs, seed) and the
search space. Every trial trains the model on train_enc with the proposed hyperparameters and
returns the best tune MAE; trials clearly worse than the median of the previous ones
at the same epoch are stopped early (pruning). The study is stored in a file, so a search can be
resumed and several jobs can work on the same study (give each job its own --sampler-seed).
Outputs in results/tuning/<name>/: optuna_trials.csv (all trials) and optuna.log (the study).
"""

import argparse
from pathlib import Path

import optuna
from optuna.storages import JournalStorage

try:  # Optuna >= 4
    from optuna.storages.journal import JournalFileBackend
except ImportError:  # older versions
    from optuna.storages import JournalFileStorage as JournalFileBackend

from flowtok import config, models, paths


def suggest(trial, space):
    """Ask Optuna for one value of every hyperparameter in the search space of the config."""
    params = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False))
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False))
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
        else:
            raise SystemExit(f"Unknown type '{kind}' for '{name}': use float, int or categorical.")
    return params


def check_study_size(study, n_train):
    """A resumed study must rank trials trained on the same sample size."""
    for trial in study.get_trials(deepcopy=False):
        previous = trial.user_attrs.get("n_train_flows")
        if previous is not None and previous != n_train:
            raise SystemExit(
                f"Trial {trial.number} used {previous:,} training flows. This run uses {n_train:,}. "
                "Choose a different experiment name for the new sample."
            )


def main():
    """Command line: run Optuna trials for the model of the `hpo` block, storing the study under
    results/tuning/<name>/.
    """
    parser = argparse.ArgumentParser(description="Hyperparameter search with Optuna on tune_enc.")
    parser.add_argument("config", help="path of the YAML config with an `hpo` block")
    parser.add_argument("--n-trials", type=int, default=10, help="trials run by this process")
    parser.add_argument("--sampler-seed", type=int, help="overrides hpo.sampler_seed (one per job)")
    parser.add_argument(
        "--storage", type=Path, help="study file (default: results/tuning/<name>/optuna.log)"
    )
    args = parser.parse_args()

    cfg = config.load(args.config)
    hpo = cfg.get("hpo")
    if not hpo:
        raise SystemExit(
            "Nothing to search: add an `hpo` block to the config (see configs/b3_hpo.yaml)."
        )
    m = hpo["model"]
    module = models.get(m)
    if not hasattr(module, "hpo_objective"):
        raise SystemExit(f"Model '{m}' has no hpo_objective.")

    out_dir = paths.TUNING_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    storage_file = args.storage or out_dir / "optuna.log"
    sampler_seed = (
        args.sampler_seed if args.sampler_seed is not None else int(hpo.get("sampler_seed", 0))
    )

    study = optuna.create_study(
        study_name=cfg["name"],
        storage=JournalStorage(JournalFileBackend(str(storage_file))),
        load_if_exists=True,  # resume the study if the file already exists
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=sampler_seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=int(
                hpo.get("prune_after_trials", 5)
            ),  # no pruning in the first trials
            n_warmup_steps=int(hpo.get("prune_after_epochs", 10)),  # nor in the first epochs
        ),
    )
    # a different seed when resuming, so the sampler does not propose the same values again
    study.sampler = optuna.samplers.TPESampler(seed=sampler_seed + len(study.trials))
    block = config.model_block(cfg, m)
    objective = module.hpo_objective(block, hpo)
    n_train = objective.n_train_flows
    check_study_size(study, n_train)
    print(f"  training flows: {n_train:,} (train_size: {block.get('train_size') or 'train_enc'})")

    def run_trial(trial):
        """Train one configuration proposed by Optuna and return its best tune MAE."""
        trial.set_user_attr("n_train_flows", n_train)
        params = suggest(trial, hpo["search_space"])
        print(f"\n=== trial {trial.number}: {params} ===", flush=True)

        def report(epoch, row):  # called by fit after every epoch
            """Report the tune MAE of one epoch to Optuna and stop the trial if it is pruned."""
            trial.report(row["tune_mae"], step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        value, history = objective(params, report)
        best = min(history, key=lambda r: r["tune_mae"])
        trial.set_user_attr("best_epoch", best["epoch"])
        trial.set_user_attr("stopped_epoch", history[-1]["epoch"])
        return value

    study.optimize(run_trial, n_trials=args.n_trials)

    table = study.trials_dataframe()
    table.to_csv(out_dir / "optuna_trials.csv", index=False)
    done = table[table["state"] == "COMPLETE"].sort_values("value")
    columns = ["number", "value", "user_attrs_best_epoch", "user_attrs_stopped_epoch"] + [
        c for c in table.columns if c.startswith("params_")
    ]
    print(f"\n{len(done)} completed trials out of {len(table)}; best 5 (value = tune MAE):")
    print(done[columns].head(5).to_string(index=False))
    print(f"\nTrials in {out_dir / 'optuna_trials.csv'}; study in {storage_file}")


if __name__ == "__main__":
    main()
