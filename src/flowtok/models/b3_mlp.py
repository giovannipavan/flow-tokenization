"""B3 - MLP on the non-tokenized inputs, trained with an L1 loss.

    inputs  : 13 integer codes id_* + start_rtt (the same inputs as B2 and B4)
    codes   : one embedding table per vocabulary (d numbers per value); with shared tables the
              server and client columns of a site or an L2 prefix use the same table
    start_rtt: two encodings of the same number, side by side:
              x_log = (log(start_rtt) - mu) / sigma   and   x_lin = start_rtt / s_lin
    network : [embeddings, x_log, x_lin] -> Linear(hidden) -> ReLU -> ... -> Linear(1)
    output  : prediction of delta_rtt, clipped from below at -start_rtt (end_rtt >= 0)

Why two encodings of start_rtt: for flows whose start_rtt was measured during a short spike,
delta_rtt is about -(start_rtt - typical RTT), i.e. linear in start_rtt but exponential in its
logarithm. With the logarithm alone, a ReLU network extrapolates this tail differently for each
seed; the linear encoding (same information) makes it a single weight and stabilizes training.

Why the clipping: end_rtt cannot be negative, so delta_rtt >= -start_rtt. Replacing a
prediction p < -start_rtt by -start_rtt can only reduce the absolute error. In practice it
changes a few tens of predictions per million.

The untrained model predicts the median of the training data for every flow (output weights at
zero, bias at the median), like B0. mu, sigma and s_lin are estimated on train_enc only.

The final model is trained on train_enc with AdamW and a cosine learning-rate schedule over at most
max_epochs = 50 epochs; the tune MAE is checked after every epoch, training stops after patience = 10
epochs without improvement and the weights of the best epoch are kept (best checkpoint). tune_enc is
used only for this choice, never for training. Architecture chosen on tune_enc (notebook
scratch/baselineB3.ipynb): one hidden layer of 256 units, d = 8, shared server/client tables.
The seed changes the initial weights and the order of the batches.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from flowtok import data, evaluation, paths
from flowtok.models import b2_linear  # load, rtt_transform, apply_rtt (same log transform as B2)
from flowtok.prepare import RARE, UNK

DEFAULTS = {
    "d": 8,  # embedding dimension
    "hidden": [256],  # widths of the hidden layers
    "shared_tables": True,  # one table per vocabulary (site and L2 prefix shared by server and client)
    "lin_rtt": True,  # add start_rtt / s_lin next to the standardized log
    "lin_quantile": 0.99,  # s_lin = this quantile of start_rtt on train_enc
    "init": "he",  # "he" (Kaiming normal) or "default" (PyTorch default) for the hidden layers
    "lr": 3e-3,  # initial learning rate of Adam, decayed to ~0 with a cosine schedule
    "weight_decay": 0.0,  # AdamW decoupled weight decay (0 = same as Adam)
    "max_epochs": 50,  # maximum number of epochs and length of the cosine schedule
    "patience": 10,  # stop after this many epochs without improvement of the tune MAE
    "batch": 4096,
    "clip": True,  # prediction >= -start_rtt
    "unk": "rare_or_zero",  # unseen values: RARE row if the table saw RARE in training, else zero vector ("as_is": own untrained row)
    "seed": 0,
    "train_size": None,  # None: train_enc; integer or "all": nested sample (data.load_encoded)
}


def device():
    """GPU if available (results then differ slightly from CPU runs), otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("FLOWTOK_REQUIRE_CUDA") == "1":
        raise RuntimeError("This job requires CUDA, but PyTorch cannot access a GPU.")
    return torch.device("cpu")


# =============================================================================
# Model
# =============================================================================


def table_names(meta, shared):
    """Name of the embedding table used by each id_* column, in the order of meta["id_columns"].

    Separate tables: one per column. Shared tables: one per vocabulary, so the server and client
    columns of a site (or of an L2 prefix) use the same table. The two columns still enter the
    hidden layer at different positions, so the roles stay distinguishable.
    """
    columns = [c.removeprefix("id_") for c in meta["id_columns"]]
    if not shared:
        return columns
    vocab = data.load_vocabularies()
    column_vocab = {c: name for name, cols in vocab["columns"].items() for c in cols}
    return [column_vocab[c] for c in columns]


def unk_to_rare(X, names):
    """Per column: True if its embedding table saw RARE in training (UNK will use the RARE row),
    False otherwise (UNK will use a zero vector). Shared tables count all their columns."""
    seen = {}
    for j, k in enumerate(names):
        seen[k] = seen.get(k, False) or bool((X[:, j] == RARE).any())
    return [seen[k] for k in names]


class MLP(nn.Module):
    def __init__(
        self, n_codes, d, hidden, initial_output, table_names, n_num, init="he", unk_to_rare=None
    ):
        super().__init__()
        size = dict(zip(table_names, n_codes, strict=True))  # shared columns have the same size
        self.table_names = list(table_names)
        self.emb = nn.ModuleDict({k: nn.Embedding(size[k], d) for k in dict.fromkeys(table_names)})

        layers, width_in = [], len(table_names) * d + n_num
        for width in hidden:
            layers += [nn.Linear(width_in, width), nn.ReLU()]
            width_in = width
        self.body = nn.Sequential(*layers)
        if init == "he":  # N(0, 2 / n_in), bias at zero
            for layer in self.body:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)

        self.out = nn.Linear(width_in, 1)  # starts as B0: weights 0, bias = median
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, initial_output)
        # unseen values (UNK): None -> own row (as before); else per column True -> RARE row, False -> zero
        self.unk_rule = unk_to_rare is not None
        flags = unk_to_rare if self.unk_rule else [False] * len(self.table_names)
        self.register_buffer("unk_to_rare", torch.tensor(flags, dtype=torch.bool), persistent=False)
        # Pack the small tables in field order for one lookup. Repeated fields still
        # use the same parameter, so autograd adds both gradients to the shared table.
        offsets = torch.tensor([0, *n_codes]).cumsum(0)
        self.register_buffer("offsets", offsets[:-1], persistent=False)
        self.register_buffer("sizes", torch.tensor(n_codes), persistent=False)
        self.register_buffer("zero", torch.zeros(1, d), persistent=False)
        unknown = torch.where(self.unk_to_rare, self.offsets + RARE, offsets[-1])
        self.register_buffer("unknown", unknown, persistent=False)

    def forward(self, x_cat, x_num):
        """x_cat: (B, 13) integer codes; x_num: (B, n_num) continuous inputs."""
        # Invalid field codes must fail instead of indexing the next field's table.
        ids = torch.where((x_cat >= 0) & (x_cat < self.sizes), x_cat + self.offsets, -1)
        if self.unk_rule:
            ids = torch.where(x_cat == UNK, self.unknown, ids)
        weights = torch.cat([self.emb[k].weight for k in self.table_names] + [self.zero])
        fields = nn.functional.embedding(ids, weights).flatten(1)
        h = self.body(torch.cat((fields, x_num), dim=1))
        return self.out(h).squeeze(1)


def numeric_inputs(rtt, mu, sigma, s_lin):
    """(N, 1) with the standardized log only, or (N, 2) with the linear encoding as well."""
    cols = [b2_linear.apply_rtt(rtt, mu, sigma)]
    if s_lin is not None:
        cols.append(rtt / s_lin)
    return np.column_stack(cols).astype(np.float32)


# =============================================================================
# Training and prediction
# =============================================================================


@torch.inference_mode()
def predict(model, X, x, block=None):
    """Predict from arrays or resident tensors. Copy the small output to the CPU once.

    The block size can be set by the model (predict_block): smaller for the transformer."""
    block = block or getattr(model, "predict_block", 500_000)
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(X), block):
        Xb = torch.as_tensor(X[i : i + block], device=dev)
        xb = torch.as_tensor(x[i : i + block], device=dev)
        out.append(model(Xb, xb))
    return torch.cat(out).cpu().numpy()


def mae(pred, y):
    """Mean absolute error of numpy arrays."""
    return float(np.abs(pred - y).mean())


def clipped_mae(model, X, x, y, lower=None):
    """MAE of the predictions clipped from below at `lower` (-start_rtt), as on validation."""
    pred = predict(model, X, x)
    if lower is not None:
        pred = np.maximum(pred, lower)
    return mae(pred, y)


def fit(
    X,
    x,
    y,
    n_codes,
    names,
    cfg,
    initial_output,
    tune_data=None,
    patience=None,
    checkpoint=None,
    on_epoch=None,
    n_check=500_000,
    print_every=5,
    build_model=None,
):
    """Train the MLP (AdamW, L1 loss, cosine schedule over cfg["max_epochs"] epochs.

    Without tune_data: train for exactly cfg["max_epochs"] epochs and keep the last model.
    With tune_data = (X_tune, x_tune, y_tune): after every epoch compute the MAE on a fixed sample
    of n_check training flows and on the tune set, keep the weights of the epoch with the lowest
    tune MAE (saved to `checkpoint` if given) and stop after `patience` epochs without improvement.
    An optional 4th element is the lower bound of the tune predictions (-start_rtt), applied as on validation.
    on_epoch(epoch, row), if given, is called after every epoch with that epoch's history row; it
    may raise an exception to stop the training (used by flowtok.hpo to prune bad trials).

    Returns (model, history): history has one dict per epoch (epoch, lr, train_loss_running,
    train_mae, tune_mae, time_s); with tune_data the model is the best one.
    """
    dev = device()
    torch.manual_seed(int(cfg["seed"]))  # initial weights and batch order
    rule = unk_to_rare(X, names) if cfg.get("unk") == "rare_or_zero" else None
    if build_model is None:
        model = MLP(
            n_codes,
            int(cfg["d"]),
            list(cfg["hidden"]),
            initial_output,
            names,
            n_num=x.shape[1],
            init=cfg["init"],
            unk_to_rare=rule,
        )
    else:  # another architecture with the same inputs and training (e.g. B5)
        model = build_model(n_codes, names, x.shape[1], initial_output, rule, cfg)
    model = model.to(dev)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=float(cfg["weight_decay"]),
        fused=True if dev.type == "cuda" else None,
    )
    epochs = int(cfg["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Keep the original int32 codes. Only the packed lookup indices need int64.
    Xt = torch.as_tensor(X, device=dev).contiguous()
    xt = torch.as_tensor(x, device=dev)
    yt = torch.as_tensor(y, device=dev)
    n, batch = len(yt), int(cfg["batch"])

    if tune_data is not None:
        X_tu, x_tu, y_tu, *rest = tune_data
        lower_tu = rest[0] if rest else None  # -start_rtt of the tune flows if clipping
        # fixed sample of the training set for the train MAE (same flows at every epoch)
        check = np.random.default_rng(0).choice(n, size=min(n_check, n), replace=False)
        check_idx = torch.as_tensor(check, device=dev)
        X_ck, x_ck, y_ck = Xt[check_idx], xt[check_idx], y[check]
        X_tu = torch.as_tensor(X_tu, device=dev).contiguous()
        x_tu = torch.as_tensor(x_tu, device=dev)
    history = []
    best_mae, best_epoch, best_state = float("inf"), 0, None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        order = torch.randperm(n, device=dev)
        total = torch.zeros((), device=dev, dtype=torch.float64)
        for i in range(0, n, batch):
            idx = order[i : i + batch]
            loss = (model(Xt[idx], xt[idx]) - yt[idx]).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total.add_(loss.detach(), alpha=len(idx))
        scheduler.step()

        # Reading a CUDA scalar inside the batch loop synchronizes the CPU and GPU.
        row = {"epoch": epoch, "lr": lr_now, "train_loss_running": total.item() / n}
        if tune_data is not None:
            row["train_mae"] = mae(predict(model, X_ck, x_ck), y_ck)
            row["tune_mae"] = clipped_mae(model, X_tu, x_tu, y_tu, lower_tu)
            if row["tune_mae"] < best_mae:
                best_mae, best_epoch = row["tune_mae"], epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if checkpoint is not None:
                    torch.save({k: v.cpu() for k, v in best_state.items()}, checkpoint)
        row["time_s"] = round(time.time() - t0, 4)
        history.append(row)

        if tune_data is not None or epoch % print_every == 0 or epoch == epochs:
            tune_txt = (
                f" | train_mae = {row['train_mae']:.4f} | tune_mae = {row['tune_mae']:.4f}"
                if tune_data is not None
                else ""
            )
            print(
                f"    epoch {epoch:2d} | lr = {lr_now:.1e} | running loss = {row['train_loss_running']:.4f}"
                f"{tune_txt} | {row['time_s']:.1f} s",
                flush=True,
            )
        if on_epoch is not None:
            on_epoch(epoch, row)  # e.g. Optuna pruning; may raise to stop the training

        if tune_data is not None and patience is not None and epoch - best_epoch >= patience:
            print(f"    early stop: no improvement since epoch {best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)  # weights of the best epoch on tune
    return model, history


# =============================================================================
# Final model (used by run_baselines)
# =============================================================================


def run(con, cfg, split, model_dir, build_model=None, tag="b3", label="B3 MLP (L1)", defaults=None):
    """Final model: trained on train_enc with early stopping on tune_enc, best checkpoint kept.

    build_model, tag, label and defaults let another architecture (B5) reuse this protocol."""
    cfg = {**(defaults or DEFAULTS), **cfg}
    meta = data.load_meta()
    n_codes = data.n_codes_per_column(meta)
    names = table_names(meta, cfg["shared_tables"])
    value_map = pd.read_parquet(paths.ENC_DIR / "value_map.parquet").to_dict("list")

    print(f"  loading train_enc, tune_enc and {split}_enc ...", flush=True)
    _, X_tr, rtt_tr, y_tr = b2_linear.load("train_enc", meta, cfg.get("train_size"))
    _, X_tu, rtt_tu, y_tu = b2_linear.load("tune_enc", meta)
    row_ev, X_ev, rtt_ev, _ = b2_linear.load(f"{split}_enc", meta)

    # transformations of start_rtt and initial output: estimated on train_enc only
    mu, sigma = b2_linear.rtt_transform(rtt_tr)
    s_lin = float(np.quantile(rtt_tr, cfg["lin_quantile"])) if cfg["lin_rtt"] else None
    x_tr = numeric_inputs(rtt_tr, mu, sigma, s_lin)
    x_tu = numeric_inputs(rtt_tu, mu, sigma, s_lin)
    x_ev = numeric_inputs(rtt_ev, mu, sigma, s_lin)
    initial = float(np.median(y_tr))  # untrained model = B0

    print(
        f"  training up to {int(cfg['max_epochs'])} epochs (patience {int(cfg['patience'])}) "
        f"on {len(y_tr):,} flows, early stopping on tune_enc ({len(y_tu):,} flows) "
        f"(device: {device()}, seed {cfg['seed']}) ...",
        flush=True,
    )
    t0 = time.time()
    model, history = fit(
        X_tr,
        x_tr,
        y_tr,
        n_codes,
        names,
        cfg,
        initial,
        tune_data=(X_tu, x_tu, y_tu, -rtt_tu if cfg["clip"] else None),
        patience=int(cfg["patience"]),
        build_model=build_model,
    )
    train_time = time.time() - t0
    best = min(history, key=lambda r: r["tune_mae"])
    stopped_epoch = history[-1]["epoch"]
    print(
        f"  best epoch {best['epoch']} (tune MAE {best['tune_mae']:.4f}), "
        f"stopped after epoch {stopped_epoch}; trained in {train_time:.0f} s",
        flush=True,
    )

    print(f"  predicting on {split}_enc with the best checkpoint ...", flush=True)
    pred = predict(model, X_ev, x_ev)
    n_clipped = int((pred < -rtt_ev).sum())
    if cfg["clip"]:
        pred = np.maximum(pred, -rtt_ev)  # end_rtt >= 0
    table = evaluation.register_numpy_predictions(con, split, row_ev, pred, f"pred_{tag}")

    checkpoint = {
        "best_epoch": best["epoch"],
        "stopped_epoch": stopped_epoch,
        "best_tune_mae": best["tune_mae"],
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "n_codes": n_codes,
            "table_names": names,
            "mu": mu,
            "sigma": sigma,
            "s_lin": s_lin,
            "id_columns": meta["id_columns"],
            "value_map": value_map,
            "unk_to_rare": model.unk_to_rare.tolist() if model.unk_rule else None,
            "cfg": cfg,
            **checkpoint,
        },
        model_dir / f"{tag}.pt",
    )

    info = {
        "model": label,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "train_time_s": round(train_time, 1),
        "n_train_flows": int(len(y_tr)),
        "n_tune_flows": int(len(y_tu)),
        **checkpoint,
        "device": str(device()),
        "s_lin": s_lin,
        "n_clipped": n_clipped,
        **cfg,
    }
    return table, info, {"history": pd.DataFrame(history)}


# =============================================================================
# Training curves on the tune set (used by flowtok.tune)
# =============================================================================


def load_tuning_data(cfg):
    """train_enc and tune_enc ready for `fit`, with the start_rtt transformations fitted on train_enc."""
    meta = data.load_meta()
    _, X_tr, rtt_tr, y_tr = b2_linear.load("train_enc", meta, cfg.get("train_size"))
    _, X_tu, rtt_tu, y_tu = b2_linear.load("tune_enc", meta)
    mu, sigma = b2_linear.rtt_transform(rtt_tr)
    s_lin = float(np.quantile(rtt_tr, cfg["lin_quantile"])) if cfg["lin_rtt"] else None
    return {
        "meta": meta,
        "n_codes": data.n_codes_per_column(meta),
        "X": X_tr,
        "x": numeric_inputs(rtt_tr, mu, sigma, s_lin),
        "y": y_tr,
        "tune": (
            X_tu,
            numeric_inputs(rtt_tu, mu, sigma, s_lin),
            y_tu,
            -rtt_tu if cfg["clip"] else None,
        ),
        "initial": float(np.median(y_tr)),  # untrained model = median of train_enc
    }


def tune(cfg, settings):
    """Train on train_enc and evaluate on tune_enc after every epoch, with early stopping.

    settings (the `tuning: b3:` block of the config):
        seeds       one training per seed (default: [cfg seed])
        out_dir     set by flowtok.tune: where the best checkpoint of each seed is saved

    Returns one row per seed and epoch (seed, max_epochs, epoch, lr, train_loss_running,
    train_mae, tune_mae, time_s): the curves used to choose the number of epochs.
    """
    cfg = {**DEFAULTS, **cfg}
    print("  loading train_enc and tune_enc ...", flush=True)
    d = load_tuning_data(cfg)
    names = table_names(d["meta"], cfg["shared_tables"])

    max_epochs = int(cfg["max_epochs"])  # same settings as the final model (block b3 of the config)
    patience = int(cfg["patience"])
    out_dir = settings.get("out_dir")

    rows = []
    for seed in settings.get("seeds", [cfg["seed"]]):
        run_cfg = {**cfg, "seed": int(seed)}
        checkpoint = Path(out_dir) / f"b3_seed{seed}_best.pt" if out_dir else None
        print(f"\n  seed {seed}: up to {max_epochs} epochs, patience {patience}", flush=True)
        _, history = fit(
            d["X"],
            d["x"],
            d["y"],
            d["n_codes"],
            names,
            run_cfg,
            d["initial"],
            tune_data=d["tune"],
            patience=patience,
            checkpoint=checkpoint,
        )
        best = min(history, key=lambda r: r["tune_mae"])
        print(
            f"  seed {seed}: best epoch {best['epoch']} (tune MAE {best['tune_mae']:.4f}), "
            f"stopped after epoch {history[-1]['epoch']}",
            flush=True,
        )
        rows += [
            {"seed": int(seed), "max_epochs": max_epochs, "n_train_flows": len(d["y"]), **r}
            for r in history
        ]
    return pd.DataFrame(rows)


# =============================================================================
# Objective for the hyperparameter search (used by flowtok.hpo)
# =============================================================================


def hpo_objective(cfg, settings):
    """Build the objective of the hyperparameter search; the data are loaded once, here.

    Every trial is trained like the final model: on train_enc, with early stopping on tune_enc
    (max_epochs and patience from the b3 block of the config, unless the `hpo` block sets them);
    if the search space contains them, each trial uses its own value.
    settings (the `hpo` block of the config): max_epochs, patience, seed.
    Returns objective(params, report=None) -> (best tune MAE, history):
    params are the hyperparameters proposed by Optuna, report is passed to `fit` as on_epoch.
    """
    cfg = {**DEFAULTS, **cfg}
    print("  loading train_enc and tune_enc ...", flush=True)
    d = load_tuning_data(cfg)
    max_epochs = int(settings.get("max_epochs", cfg["max_epochs"]))
    patience = int(settings.get("patience", cfg["patience"]))
    seed = int(settings.get("seed", cfg["seed"]))

    def objective(params, report=None):
        """Train B3 with the proposed hyperparameters; returns (best tune MAE, per-epoch history)."""
        params = dict(params)
        if isinstance(params.get("hidden"), int):  # Optuna proposes a width; the model wants a list
            params["hidden"] = [params["hidden"]]
        # a value proposed by the search wins over the config (patience, max_epochs)
        trial_epochs = int(params.get("max_epochs", max_epochs))
        trial_patience = int(params.get("patience", patience))
        run_cfg = {**cfg, **params, "max_epochs": trial_epochs, "seed": seed}
        names = table_names(d["meta"], run_cfg["shared_tables"])
        _, history = fit(
            d["X"],
            d["x"],
            d["y"],
            d["n_codes"],
            names,
            run_cfg,
            d["initial"],
            tune_data=d["tune"],
            patience=trial_patience,
            on_epoch=report,
        )
        best = min(history, key=lambda r: r["tune_mae"])
        return best["tune_mae"], history  # best epoch, as in the final model

    objective.n_train_flows = len(d["y"])  # logged by flowtok.hpo
    return objective
