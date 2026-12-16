"""VQ: a VQ-VAE that maps each flow to one discrete token; the prediction is the token median.

encoder  : [column embeddings (UNK rule of B3), start_rtt encodings of B3] -> MLP -> z
quantizer: z -> nearest codebook vector = the token of the flow (EMA codebook updates,
           dead-code reset, straight-through gradient)
decoder  : token vector -> one head per field (cross-entropy), start_rtt (L1) and, with
           w_target > 0, delta_rtt (L1). delta_rtt is only in the loss, never an input.
output   : for every token, the median of delta_rtt over the training flows with that token
           (the best prediction under the L1 loss for a function of the token only)
protocol : same as B3: train_enc, tune MAE after every epoch, best epoch kept, clipping at
           -start_rtt. Everything is fitted on train_enc; tune_enc is used for the epoch only.
"""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from flowtok import data, evaluation
from flowtok.models import b2_linear, b3_mlp
from flowtok.prepare import RARE, UNK

DEFAULTS = {
    "n_codes": 4096,  # vocabulary size: the axis of the comparison, not a tuned parameter
    "code_dim": 8,  # dimension of z and of the codebook vectors
    "d": 8,  # embedding dimension of the fields (as B3)
    "hidden": 128,  # width of the encoder and decoder layers
    "shared_tables": True,  # one table per vocabulary (as B3)
    "lin_rtt": True,  # start_rtt / s_lin next to the standardized log (as B3)
    "lin_quantile": 0.99,  # s_lin = this quantile of start_rtt on train_enc
    "lr": 1e-3,  # initial learning rate of Adam, decayed with a cosine schedule
    "batch": 1024,
    "max_epochs": 10,  # maximum number of epochs and length of the cosine schedule
    "patience": 5,  # stop after this many epochs without improvement of the tune MAE
    "beta": 0.25,  # weight of the commitment loss
    "w_ce": 1.0,  # weight of the reconstruction of the fields
    "w_rtt": 1.0,  # weight of the reconstruction of start_rtt
    "w_target": 1.0,  # weight of the delta_rtt term: 0 gives generic (task-agnostic) tokens
    "ema_decay": 0.99,  # decay of the moving averages that update the codebook
    "dead_frac": 0.04,  # a code is dead if its moving count is below dead_frac * batch / n_codes
    "reset_every": 200,  # steps between two resets of the dead codes
    "reset_until": 1.0,  # share of the epochs in which dead codes are reset
    "clip": True,  # prediction >= -start_rtt
    "unk": "rare_or_zero",  # UNK rule of B3 ("as_is": own untrained row)
    "seed": 0,
    "train_size": None,  # None: train_enc; integer or "all": nested sample (data.load_encoded)
}


# =============================================================================
# Model
# =============================================================================


class VectorQuantizer(nn.Module):
    """Nearest-codebook-vector quantizer with EMA codebook updates and dead-code reset."""

    def __init__(self, n_codes, dim, decay=0.99, eps=1e-5, dead_threshold=1e-2):
        super().__init__()
        self.n_codes, self.dim = n_codes, dim
        self.decay, self.eps, self.dead_threshold = decay, eps, dead_threshold
        self.register_buffer("codebook", torch.zeros(n_codes, dim))
        self.register_buffer("ema_count", torch.zeros(n_codes))
        self.register_buffer("ema_sum", torch.zeros(n_codes, dim))
        self.register_buffer("initialized", torch.tensor(False))

    def nearest(self, z):
        """Index of the closest codebook vector for every row of z (squared Euclidean distance)."""
        d = z.pow(2).sum(1, keepdim=True) - 2 * z @ self.codebook.T + self.codebook.pow(2).sum(1)
        return d.argmin(1)

    @torch.no_grad()
    def init_from_data(self, z):
        """Start the codebook from randomly chosen encoder outputs."""
        idx = torch.randint(0, len(z), (self.n_codes,), device=z.device)
        self.codebook.copy_(z[idx])
        self.ema_sum.copy_(z[idx])
        self.ema_count.fill_(1.0)
        self.initialized.fill_(True)

    @torch.no_grad()
    def ema_update(self, z, codes):
        """Online k-means: moving averages of the count and of the sum of z of every code."""
        counts = torch.bincount(codes, minlength=self.n_codes).float()
        sums = torch.zeros_like(self.ema_sum).index_add_(0, codes, z)
        self.ema_count.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        n = self.ema_count.sum()
        smoothed = (self.ema_count + self.eps) / (n + self.n_codes * self.eps) * n
        self.codebook.copy_(self.ema_sum / smoothed.unsqueeze(1))

    @torch.no_grad()
    def reset_dead(self, z):
        """Move the codes that are (almost) never used onto random encoder outputs."""
        dead = torch.nonzero(self.ema_count < self.dead_threshold).squeeze(1)
        if len(dead) == 0:
            return 0
        idx = torch.randint(0, len(z), (len(dead),), device=z.device)
        self.codebook[dead] = z[idx]
        self.ema_sum[dead] = z[idx]
        self.ema_count[dead] = 1.0
        return len(dead)

    def forward(self, z):
        """Quantize z to the nearest codebook vector; returns the straight-through output, the codes
        and the commitment loss.
        """
        if self.training and not bool(self.initialized):
            self.init_from_data(z.detach())
        codes = self.nearest(z.detach())
        z_q = self.codebook[codes]
        if self.training:
            self.ema_update(z.detach(), codes)
        commit = (z - z_q.detach()).pow(2).sum(1).mean()
        z_st = z + (z_q - z).detach()  # straight-through estimator
        return z_st, codes, commit


class FlowVQ(nn.Module):
    """VQ-VAE on one flow: embeddings + start_rtt -> encoder -> nearest code -> decoder heads."""

    def __init__(
        self, n_codes, names, n_num, cfg, init_target=0.0, unk_to_rare=None
    ):  # n_codes: size of the table of each column
        super().__init__()
        d, hidden, code_dim = int(cfg["d"]), int(cfg["hidden"]), int(cfg["code_dim"])
        size = dict(zip(names, n_codes, strict=True))  # shared columns have the same size
        self.table_names = list(names)
        self.emb = nn.ModuleDict({k: nn.Embedding(size[k], d) for k in dict.fromkeys(names)})
        # UNK rule of B3: an unseen value uses the RARE row if its table saw RARE in training,
        # otherwise a zero vector. unk_to_rare=None keeps UNK's own (untrained) row.
        self.unk_flags = list(unk_to_rare) if unk_to_rare is not None else None

        self.encoder = nn.Sequential(
            nn.Linear(len(names) * d + n_num, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, code_dim),
        )  # fmt: skip
        threshold = float(cfg["dead_frac"]) * int(cfg["batch"]) / int(cfg["n_codes"])
        self.quantizer = VectorQuantizer(
            int(cfg["n_codes"]), code_dim, float(cfg["ema_decay"]), dead_threshold=threshold
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )  # fmt: skip
        self.field_heads = nn.ModuleList([nn.Linear(hidden, c) for c in n_codes])
        self.rtt_head = nn.Linear(hidden, 1)
        self.target_head = None
        if float(cfg["w_target"]) > 0:
            self.target_head = nn.Linear(hidden, 1)
            nn.init.constant_(self.target_head.bias, init_target)  # starts as the median (B0)

    def column_embeddings(self, x_cat):
        """One embedding per column; UNK follows the rule of B3 (see __init__)."""
        parts = []
        for j, name in enumerate(self.table_names):
            col = x_cat[:, j]
            e = self.emb[name](col)
            if self.unk_flags is not None:
                row = self.emb[name].weight[RARE] if self.unk_flags[j] else torch.zeros_like(e[0])
                e = torch.where((col == UNK).unsqueeze(1), row, e)
            parts.append(e)
        return parts

    def encode(self, x_cat, x_num):
        """Encoder: field embeddings and numeric inputs -> continuous vector z."""
        parts = self.column_embeddings(x_cat) + [x_num]
        return self.encoder(torch.cat(parts, dim=1))

    def forward(self, x_cat, x_num):
        """Encode, quantize and decode a batch; returns the codes, the commitment loss and the
        reconstruction outputs.
        """
        z = self.encode(x_cat, x_num)
        z_q, codes, commit = self.quantizer(z)
        h = self.decoder(z_q)
        out = {
            "codes": codes,
            "commit": commit,
            "field_logits": [head(h) for head in self.field_heads],
            "rtt": self.rtt_head(h).squeeze(1),
        }
        if self.target_head is not None:
            out["target"] = self.target_head(h).squeeze(1)
        return out


# =============================================================================
# Loss, tokens and token medians
# =============================================================================


def vq_loss(out, X, x, y, cfg):
    """Weighted sum of the reconstruction terms and of the commitment loss.

    X: field codes (long), x: numeric inputs (column 0 = standardized log start_rtt),
    y: delta_rtt. Returns the loss and its parts (detached, for the history).
    """
    ce = torch.stack(
        [F.cross_entropy(logits, X[:, j]) for j, logits in enumerate(out["field_logits"])]
    ).mean()  # mean over the fields
    rtt = (out["rtt"] - x[:, 0]).abs().mean()  # L1 on the standardized log start_rtt
    loss = float(cfg["w_ce"]) * ce + float(cfg["w_rtt"]) * rtt + float(cfg["beta"]) * out["commit"]
    parts = {"ce": ce, "rtt": rtt, "commit": out["commit"]}
    if "target" in out:  # only with w_target > 0 (specific tokens)
        target = (out["target"] - y).abs().mean()
        loss = loss + float(cfg["w_target"]) * target
        parts["target"] = target
    return loss, {k: v.detach() for k, v in parts.items()}


@torch.no_grad()
def tokens(model, X, x, block=16_384):
    """Token (index of the nearest codebook vector) of every flow; numpy in, numpy out.

    The block is small on purpose: the distances to the codebook form a (block x n_codes) matrix.
    """
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(X), block):
        Xb = torch.from_numpy(X[i : i + block]).long().to(dev)
        xb = torch.from_numpy(x[i : i + block]).to(dev)
        out.append(model.quantizer.nearest(model.encode(Xb, xb)).cpu())
    return torch.cat(out).numpy()


def token_medians(codes, y, n_tokens, fallback):
    """Median of delta_rtt of the training flows of every token (fallback if the token is empty)."""
    medians = np.full(n_tokens, fallback, dtype=np.float32)
    per_token = pd.Series(y).groupby(codes).median()
    medians[per_token.index.to_numpy()] = per_token.to_numpy()
    return medians


# =============================================================================
# Training
# =============================================================================


def fit(
    X,
    x,
    y,
    n_codes,
    names,
    cfg,
    tune_data=None,
    patience=None,
    checkpoint=None,
    on_epoch=None,
):
    """Train the VQ-VAE (Adam, cosine schedule over cfg["max_epochs"] epochs).

    Without tune_data: train for exactly cfg["max_epochs"] epochs and keep the last model.
    With tune_data = (X_tune, x_tune, y_tune[, lower]): after every epoch the tokens of the
    training and tune flows are computed, the median of delta_rtt of every token is taken on the
    training flows and the tune flows are predicted with it (clipped from below at `lower` =
    -start_rtt if given). The weights of the epoch with the lowest tune MAE are kept (saved to
    `checkpoint` if given) and the training stops after `patience` epochs without improvement.
    on_epoch(epoch, row), if given, is called after every epoch with that epoch's history row; it
    may raise an exception to stop the training (used by flowtok.hpo to prune bad trials).

    Returns (model, history): one dict per epoch; with tune_data the model is the best one.
    """
    dev = b3_mlp.device()
    torch.manual_seed(int(cfg["seed"]))  # initial weights, codebook initialization, batch order
    rule = b3_mlp.unk_to_rare(X, names) if cfg.get("unk") == "rare_or_zero" else None
    initial = float(np.median(y))  # the delta_rtt head starts as the median (= B0)
    n_tokens = int(cfg["n_codes"])
    model = FlowVQ(n_codes, names, x.shape[1], cfg, initial, rule).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    epochs = int(cfg["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.from_numpy(X).long().to(dev)  # the whole training set, once
    xt = torch.from_numpy(x).to(dev)
    yt = torch.from_numpy(y).to(dev)
    n, batch = len(yt), int(cfg["batch"])
    reset_every, reset_epochs = int(cfg["reset_every"]), float(cfg["reset_until"]) * epochs

    if tune_data is not None:
        X_tu, x_tu, y_tu, *rest = tune_data
        lower_tu = rest[0] if rest else None  # -start_rtt of the tune flows if clipping
    history = []
    best_mae, best_epoch, best_state = float("inf"), 0, None
    step = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        order = torch.randperm(n).to(dev)  # drawn on the CPU: same order on CPU and GPU
        sums, n_reset = {}, 0
        for i in range(0, n, batch):
            idx = order[i : i + batch]
            Xb, xb = Xt[idx], xt[idx]
            loss, parts = vq_loss(model(Xb, xb), Xb, xb, yt[idx], cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            parts["loss"] = loss.detach()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v * len(idx)
            if step % reset_every == 0 and epoch <= reset_epochs:
                with torch.no_grad():  # dead codes move onto current encoder outputs
                    n_reset += model.quantizer.reset_dead(model.encode(Xb, xb))
        scheduler.step()

        row = {"epoch": epoch, "lr": lr_now, "train_loss_running": float(sums.pop("loss")) / n}
        row.update({k: float(v) / n for k, v in sums.items()})  # ce, rtt, commit[, target]
        row["codes_reset"] = n_reset
        if tune_data is not None:
            codes_tr = tokens(model, X, x)
            medians = token_medians(codes_tr, y, n_tokens, initial)
            pred = medians[tokens(model, X_tu, x_tu)]
            if lower_tu is not None:
                pred = np.maximum(pred, lower_tu)
            row["codes_used"] = int(len(np.unique(codes_tr)))
            row["train_mae"] = b3_mlp.mae(medians[codes_tr], y)
            row["tune_mae"] = b3_mlp.mae(pred, y_tu)
            if row["tune_mae"] < best_mae:
                best_mae, best_epoch = row["tune_mae"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if checkpoint is not None:
                    torch.save(best_state, checkpoint)
        row["time_s"] = round(time.time() - t0, 1)
        history.append(row)

        tune_txt = (
            f" | codes = {row['codes_used']} | train_mae = {row['train_mae']:.4f}"
            f" | tune_mae = {row['tune_mae']:.4f}"
            if tune_data is not None
            else ""
        )
        print(
            f"    epoch {epoch:2d} | lr = {lr_now:.1e} | loss = {row['train_loss_running']:.4f}"
            f" | reset = {n_reset}{tune_txt} | {row['time_s']:.1f} s",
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


def run(con, cfg, split, model_dir, tag="vq", label="VQ-VAE (one token per flow)"):
    """Final model: trained on train_enc with early stopping on tune_enc, best checkpoint kept.

    The prediction of a flow is the median of delta_rtt of the training flows with the same token.
    """
    cfg = {**DEFAULTS, **cfg}
    meta = data.load_meta()
    n_codes = data.n_codes_per_column(meta)
    names = b3_mlp.table_names(meta, cfg["shared_tables"])
    n_tokens = int(cfg["n_codes"])

    print(f"  loading train_enc, tune_enc and {split}_enc ...", flush=True)
    _, X_tr, rtt_tr, y_tr = b2_linear.load("train_enc", meta, cfg.get("train_size"))
    _, X_tu, rtt_tu, y_tu = b2_linear.load("tune_enc", meta)
    row_ev, X_ev, rtt_ev, _ = b2_linear.load(f"{split}_enc", meta)

    # transformations of start_rtt: estimated on train_enc only (as B3)
    mu, sigma = b2_linear.rtt_transform(rtt_tr)
    s_lin = float(np.quantile(rtt_tr, cfg["lin_quantile"])) if cfg["lin_rtt"] else None
    x_tr = b3_mlp.numeric_inputs(rtt_tr, mu, sigma, s_lin)
    x_tu = b3_mlp.numeric_inputs(rtt_tu, mu, sigma, s_lin)
    x_ev = b3_mlp.numeric_inputs(rtt_ev, mu, sigma, s_lin)

    print(
        f"  training up to {int(cfg['max_epochs'])} epochs (patience {int(cfg['patience'])}) "
        f"on {len(y_tr):,} flows, early stopping on tune_enc ({len(y_tu):,} flows) "
        f"(device: {b3_mlp.device()}, seed {cfg['seed']}) ...",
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
        tune_data=(X_tu, x_tu, y_tu, -rtt_tu if cfg["clip"] else None),
        patience=int(cfg["patience"]),
    )
    train_time = time.time() - t0
    best = min(history, key=lambda r: r["tune_mae"])
    stopped_epoch = history[-1]["epoch"]
    print(
        f"  best epoch {best['epoch']} (tune MAE {best['tune_mae']:.4f}), "
        f"stopped after epoch {stopped_epoch}; trained in {train_time:.0f} s",
        flush=True,
    )

    # tokenizer = the best model; prediction = median of delta_rtt of the train flows per token
    print(
        f"  tokens of train_enc and {split}_enc, predicting with the token medians ...", flush=True
    )
    initial = float(np.median(y_tr))  # global median: fallback for a token without train flows
    codes_tr = tokens(model, X_tr, x_tr)
    medians = token_medians(codes_tr, y_tr, n_tokens, initial)
    codes_ev = tokens(model, X_ev, x_ev)
    pred = medians[codes_ev]
    n_clipped = int((pred < -rtt_ev).sum())
    if cfg["clip"]:
        pred = np.maximum(pred, -rtt_ev)  # end_rtt >= 0
    table = evaluation.register_numpy_predictions(con, split, row_ev, pred, f"pred_{tag}")

    counts = np.bincount(codes_tr, minlength=n_tokens)
    p = counts[counts > 0] / counts.sum()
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
            "token_medians": torch.from_numpy(medians),
            "mu": mu,
            "sigma": sigma,
            "s_lin": s_lin,
            "id_columns": meta["id_columns"],
            "unk_to_rare": model.unk_flags,
            "cfg": cfg,
            **checkpoint,
        },
        model_dir / f"{tag}.pt",
    )

    info = {
        "model": label,
        "n_params": int(sum(p_.numel() for p_ in model.parameters())),
        "train_time_s": round(train_time, 1),
        "n_train_flows": int(len(y_tr)),
        "n_tune_flows": int(len(y_tu)),
        **checkpoint,
        "device": str(b3_mlp.device()),
        "s_lin": s_lin,
        "n_clipped": n_clipped,
        "codes_used_train": int((counts > 0).sum()),
        "perplexity_train": float(np.exp(-(p * np.log(p)).sum())),
        "share_flows_with_unk": float((X_ev == UNK).any(axis=1).mean()),  # UNK rule at work
        "share_flows_empty_token": float((counts[codes_ev] == 0).mean()),  # fallback used
        **cfg,
    }
    return table, info, {"history": pd.DataFrame(history)}


# =============================================================================
# Objective for the hyperparameter search (used by flowtok.hpo)
# =============================================================================


def hpo_objective(cfg, settings):
    """Build the objective of the hyperparameter search; the data are loaded once, here.

    Every trial is trained like the final model: on train_enc, with early stopping on tune_enc
    (max_epochs and patience from the config, unless the `hpo` block sets them or the search
    space contains them). n_codes is the axis of the comparison and cannot be searched.
    settings (the `hpo` block of the config): max_epochs, patience, seed.
    Returns objective(params, report=None) -> (best tune MAE, history).
    """
    cfg = {**DEFAULTS, **cfg}
    print("  loading train_enc and tune_enc ...", flush=True)
    d = b3_mlp.load_tuning_data(cfg)
    max_epochs = int(settings.get("max_epochs", cfg["max_epochs"]))
    patience = int(settings.get("patience", cfg["patience"]))
    seed = int(settings.get("seed", cfg["seed"]))

    def objective(params, report=None):
        """Train the VQ-VAE with the proposed hyperparameters (n_codes is fixed); returns (best tune
        MAE, per-epoch history).
        """
        params = dict(params)
        if "n_codes" in params:
            raise ValueError("n_codes is the axis of the comparison: it must not be tuned")
        # a value proposed by the search wins over the config (patience, max_epochs)
        trial_epochs = int(params.get("max_epochs", max_epochs))
        trial_patience = int(params.get("patience", patience))
        run_cfg = {**cfg, **params, "max_epochs": trial_epochs, "seed": seed}
        names = b3_mlp.table_names(d["meta"], run_cfg["shared_tables"])
        _, history = fit(
            d["X"],
            d["x"],
            d["y"],
            d["n_codes"],
            names,
            run_cfg,
            tune_data=d["tune"],
            patience=trial_patience,
            on_epoch=report,
        )
        best = min(history, key=lambda r: r["tune_mae"])
        return best["tune_mae"], history  # best epoch, as in the final model

    objective.n_train_flows = len(d["y"])  # logged by flowtok.hpo
    return objective
