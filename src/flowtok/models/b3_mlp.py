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

The final model is trained on train_enc + tune_enc for a fixed number of epochs, with Adam and
a cosine learning-rate schedule, and the last epoch is kept (no early stopping). All settings
were chosen on tune_enc, with three seeds per configuration (notebook scratch/baselineB3.ipynb):
one hidden layer of 256 units, d = 8, shared server/client tables, 25 epochs. The seed only
changes the initial weights and the order of the batches; to report the spread across seeds,
run the model with several values of `seed` (one run name per seed).
"""

import time

import numpy as np
import torch
import torch.nn as nn

from flowtok import data, evaluation
from flowtok.models import b2_linear  # load, rtt_transform, apply_rtt (same log transform as B2)

DEFAULTS = {
    "d": 8,  # embedding dimension
    "hidden": [256],  # widths of the hidden layers
    "shared_tables": True,  # one table per vocabulary (site and L2 prefix shared by server and client)
    "lin_rtt": True,  # add start_rtt / s_lin next to the standardized log
    "lin_quantile": 0.99,  # s_lin = this quantile of start_rtt on train_enc
    "init": "he",  # "he" (Kaiming normal) or "default" (PyTorch default) for the hidden layers
    "lr": 3e-3,  # initial learning rate of Adam, decayed to ~0 with a cosine schedule
    "epochs": 25,
    "batch": 4096,
    "clip": True,  # prediction >= -start_rtt
    "seed": 0,
    "train_size": None,  # None: train_enc; integer or "all": nested sample (data.load_encoded)
}


def device():
    """GPU if available (results then differ slightly from CPU runs), otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


class MLP(nn.Module):
    def __init__(self, n_codes, d, hidden, initial_output, table_names, n_num, init="he"):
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

    def forward(self, x_cat, x_num):
        """x_cat: (B, 13) integer codes; x_num: (B, n_num) continuous inputs."""
        parts = [self.emb[k](x_cat[:, j]) for j, k in enumerate(self.table_names)]
        h = self.body(torch.cat(parts + [x_num], dim=1))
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


@torch.no_grad()
def predict(model, X, x, block=500_000):
    """Predictions in blocks (validation has 10 M rows); numpy in, numpy out."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(X), block):
        Xb = torch.from_numpy(X[i : i + block]).long().to(dev)
        xb = torch.from_numpy(x[i : i + block]).to(dev)
        out.append(model(Xb, xb).cpu())
    return torch.cat(out).numpy()


def fit(X, x, y, n_codes, names, cfg, initial_output, print_every=5):
    """Train for exactly cfg["epochs"] epochs (Adam, L1 loss, cosine schedule); return the last model."""
    dev = device()
    torch.manual_seed(int(cfg["seed"]))  # initial weights and batch order
    model = MLP(
        n_codes,
        int(cfg["d"]),
        list(cfg["hidden"]),
        initial_output,
        names,
        n_num=x.shape[1],
        init=cfg["init"],
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    epochs = int(cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.from_numpy(X).long().to(dev)  # the whole training set, once
    xt = torch.from_numpy(x).to(dev)
    yt = torch.from_numpy(y).to(dev)
    n, batch = len(yt), int(cfg["batch"])

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        order = torch.randperm(n).to(dev)  # drawn on the CPU: same order on CPU and GPU
        total = 0.0
        for i in range(0, n, batch):
            idx = order[i : i + batch]
            loss = (model(Xt[idx], xt[idx]) - yt[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        scheduler.step()
        if epoch % print_every == 0 or epoch == epochs:
            print(
                f"    epoch {epoch:2d} | lr = {lr_now:.1e} | train_mae (running) = {total / n:.4f} "
                f"| {time.time() - t0:.1f} s",
                flush=True,
            )
    return model


# =============================================================================
# Final model (used by run_baselines)
# =============================================================================


def run(con, cfg, split, model_dir):
    cfg = {**DEFAULTS, **cfg}
    meta = data.load_meta()
    n_codes = data.n_codes_per_column(meta)
    names = table_names(meta, cfg["shared_tables"])

    print(f"  loading train_enc, tune_enc and {split}_enc ...", flush=True)
    _, X_tr, rtt_tr, y_tr = b2_linear.load("train_enc", meta, cfg.get("train_size"))
    _, X_tu, rtt_tu, y_tu = b2_linear.load("tune_enc", meta)
    row_ev, X_ev, rtt_ev, _ = b2_linear.load(f"{split}_enc", meta)

    # transformations of start_rtt: estimated on train_enc only, as during tuning
    mu, sigma = b2_linear.rtt_transform(rtt_tr)
    s_lin = float(np.quantile(rtt_tr, cfg["lin_quantile"])) if cfg["lin_rtt"] else None

    # train + tune, one below the other
    X_tt = np.concatenate([X_tr, X_tu])
    x_tt = numeric_inputs(np.concatenate([rtt_tr, rtt_tu]), mu, sigma, s_lin)
    y_tt = np.concatenate([y_tr, y_tu])
    x_ev = numeric_inputs(rtt_ev, mu, sigma, s_lin)

    initial = float(np.median(y_tt))  # untrained model = B0

    print(
        f"  training for {int(cfg['epochs'])} epochs on {len(y_tt):,} flows "
        f"(device: {device()}, seed {cfg['seed']}) ...",
        flush=True,
    )
    t0 = time.time()
    model = fit(X_tt, x_tt, y_tt, n_codes, names, cfg, initial)
    train_time = time.time() - t0

    print(f"  trained in {train_time:.0f} s; predicting on {split}_enc ...", flush=True)
    pred = predict(model, X_ev, x_ev)
    n_clipped = int((pred < -rtt_ev).sum())
    if cfg["clip"]:
        pred = np.maximum(pred, -rtt_ev)  # end_rtt >= 0
    table = evaluation.register_numpy_predictions(con, split, row_ev, pred, "pred_b3")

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
            "cfg": cfg,
        },
        model_dir / "b3.pt",
    )

    info = {
        "model": "B3 MLP (L1)",
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "train_time_s": round(train_time, 1),
        "n_train_flows": int(len(y_tt)),
        "device": str(device()),
        "s_lin": s_lin,
        "n_clipped": n_clipped,
        **cfg,
    }
    return table, info, {}
