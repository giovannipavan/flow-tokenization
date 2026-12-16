"""B5: small transformer over the flow fields, with the same inputs, training and UNK rule as B3.

    tokens  : one per categorical column (embedding tables shared as in B3, plus a learned column
              embedding, so that e.g. server_site and client_site stay distinct), one for
              start_rtt (linear projection of the same two encodings as B3), and a CLS token
    model   : pre-norm encoder, 2 layers, 4 heads, d = 64; prediction from the CLS token,
              output layer at zero and bias = median (an untrained model is B0, as in B3)
    training: b3_mlp.fit / b3_mlp.run (AdamW, L1 loss, cosine schedule, early stopping on
              tune_enc, best checkpoint, clipping at -start_rtt)
Configuration suggested by Carmen (11/12): 3M flows, seeds 0-2, no hyperparameter search.
"""

import torch
import torch.nn as nn

from flowtok.models import b3_mlp
from flowtok.prepare import RARE, UNK

DEFAULTS = {
    **{k: v for k, v in b3_mlp.DEFAULTS.items() if k not in ("hidden", "init")},
    "d": 64,
    "n_layers": 2,
    "n_heads": 4,
    "ff": 128,  # width of the feed-forward block of each layer
    "dropout": 0.0,
    "lr": 1e-3,
    "batch": 1024,
}


def set_unk_rule(module, unk_to_rare, n_columns):
    """Store the UNK rule of B3 on the model: None -> own row; else per column
    True -> RARE row, False -> zero vector."""
    module.unk_rule = unk_to_rare is not None
    flags = unk_to_rare if module.unk_rule else [False] * n_columns
    module.register_buffer("unk_to_rare", torch.tensor(flags, dtype=torch.bool), persistent=False)


def column_embeddings(module, x_cat):
    """One (B, d) embedding per column of x_cat, with the UNK rule of the model applied."""
    if not module.unk_rule:
        return [module.emb[k](x_cat[:, j]) for j, k in enumerate(module.table_names)]
    unk = x_cat == UNK
    x_cat = x_cat.masked_fill(unk & module.unk_to_rare, RARE)
    keep = (~(unk & ~module.unk_to_rare)).float()  # 0 where UNK must be a zero vector
    return [
        module.emb[k](x_cat[:, j]) * keep[:, j : j + 1] for j, k in enumerate(module.table_names)
    ]


class Transformer(nn.Module):
    def __init__(self, n_codes, table_names, n_num, initial_output, cfg, unk_to_rare=None):
        super().__init__()
        self.predict_block = 16_384  # attention on 15 tokens: small blocks keep the memory low
        d = int(cfg["d"])
        size = dict(zip(table_names, n_codes, strict=True))  # shared columns have the same size
        self.table_names = list(table_names)
        self.emb = nn.ModuleDict({k: nn.Embedding(size[k], d) for k in dict.fromkeys(table_names)})
        self.column = nn.Parameter(torch.randn(len(table_names), d) * 0.02)  # which field
        self.num = nn.Linear(n_num, d)  # start_rtt token
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d,
            int(cfg["n_heads"]),
            int(cfg["ff"]),
            float(cfg["dropout"]),
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, int(cfg["n_layers"]), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)  # starts as B0: weights 0, bias = median
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, initial_output)
        set_unk_rule(self, unk_to_rare, len(self.table_names))

    def forward(self, x_cat, x_num):
        """x_cat: (B, 13) integer codes; x_num: (B, n_num) continuous inputs."""
        tokens = torch.stack(column_embeddings(self, x_cat), dim=1) + self.column
        cls = self.cls.expand(len(x_cat), -1, -1)
        h = self.encoder(torch.cat([cls, tokens, self.num(x_num).unsqueeze(1)], dim=1))
        return self.out(self.norm(h[:, 0])).squeeze(1)


def build(n_codes, names, n_num, initial_output, unk_to_rare, cfg):
    """Model factory used by b3_mlp.fit."""
    return Transformer(n_codes, names, n_num, initial_output, cfg, unk_to_rare)


def run(con, cfg, split, model_dir):
    """Final model: same protocol as B3 (train_enc, early stopping on tune_enc, best checkpoint)."""
    return b3_mlp.run(
        con, cfg, split, model_dir,
        build_model=build, tag="b5", label="B5 transformer (L1)", defaults=DEFAULTS,
    )  # fmt: skip
