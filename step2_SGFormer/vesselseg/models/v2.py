"""SGFormer v2 with two MLP encoders and gated cross-attention."""

import torch
import torch.nn as nn


def build_mlp(in_dim: int, hidden_dims: list, out_dim: int, activation: str = "gelu") -> nn.Sequential:
    """Build an MLP with an activation after each hidden layer and a linear output."""
    act = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]
    layers, d = [], in_dim
    for h in hidden_dims:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def _attn(pr: dict, drop: float) -> nn.TransformerEncoder:
    """Independent self-attention for each branch."""
    block = nn.TransformerEncoderLayer(
        d_model=pr["transformer_d_model"], nhead=pr["transformer_n_heads"],
        dim_feedforward=pr["transformer_ffn_hidden"], activation=pr["activation"],
        dropout=drop, batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(block, num_layers=pr["transformer_layers"], enable_nested_tensor=False)


class GatedCrossAttention(nn.Module):
    """The eigenvalue branch queries orientation tokens. Learn the residual contribution from zero."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.mha.out_proj.weight)
        nn.init.zeros_(self.mha.out_proj.bias)

    def forward(self, query, memory):
        kv = self.ln_kv(memory)
        update, _ = self.mha(self.ln_q(query), kv, kv, need_weights=False)
        return query + torch.sigmoid(self.gate) * self.dropout(update)


class VesselSegV2(nn.Module):
    """Encode λ and Q independently, then classify matching central tokens."""

    def __init__(self, cfg: dict):
        super().__init__()
        patch, data, model = cfg["patch"], cfg["data"], cfg["model"]
        p = {**model, **model["v2"]}
        d = p["transformer_d_model"]
        channels = 2 * (len(data["sigmas"]) + len(data["context_radii"]))
        priors = 2 * len(data["prior_channels"])
        self.d_lambda, self.d_q = patch["d_lambda"], patch["d_q"]
        self.out_size = patch["out_size"]
        self.encoder_lambda = build_mlp(channels + priors, p["encoder_hidden_lambda"], d, p["activation"])
        self.encoder_q = build_mlp(channels, p["encoder_hidden_q"], d, p["activation"])
        self.pos_lambda = nn.Embedding(self.d_lambda ** 2, d)
        self.pos_q = nn.Embedding(self.d_q ** 2, d)
        self.b_lambda = nn.Parameter(torch.zeros(d))
        self.b_q = nn.Parameter(torch.zeros(d))

        # Preserve the reference initialization sequence for reproducible training.
        # Account for the attention projections and two linear layers formerly initialized here.
        ff = p["transformer_ffn_hidden"]
        projection_draws = 4 * d * d + d
        ffn_draws = 2 * d * ff + d + ff
        torch.rand(projection_draws + ffn_draws)

        self.fusion = nn.Linear(2 * d, p["readout_dim"])
        self.classifier = build_mlp(p["readout_dim"], p["classifier_hidden"], 1, p["activation"])

        # Index each central out_size×out_size position in both token sequences.
        # Flatten in row-major order. Token k maps to (k//d, k%d). For 3×3 output, both offsets range from -1 to 1.
        hl, hq = self.d_lambda // 2, self.d_q // 2
        half = self.out_size // 2
        idx_l, idx_q = [], []
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                idx_l.append((hl + dy) * self.d_lambda + (hl + dx))
                idx_q.append((hq + dy) * self.d_q + (hq + dx))
        self.register_buffer("idx_lambda", torch.tensor(idx_l, dtype=torch.long))
        self.register_buffer("idx_q", torch.tensor(idx_q, dtype=torch.long))

        self.attn_l = _attn(p, p["dropout"])
        self.attn_q = _attn(p, p["dropout"])
        self.cross = nn.ModuleList(
            GatedCrossAttention(d, p["cross_heads"], p["dropout"]) for _ in range(p["cross_layers"])
        )

    def forward(self, x_lambda: torch.Tensor, x_q: torch.Tensor) -> torch.Tensor:
        batch = x_lambda.shape[0]
        eigen = self.encoder_lambda(x_lambda.reshape(batch, -1, x_lambda.shape[-1]))
        orientation = self.encoder_q(x_q.reshape(batch, -1, x_q.shape[-1]))
        eigen = self.attn_l(eigen + self.pos_lambda.weight.unsqueeze(0) + self.b_lambda)
        orientation = self.attn_q(orientation + self.pos_q.weight.unsqueeze(0) + self.b_q)
        for layer in self.cross:
            eigen = layer(eigen, orientation)
        tokens = torch.cat((eigen[:, self.idx_lambda], orientation[:, self.idx_q]), dim=-1)
        return self.classifier(self.fusion(tokens)).squeeze(-1)
