"""
evgru_v3_4_full.py — Stage 2.4: EVGRU v3.4 full = Stage 2.3 model + per-zone
theta_n restored + per-zone head capacity restored.

Diagnosis being addressed (Stage 2.3 memo): v3.4-widened-K2 fixed prediction
SHAPE via the K=2 archetype prior but lost per-zone SCALE — its only per-zone
parameters were the softmax-constrained W rows (shape-only, 1 effective dof),
so per-zone mean bias accounted for ~70% of test MAE. Stage 2.2 carried scale
through per-zone theta_n and per-zone head columns; both are restored here on
top of the Stage 2.3 architecture. /root/evgru/src/ untouched.

Three changes vs Stage 2.3 (evgru_v3_4_widened_k2.py):

  1. PER-ZONE theta_n RESTORED. One learnable scalar per zone, sigmoid-
     constrained to (0,1), initialised at the per-zone empirical mean
     occupancy rate of the fold-6 train slice
     (verification/theta_init_empirical.csv) via inverse sigmoid on the raw
     parameter, so sigmoid(theta_raw) == theta_init exactly at init.

  2. PER-ZONE HEAD CAPACITY RESTORED. Stage 2.3's zone-shared
     Linear(256 -> pred_len) is replaced by a per-zone parameter tensor
     head_W (N=275, hidden=256, pred_len=12), applied via einsum:
         X_hat[b,n,p] = sum_d gru_out[b,n,d] * head_W[n,d,p]
     Per-zone Xavier-uniform init (each zone's (256,12) slice initialised as
     its own Linear would be). No bias term — the spec's parameter budget
     (275*256*12 = 844,800) is the weight tensor alone; levels are theta_n's
     job. This matches v3.3's design intent of per-zone output capacity.

  3. DEMAND FORMULA gains the theta factor (v3.3's contribution, dropped in
     Stage 2.3):
         D[b,n,t'] = X_hat[b,n,t'] * sigmoid(theta_n)
                     * ( W[n,0]*H[0,h(t')] + W[n,1]*H[1,h(t')] )
     W (275,2) softmax over K, H (2,24) softplus non-negative — the K=2
     archetype block carried over from Stage 2.3 unchanged (it worked:
     shapes survived training, W stayed near NMF).

  Encoder unchanged from Stage 2.3: 2-layer GCN (v3.3 GraphConvolution,
  input dim 1 -> hidden 256), per-zone GRU(256,256) — zones share GCN/GRU
  weights, each zone keeps its own temporal state.

Dataflow:
    x (B, T, N) --GCN per step--> (B, T, N, 256) --per-zone GRU-->
    last hidden (B, N, 256) --einsum per-zone head--> X_hat (B, N, 12)
    --* sigmoid(theta) * (W@H)[n, hour(t')]--> D_hat (B, N, 12)

Loss (demand/occupancy-rate space, multi-horizon):
    L = MAE(D_hat, Y) + lambda_theta * ||sigmoid(theta) - theta_init||^2
                      + lambda_W     * ||softmax(W) - W_NMF||_F^2
    lambda_theta = lambda_W = 1e-3 (sum-of-squares convention as v3.3).
"""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))

try:
    from evgru_model import GraphConvolution  # optional legacy v3.3 layer
except ImportError:
    GraphConvolution = None

VERIF = _os.path.join(_REPO_ROOT, "verification")


def load_nmf_init(w_csv=f"{VERIF}/archetype_K2_W_norm.csv",
                  h_csv=f"{VERIF}/archetype_K2_H.csv"):
    """(W_norm (N,2) rows sum to 1, H (2,24) unit-sum rows, zone order).
    Identical to Stage 2.3's loader."""
    w = pd.read_csv(w_csv)
    W = w[["w_norm_0", "w_norm_1"]].to_numpy(dtype=np.float32)
    assert np.allclose(W.sum(1), 1.0, atol=1e-5)
    h = pd.read_csv(h_csv, index_col=0)
    H = h.to_numpy(dtype=np.float32)
    assert W.shape[1] == 2 and H.shape == (2, 24)
    return W, H, list(w["TAZID"].astype(str))


def load_theta_init(csv=f"{VERIF}/theta_init_empirical.csv"):
    """(theta_init (N,) in (0,1), zone order)."""
    t = pd.read_csv(csv)
    theta = t["theta_init"].to_numpy(dtype=np.float32)
    assert ((theta > 0) & (theta < 1)).all()
    return theta, list(t["TAZID"].astype(str))


class EVGRUv34Full(nn.Module):
    def __init__(self,
                 n_nodes: int = 275,
                 hidden_dim: int = 256,
                 gcn_layers: int = 2,
                 gru_layers: int = 1,
                 dropout: float = 0.1,
                 pred_len: int = 12,
                 archetype_K: int = 2,
                 per_zone_hidden: bool = True,
                 per_zone_theta: bool = True,
                 per_zone_head: bool = True,
                 w_init: np.ndarray = None,
                 h_init: np.ndarray = None,
                 theta_init: np.ndarray = None):
        super().__init__()
        assert archetype_K == 2 and per_zone_hidden and per_zone_theta \
            and per_zone_head, "Stage 2.4 configuration"
        self.n_nodes, self.hidden_dim, self.pred_len = n_nodes, hidden_dim, pred_len

        # Spatial encoder — v3.3 GraphConvolution stack (as Stage 2.3).
        self.gcn_layers = nn.ModuleList([GraphConvolution(1, hidden_dim)])
        for _ in range(gcn_layers - 1):
            self.gcn_layers.append(GraphConvolution(hidden_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)

        # Temporal encoder — per-zone GRU (as Stage 2.3).
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim,
                          num_layers=gru_layers, batch_first=True,
                          dropout=dropout if gru_layers > 1 else 0.0)

        # CHANGE 2 — per-zone multi-horizon head (N, d, pred_len), no bias.
        self.head_W = nn.Parameter(torch.empty(n_nodes, hidden_dim, pred_len))
        bound = float(np.sqrt(6.0 / (hidden_dim + pred_len)))  # per-zone Xavier
        nn.init.uniform_(self.head_W, -bound, bound)

        # CHANGE 1 — per-zone theta, sigmoid-constrained, empirical-mean init.
        if theta_init is None:
            theta_init = load_theta_init()[0]
        theta_init = np.asarray(theta_init, np.float32)
        assert theta_init.shape == (n_nodes,)
        self.register_buffer("theta_init", torch.from_numpy(theta_init))
        # inverse sigmoid so sigmoid(theta_raw) starts exactly at theta_init
        self.theta_raw = nn.Parameter(
            torch.log(self.theta_init) - torch.log1p(-self.theta_init))

        # K=2 archetype mixture, NMF-initialised (carried over from Stage 2.3).
        if w_init is None or h_init is None:
            w_init, h_init, _ = load_nmf_init()[:3]
        assert w_init.shape == (n_nodes, 2) and h_init.shape == (2, 24)
        self.register_buffer("W_nmf", torch.from_numpy(np.asarray(w_init, np.float32)))
        self.register_buffer("H_nmf", torch.from_numpy(np.asarray(h_init, np.float32)))
        self.w_logits = nn.Parameter(torch.log(self.W_nmf.clamp(min=1e-6)))
        # softplus^-1(h) = log(expm1(h)); H_nmf > 0 everywhere
        self.h_raw = nn.Parameter(torch.log(torch.expm1(self.H_nmf.clamp(min=1e-6))))

    # ── constrained-parameter access ─────────────────────────────────────────
    def theta(self) -> torch.Tensor:
        """Per-zone scale in (0,1), shape (N,)."""
        return torch.sigmoid(self.theta_raw)

    def W(self) -> torch.Tensor:
        """Softmax-constrained mixture weights (N, 2), rows sum to 1."""
        return torch.softmax(self.w_logits, dim=1)

    def H(self) -> torch.Tensor:
        """Non-negative archetype profiles (2, 24)."""
        return F.softplus(self.h_raw)

    # ── encoder (identical to Stage 2.3) ─────────────────────────────────────
    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x (B, T, N) -> per-zone hidden (B, N, hidden_dim)."""
        B, T, N = x.shape
        per_step = []
        for t in range(T):
            h = x[:, t, :].unsqueeze(-1)                  # (B, N, 1)
            for gcn in self.gcn_layers:                   # v3.3 stacking verbatim
                h = self.dropout(F.relu(gcn(h, adj)))
            per_step.append(h)                            # (B, N, d)
        seq = torch.stack(per_step, dim=1)                # (B, T, N, d)
        seq = seq.permute(0, 2, 1, 3).reshape(B * N, T, self.hidden_dim)
        gru_out, _ = self.gru(seq)                        # per-zone temporal state
        return gru_out[:, -1, :].view(B, N, self.hidden_dim)

    def forward_multi_horizon(self, x, adj) -> torch.Tensor:
        """Latent intensity X_hat (B, N, pred_len) via the per-zone head."""
        return torch.einsum("bnd,ndp->bnp", self.encode(x, adj), self.head_W)

    def forward(self, x, adj):
        return self.forward_multi_horizon(x, adj)

    # ── demand conversion ────────────────────────────────────────────────────
    def to_demand(self, x_hat: torch.Tensor, target_hours: torch.Tensor) -> torch.Tensor:
        """D_hat[b,n,p] = X_hat[b,n,p] * sigmoid(theta_n) * (W@H)[n, hour(p)].

        x_hat (B, N, pred_len); target_hours (B, pred_len) int64."""
        m = self.W() @ self.H()                           # (N, 24) mixture profile
        gam = m[:, target_hours]                          # (N, B, pred_len)
        return x_hat * self.theta().view(1, -1, 1) * gam.permute(1, 0, 2)

    # ── soft-prior regularisers ──────────────────────────────────────────────
    def regulariser_theta(self) -> torch.Tensor:
        """||sigmoid(theta) - theta_init||^2 (sum convention as v3.3)."""
        return torch.sum((self.theta() - self.theta_init) ** 2)

    def regulariser_W(self) -> torch.Tensor:
        """||softmax(W) - W_NMF||_F^2 (sum convention as v3.3)."""
        return torch.sum((self.W() - self.W_nmf) ** 2)

    def loss(self, x, adj, y_true, target_hours, lam_theta: float, lam_W: float):
        d_hat = self.to_demand(self.forward_multi_horizon(x, adj), target_hours)
        mae = torch.mean(torch.abs(d_hat - y_true))
        reg_t = self.regulariser_theta()
        reg_w = self.regulariser_W()
        return (mae + lam_theta * reg_t + lam_W * reg_w,
                mae.detach(), reg_t.detach(), reg_w.detach())


if __name__ == "__main__":
    m = EVGRUv34Full()
    total = sum(p.numel() for p in m.parameters())
    print(f"EVGRUv34Full total parameters: {total:,}")
    for name, p in m.named_parameters():
        print(f"  {name:24s} {tuple(p.shape)!s:18s} {p.numel():>9,}")
    assert 1_000_000 <= total <= 1_500_000, "expected 1.0-1.5M params"
    print("init fidelity:",
          f"max|theta()-theta_init| = {(m.theta() - m.theta_init).abs().max():.2e},",
          f"max|W()-W_nmf| = {(m.W() - m.W_nmf).abs().max():.2e},",
          f"max|H()-H_nmf| = {(m.H() - m.H_nmf).abs().max():.2e}")

