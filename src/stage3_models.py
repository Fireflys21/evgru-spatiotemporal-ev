"""Stage 3 Checkpoint 1: leakage-free per-fold anchors, closed-form baselines,
fair same-loss ablations, explicit ToD/DoW competitor, and Ridge-MAP adaptive anchor.
Zero modifications to existing Stage 2 files."""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import NMF

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))
import urbanev_evgru_adapter as adapter
from evgru_v4 import EVGRUv4Backbone

DATA = _os.path.join(_REPO_ROOT, "data")

ARMS = (
    "backbone_mae",
    "backbone_tod_mae",
    "static_k1_mae",
    "static_k2_mae",
    "static_k3_mae",
    "static_emp24_mae",
    "static_wknd48_mae",
    "adapt_k1_mae",
    "adapt_k2_mae",
    "adapt_k2wknd48_mae",
    "adapt_emp24_mae",
    "adapt_wknd48_mae",
)


def inv_softplus(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(min=1e-4)
    return torch.where(t > 20.0, t, torch.log(torch.expm1(t)))


def logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(p) - torch.log1p(-p)


def build_fold_anchors(target_var: str, fold: int) -> dict:
    """Strictly leakage-free per-fold anchor identification on [0, train_end)."""
    fname = "occupancy.csv" if target_var == "occupancy" else "volume.csv"
    df = pd.read_csv(f"{DATA}/{fname}", header=0, index_col=0)
    time = pd.to_datetime(df.index)
    zones = list(df.columns)
    tr, _, _ = adapter.split_cv_boundaries(time, fold)

    raw = df.to_numpy(dtype=np.float64)
    if target_var == "occupancy":
        cc = adapter._load_zone_charge_counts(zones).to_numpy(dtype=np.float64)
        X = raw[:tr] / cc
    else:
        tmax = np.maximum(raw[:tr].max(axis=0), 1e-8)
        X = raw[:tr] / tmax

    hrs = time.hour.to_numpy()[:tr]
    wknd = (time.dayofweek.to_numpy()[:tr] >= 5).astype(np.int64)
    idx48 = wknd * 24 + hrs

    G = np.stack([X[hrs == h].mean(axis=0) for h in range(24)], axis=1)
    G = np.maximum(G, 0.0)
    theta = np.clip(X.mean(axis=0), 1e-4, 1.0 - 1e-4).astype(np.float32)

    out = {"zones": [str(z) for z in zones], "theta": theta, "G": G.astype(np.float32)}

    for K in (1, 2, 3):
        m = NMF(n_components=K, init="nndsvd", random_state=42, max_iter=2000)
        W = m.fit_transform(G)
        H = m.components_
        s = np.maximum(H.sum(axis=1, keepdims=True), 1e-12)
        Hn = H / s
        Wn = W * s.T
        if K == 2:
            night = Hn[:, 0:7].mean(axis=1)
            day = Hn[:, 10:19].mean(axis=1)
            res = int(np.argmax(night / (day + 1e-12)))
            order = [res, 1 - res]
            Hn, Wn = Hn[order], Wn[:, order]
        wsum = np.maximum(Wn.sum(axis=1, keepdims=True), 1e-12)
        W_norm = (Wn / wsum).astype(np.float32)
        out[f"W{K}"] = W_norm
        out[f"H{K}"] = Hn.astype(np.float32)
        if K == 2:
            out["dom2"] = W_norm.argmax(axis=1).astype(np.int64)

    # Unrestricted 24h empirical unit-mean shape
    G_safe = np.maximum(G, 1e-6)
    out["S_emp24"] = (24.0 * G_safe / G_safe.sum(axis=1, keepdims=True)).astype(np.float32)

    # Weekday/Weekend 48h empirical unit-mean shape
    G48 = np.zeros((G.shape[0], 48), dtype=np.float64)
    for u in range(48):
        mask = idx48 == u
        G48[:, u] = X[mask].mean(axis=0) if mask.any() else G[:, u % 24]
    G48_safe = np.maximum(G48, 1e-6)
    out["S_wknd48"] = (48.0 * G48_safe / G48_safe.sum(axis=1, keepdims=True)).astype(np.float32)

    # K=2 archetypes over the 48h weekday/weekend cycle
    m48 = NMF(n_components=2, init="nndsvd", random_state=42, max_iter=2000)
    W48 = m48.fit_transform(np.maximum(G48, 0.0))
    H48 = m48.components_
    s48 = np.maximum(H48.sum(axis=1, keepdims=True), 1e-12)
    Hn48, Wn48 = H48 / s48, W48 * s48.T
    res48 = int(np.argmax(Hn48[:, 0:7].mean(axis=1) / (Hn48[:, 10:19].mean(axis=1) + 1e-12)))
    o48 = [res48, 1 - res48]
    Hn48, Wn48 = Hn48[o48], Wn48[:, o48]
    out["W2_48"] = (Wn48 / np.maximum(Wn48.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    out["H2_48"] = Hn48.astype(np.float32)
    return out


def load_stage3_fold(target_var: str, fold: int, pred_len: int, seq_len: int, device):
    kwargs = dict(fold=fold, pred_len=pred_len, seq_len=seq_len,
                  target_var=target_var, use_weather=False, use_poi=False,
                  adj_variant="symmetric")
    if target_var == "volume":
        kwargs["norm"] = "train_max"
    data = adapter.load_urbanev_fold(**kwargs)
    out = {
        "A": torch.from_numpy(data["A"]).to(device),
        "zones": [str(z) for z in data["meta"]["zone_cols"]],
        "train_max": (np.asarray(data["scalers"]["target"].train_max, dtype=np.float32).reshape(-1)
                      if target_var == "volume" else None),
    }
    for s in ("train", "valid", "test"):
        X, Y = data[f"{s}_X"], data[f"{s}_Y"]
        n = len(X)
        t_idx = data["time"][s]
        hrs = np.asarray(t_idx.hour, dtype=np.int64)
        dow = np.asarray(t_idx.dayofweek, dtype=np.int64)
        in_h = np.lib.stride_tricks.sliding_window_view(hrs, seq_len)[:n]
        in_d = np.lib.stride_tricks.sliding_window_view(dow, seq_len)[:n]
        off = seq_len + pred_len - 1
        tg_h = hrs[off: off + n]
        tg_d = dow[off: off + n]
        assert (tg_h == np.asarray(data["target_time"][s].hour)).all()
        out[f"{s}_X"] = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).to(device)
        out[f"{s}_Y"] = torch.from_numpy(Y).to(device)
        out[f"{s}_in_h"] = torch.from_numpy(np.ascontiguousarray(in_h)).to(device)
        out[f"{s}_tg_h"] = torch.from_numpy(np.ascontiguousarray(tg_h)).to(device)
        out[f"{s}_in_d"] = torch.from_numpy(np.ascontiguousarray(in_d)).to(device)
        out[f"{s}_tg_d"] = torch.from_numpy(np.ascontiguousarray(tg_d)).to(device)
    return out


class BackboneToD(nn.Module):
    """EVGRUv4Backbone augmented with explicit Hour-of-Day, Day-of-Week,
    and per-zone embeddings (fair STAEformer-style time-feature competitor)."""

    def __init__(self, seq: int, adj_dense: torch.Tensor, node: int = 275,
                 gcn_out: int = 32, gru_hidden_dim: int = 32):
        super().__init__()
        self.nodes = node
        self.seq_len = seq
        self.gru_hidden_dim = gru_hidden_dim
        self.encoder = nn.Conv2d(node, node, (1, 1))
        self.gru = nn.GRU(input_size=6, hidden_size=gru_hidden_dim, num_layers=1, batch_first=True)
        self.gcn = nn.Linear(seq, gcn_out)
        self.act = nn.ReLU()
        self.hour_emb = nn.Embedding(24, 8)
        self.dow_emb = nn.Embedding(7, 4)
        self.zone_emb = nn.Embedding(node, 8)
        self.decoder = nn.Sequential(
            nn.Linear(seq + gcn_out + gru_hidden_dim + 17 + 8, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        deg = torch.diag(torch.sum(adj_dense, dim=0))
        deg_delta = torch.linalg.inv(torch.sqrt(deg))
        self.register_buffer("A", deg_delta @ adj_dense @ deg_delta)

    @staticmethod
    def _time_feats(h: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        hf = h.float() * (2.0 * np.pi / 24.0)
        df = d.float() * (2.0 * np.pi / 7.0)
        wk = (d >= 5).float()
        return torch.stack([torch.sin(hf), torch.cos(hf),
                            torch.sin(df), torch.cos(df), wk], dim=-1)

    def forward(self, occ, in_h, tg_h, in_d, tg_d):
        B, N, T = occ.shape
        x = self.encoder(occ.unsqueeze(-1))                       # (B, N, T, 1)
        tf_in = self._time_feats(in_h, in_d).unsqueeze(1).expand(B, N, T, 5)
        x_gru = torch.cat([x, tf_in], dim=-1).reshape(B * N, T, 6)
        gru_out, _ = self.gru(x_gru)
        gru_last = gru_out[:, -1, :].reshape(B, N, self.gru_hidden_dim)

        gcn_out = self.act(torch.matmul(self.A, self.gcn(x.squeeze(-1))))

        tf_tg = torch.cat([
            self.hour_emb(tg_h),
            self.dow_emb(tg_d),
            self._time_feats(tg_h, tg_d),
        ], dim=-1).unsqueeze(1).expand(B, N, 17)
        ze = self.zone_emb.weight.unsqueeze(0).expand(B, N, 8)
        comb = torch.cat([occ, gru_last, gcn_out, tf_tg, ze], dim=-1)
        return self.decoder(comb).squeeze(-1)


class FlexibleAnchoredEVGRU(nn.Module):
    """Unified static or Ridge-MAP window-adaptive anchored EVGRUv4 for:
      - NMF rank K in {1, 2, 3}
      - Unrestricted empirical 24h shape ('emp24')
      - Weekday/Weekend 48h shape ('wknd48')"""

    def __init__(self, seq: int, adj_dense: torch.Tensor, anchor_kind: str,
                 adaptive: bool, anchors: dict, node: int = 275,
                 kappa_init: float = 2.0):
        super().__init__()
        self.backbone = EVGRUv4Backbone(seq=seq, adj_dense=adj_dense, n_fea=1,
                                        node=node, gcn_out=32, gcn_layers=1,
                                        gru_hidden_dim=32, gru_layers=1)
        self.anchor_kind = anchor_kind
        self.adaptive = adaptive
        self.is_48 = anchor_kind in ("wknd48", "k2wknd48")
        self.M = 48.0 if self.is_48 else 24.0

        theta_init = torch.from_numpy(anchors["theta"].astype(np.float32))
        self.register_buffer("theta_init", theta_init)
        self.theta_raw = nn.Parameter(logit(theta_init))

        if anchor_kind in ("k1", "k2", "k3"):
            K = int(anchor_kind[1])
            self.K = K
            W_init = torch.from_numpy(anchors[f"W{K}"].astype(np.float32))
            H_init = torch.from_numpy(anchors[f"H{K}"].astype(np.float32))
            self.register_buffer("W_nmf", W_init)
            self.w_logits = nn.Parameter(torch.log(W_init.clamp(min=1e-6)))
            self.h_raw = nn.Parameter(inv_softplus(24.0 * H_init))
        elif anchor_kind == "k2wknd48":
            self.K = 2
            W_init = torch.from_numpy(anchors["W2_48"].astype(np.float32))
            H_init = torch.from_numpy(anchors["H2_48"].astype(np.float32))
            self.register_buffer("W_nmf", W_init)
            self.w_logits = nn.Parameter(torch.log(W_init.clamp(min=1e-6)))
            self.h_raw = nn.Parameter(inv_softplus(48.0 * H_init))
        elif anchor_kind in ("emp24", "wknd48"):
            self.K = 0
            key = "S_emp24" if anchor_kind == "emp24" else "S_wknd48"
            S_init = torch.from_numpy(anchors[key].astype(np.float32))
            self.register_buffer("S_init", S_init)
            self.s_raw = nn.Parameter(inv_softplus(S_init))
        else:
            raise ValueError(anchor_kind)

        if adaptive:
            k0 = torch.full((node,), float(kappa_init), dtype=torch.float32)
            self.kappa_raw = nn.Parameter(inv_softplus(k0))

    def theta(self) -> torch.Tensor:
        return torch.sigmoid(self.theta_raw)

    def shape_matrix(self) -> torch.Tensor:
        if self.K > 0:
            W = torch.softmax(self.w_logits, dim=1)
            H_pos = F.softplus(self.h_raw)
            if self.adaptive:
                H = self.M * H_pos / H_pos.sum(dim=1, keepdim=True).clamp(min=1e-6)
            else:
                H = H_pos
            return W @ H                                           # (N, 24)
        M = 48.0 if self.is_48 else 24.0
        S_pos = F.softplus(self.s_raw)
        return M * S_pos / S_pos.sum(dim=1, keepdim=True).clamp(min=1e-6)

    def forward(self, occ, in_h, tg_h, in_d, tg_d):
        idx_in = ((in_d >= 5).long() * 24 + in_h) if self.is_48 else in_h
        idx_tg = ((tg_d >= 5).long() * 24 + tg_h) if self.is_48 else tg_h
        S = self.shape_matrix()                                    # (N, M)
        theta = self.theta()                                       # (N,)

        if not self.adaptive:
            Bm = theta.unsqueeze(1) * S
            b_in = Bm[:, idx_in].permute(1, 0, 2)
            b_out = Bm[:, idx_tg].t()
        else:
            s_in = S[:, idx_in].permute(1, 0, 2)                   # (B, N, seq)
            s_out = S[:, idx_tg].t()                               # (B, N)
            kappa = F.softplus(self.kappa_raw).unsqueeze(0)        # (1, N)
            num = (occ * s_in).sum(dim=-1) + kappa * theta.unsqueeze(0)
            den = (s_in * s_in).sum(dim=-1) + kappa
            alpha = (num / den).clamp(0.0, 2.0)                    # (B, N)
            b_in = alpha.unsqueeze(-1) * s_in
            b_out = alpha * s_out

        resid = self.backbone(occ - b_in)
        return b_out + resid

    def reg_loss(self, lam_theta: float = 1e-3, lam_w: float = 1e-3) -> torch.Tensor:
        reg = lam_theta * torch.sum((self.theta() - self.theta_init) ** 2)
        if self.K >= 2:
            W = torch.softmax(self.w_logits, dim=1)
            reg = reg + lam_w * torch.sum((W - self.W_nmf) ** 2)
        elif self.K == 0:
            S = self.shape_matrix()
            reg = reg + lam_w * torch.mean((S - self.S_init) ** 2) * S.size(0)
        return reg


def build_arm(arm: str, seq: int, adj_cpu: torch.Tensor, anchors: dict):
    if arm == "backbone_mae":
        return EVGRUv4Backbone(seq=seq, adj_dense=adj_cpu, n_fea=1, node=275,
                               gcn_out=32, gcn_layers=1, gru_hidden_dim=32, gru_layers=1)
    if arm == "backbone_tod_mae":
        return BackboneToD(seq=seq, adj_dense=adj_cpu, node=275, gcn_out=32, gru_hidden_dim=32)
    parts = arm.split("_")  # e.g. static_k2_mae or adapt_emp24_mae
    adaptive = (parts[0] == "adapt")
    kind = parts[1]
    return FlexibleAnchoredEVGRU(seq=seq, adj_dense=adj_cpu, anchor_kind=kind,
                                 adaptive=adaptive, anchors=anchors, node=275)

