"""
evgru_v4.py — Stage 2.5: EVGRU v4 = UrbanEV reference Gcnlstm dataflow with
the LSTM cell swapped for GRU (+ optional archetype-anchored residual).

Reference being replicated: /root/projects/urbanev/code/baselines.py:188-249
(class Gcnlstm), instantiated as in utils.py:151-152 (load_net):
    Gcnlstm(seq_len=12, n_fea=1, node=275, gcn_out=32, gcn_layers=1,
            lstm_hidden_dim=32, lstm_layers=1, hidden_dim=32)
NOTE the load_net call overrides the class defaults (256/2) — the published
GCN-LSTM 0.0648 was trained with hidden 32, 1 LSTM layer. We match the CALL.

Reference dataflow (replicated verbatim in EVGRUv4Backbone.forward):
    occ (B, N, seq) rate space
      -> unsqueeze(-1)                       (B, N, seq, 1)
      -> Conv2d(N, N, (1, n_fea)) 'encoder'  (B, N, seq, 1)   node-mixing conv
      -> [recurrent branch] view(B*N, seq, 1) -> nn.GRU(1->32, 1 layer)
         last timestep -> (B, N, 32)          per-zone state within the window
      -> [GCN branch]      view(B, N, seq) -> Linear(seq->32) -> A_delta @ .
         -> ReLU -> (B, N, 32)               1 layer
      -> concat(occ, gru_last, gcn) (B, N, seq+64) -> Linear(->1) -> (B, N)
    A_delta = D^-1/2 A D^-1/2 with deg = column sums (baselines.py:215-219,
    computed identically here, incl. torch.linalg.inv of the sqrt-degree diag).

Single-step direct target (utils.py create_rnn_data): one scalar per zone at
t + seq_len + pred_len - 1. Output squeeze: reference uses torch.squeeze();
we use squeeze(-1), identical for every batch this project runs (B>1, N=275)
and safe for B=1.

Two changes ONLY vs the reference (per the Stage 2.5 spec):
  (a) nn.LSTM -> nn.GRU (same input size 1, hidden 32, 1 layer, batch_first).
  (b) EVGRUv4Anchored wraps the identical backbone with the archetype anchor:
        B[n,h]   = sigmoid(theta_n) * sum_k softmax(W)[n,k] * softplus(H)[k,h]
        input    x_tilde[t] = x[t] - B[n, h(t)]        (h(t) from timestamps)
        output   D_hat[b,n] = B[n, h(t')] + R[b,n]     (R = backbone output)
        loss     MAE(D_hat, Y) + 1e-3*||sigmoid(theta)-theta_init||^2
                              + 1e-3*||softmax(W)-W_NMF||_F^2
      Parameterisation/init identical to the validated Stage 2.4 machinery
      (evgru_v3_4_full.py): theta_raw = inverse-sigmoid(theta_init),
      w_logits = log(W_norm), h_raw = softplus^-1(H_init).

H INIT SCALE (the one interpretive decision, verified numerically in
__main__): the K=2 NMF factorises diurnal_matrix ~= W_raw @ H_unit with
H rows unit-sum, and theta_init = per-zone mean = rowsum(W_raw)/24. In the
(sigmoid(theta), softmax(W), softplus(H)) basis the H that reproduces the SAME
NMF reconstruction is H_init = 24 * H_unit:
    sigmoid(theta_n)*sum_k softmax(W)[n,k]*24*H_unit[k,h]
      = (rowsum_n/24) * 24 * sum_k (W_raw[n,k]/rowsum_n) * H_unit[k,h]
      = (W_raw @ H_unit)[n,h].
Initialising with H_unit directly would make B(init) 1/24 of the data level,
i.e. NOT the NMF baseline. So "W/H init from NMF" is implemented as the NMF
reconstruction expressed in this parameterisation: h_raw = softplus^-1(24*H).
"""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))

from evgru_v3_4_full import load_nmf_init, load_theta_init  # validated loaders


class EVGRUv4Backbone(nn.Module):
    """Reference Gcnlstm (baselines.py:188-249) with nn.LSTM -> nn.GRU.

    Constructor signature/values mirror utils.py:151-152. n_fea fixed at 1
    (exp.sh protocol: add_feat='None')."""

    def __init__(self, seq: int, adj_dense: torch.Tensor, n_fea: int = 1,
                 node: int = 275, gcn_out: int = 32, gcn_layers: int = 1,
                 gru_hidden_dim: int = 32, gru_layers: int = 1):
        super().__init__()
        self.nodes = node
        self.seq_len = seq
        self.num_feat = n_fea
        self.gru_hidden_dim = gru_hidden_dim
        self.gcn_out = gcn_out

        # GCN layers — verbatim structure (baselines.py:203-207)
        self.gcn_layers_list = nn.ModuleList()
        for i in range(gcn_layers):
            in_dim = seq * n_fea if i == 0 else gcn_out
            self.gcn_layers_list.append(nn.Linear(in_dim, gcn_out))
        self.act = nn.ReLU()

        # node-mixing conv encoder — verbatim (baselines.py:209)
        self.encoder = nn.Conv2d(self.nodes, self.nodes, (1, n_fea))

        # THE cell swap: nn.LSTM -> nn.GRU (only change a)
        self.gru = nn.GRU(input_size=n_fea, hidden_size=gru_hidden_dim,
                          num_layers=gru_layers, batch_first=True)

        self.decoder = nn.Linear(seq + gcn_out + gru_hidden_dim, 1)

        # A_delta — verbatim computation (baselines.py:215-219)
        deg = torch.sum(adj_dense, dim=0)
        deg = torch.diag(deg)
        deg_delta = torch.linalg.inv(torch.sqrt(deg))
        a_delta = torch.matmul(torch.matmul(deg_delta, adj_dense), deg_delta)
        self.register_buffer("A", a_delta)   # buffer (vs plain attr) so .to(device) works

    def forward(self, occ: torch.Tensor) -> torch.Tensor:
        """occ (B, N, seq) -> (B, N). Mirrors baselines.py:221-249 line-for-line
        (n_fea=1 path; the extra_feat branch is dead under the exp.sh protocol)."""
        x = occ.clone().unsqueeze(-1)                       # (B, N, seq, 1)
        x = self.encoder(x)                                 # (B, N, seq, 1)
        x_copy = x.clone().unsqueeze(-1)                    # (B, N, seq, 1, 1)
        batch_size = x_copy.size(0)

        # recurrent branch — per-zone sequences (baselines.py:232-235)
        x_gru = x_copy.view(batch_size * self.nodes, self.seq_len, self.num_feat)
        gru_out, _ = self.gru(x_gru)
        gru_out = gru_out.view(batch_size, self.nodes, self.seq_len,
                               self.gru_hidden_dim)

        # GCN branch — off the same encoder output (baselines.py:238-242)
        gcn_out = x.view(batch_size, self.nodes, self.seq_len * self.num_feat)
        for gcn_layer in self.gcn_layers_list:
            gcn_out = gcn_layer(gcn_out)
            gcn_out = torch.matmul(self.A, gcn_out)
            gcn_out = self.act(gcn_out)

        combined_out = torch.cat((occ, gru_out[:, :, -1, :], gcn_out), dim=-1)
        x = self.decoder(combined_out)
        return x.squeeze(-1)                                # (B, N)


class EVGRUv4Anchored(nn.Module):
    """EVGRUv4Backbone + archetype-anchored residual (change b)."""

    def __init__(self, seq: int, adj_dense: torch.Tensor, n_fea: int = 1,
                 node: int = 275, gcn_out: int = 32, gcn_layers: int = 1,
                 gru_hidden_dim: int = 32, gru_layers: int = 1,
                 w_init: np.ndarray = None, h_init: np.ndarray = None,
                 theta_init: np.ndarray = None):
        super().__init__()
        self.backbone = EVGRUv4Backbone(seq, adj_dense, n_fea, node, gcn_out,
                                        gcn_layers, gru_hidden_dim, gru_layers)

        if w_init is None or h_init is None:
            w_init, h_init, _ = load_nmf_init()
        if theta_init is None:
            theta_init = load_theta_init()[0]
        theta_init = np.asarray(theta_init, np.float32)
        w_init = np.asarray(w_init, np.float32)
        h_init = np.asarray(h_init, np.float32)
        assert theta_init.shape == (node,) and w_init.shape == (node, 2) \
            and h_init.shape == (2, 24)

        self.register_buffer("theta_init", torch.from_numpy(theta_init))
        self.register_buffer("W_nmf", torch.from_numpy(w_init))
        # inverse sigmoid: sigmoid(theta_raw) == theta_init exactly at init
        self.theta_raw = nn.Parameter(
            torch.log(self.theta_init) - torch.log1p(-self.theta_init))
        # softmax(log W) == W (rows already sum to 1)
        self.w_logits = nn.Parameter(torch.log(self.W_nmf.clamp(min=1e-6)))
        # H scale: 24x the unit-sum NMF rows -> B(init) == NMF reconstruction
        # of the diurnal matrix (see module docstring).
        h24 = torch.from_numpy(24.0 * h_init).clamp(min=1e-6)
        self.h_raw = nn.Parameter(torch.log(torch.expm1(h24)))   # softplus^-1

    # ── constrained parameter access (Stage 2.4 conventions) ────────────────
    def theta(self) -> torch.Tensor:
        return torch.sigmoid(self.theta_raw)                 # (N,) in (0,1)

    def W(self) -> torch.Tensor:
        return torch.softmax(self.w_logits, dim=1)           # (N, 2) simplex rows

    def H(self) -> torch.Tensor:
        return F.softplus(self.h_raw)                        # (2, 24) >= 0

    def base(self) -> torch.Tensor:
        """Anchor baseline B[n,h] (N, 24)."""
        return self.theta().unsqueeze(1) * (self.W() @ self.H())

    def forward(self, occ: torch.Tensor, input_hours: torch.Tensor,
                target_hour: torch.Tensor) -> torch.Tensor:
        """occ (B, N, seq); input_hours (B, seq) int64; target_hour (B,) int64.
        Returns D_hat (B, N) = B[n, h(t')] + backbone(occ - B[n, h(t)])."""
        Bm = self.base()                                     # (N, 24)
        b_in = Bm[:, input_hours].permute(1, 0, 2)           # (B, N, seq)
        resid = self.backbone(occ - b_in)                    # (B, N)
        b_out = Bm[:, target_hour].t()                       # (B, N)
        return b_out + resid

    def loss(self, occ, input_hours, target_hour, y_true,
             lam_theta: float = 1e-3, lam_w: float = 1e-3):
        d_hat = self.forward(occ, input_hours, target_hour)
        mae = torch.mean(torch.abs(d_hat - y_true))
        reg_t = torch.sum((self.theta() - self.theta_init) ** 2)
        reg_w = torch.sum((self.W() - self.W_nmf) ** 2)
        return (mae + lam_theta * reg_t + lam_w * reg_w,
                mae.detach(), reg_t.detach(), reg_w.detach())


def build_models(adj_dense: torch.Tensor, seq: int = 12, node: int = 275):
    """Both Stage 2.5 models with the reference load_net hyperparameters."""
    backbone = EVGRUv4Backbone(seq=seq, adj_dense=adj_dense, n_fea=1, node=node,
                               gcn_out=32, gcn_layers=1, gru_hidden_dim=32,
                               gru_layers=1)
    anchored = EVGRUv4Anchored(seq=seq, adj_dense=adj_dense, n_fea=1, node=node,
                               gcn_out=32, gcn_layers=1, gru_hidden_dim=32,
                               gru_layers=1)
    return backbone, anchored


if __name__ == "__main__":
    import pandas as pd
    A = torch.tensor(pd.read_csv(_os.path.join(_REPO_ROOT, "data", "adj_sym.csv"),
                                 header=0).to_numpy(np.float32))
    bb, an = build_models(A)
    for name, m in (("EVGRUv4Backbone", bb), ("EVGRUv4Anchored", an)):
        total = sum(p.numel() for p in m.parameters())
        print(f"{name}: {total:,} parameters")
        for pname, p in m.named_parameters():
            print(f"  {pname:32s} {tuple(p.shape)!s:16s} {p.numel():>8,}")

    # init-fidelity + anchor-scale verification
    w, h, zones = load_nmf_init()
    t, tz = load_theta_init()
    assert zones == tz
    print(f"\ninit fidelity: max|theta()-init| = "
          f"{(an.theta() - an.theta_init).abs().max():.2e}, "
          f"max|W()-W_nmf| = {(an.W() - an.W_nmf).abs().max():.2e}, "
          f"max|H()-24*H_nmf| = {(an.H() - torch.from_numpy(24 * h)).abs().max():.2e}")

    Bm = an.base().detach().numpy()                          # (N, 24)
    # check: B(init) must equal the NMF reconstruction W_raw @ H_unit
    # (up to theta_init being the empirical mean, not the NMF row-sum/24)
    W_raw = pd.read_csv(_os.path.join(_REPO_ROOT, "verification", "archetype_K2_W_norm.csv"))
    Wr = W_raw[["w_raw_0", "w_raw_1"]].to_numpy(np.float32)
    nmf_recon = Wr @ h                                       # (N, 24)
    err = np.abs(Bm - nmf_recon).max()
    print(f"max|B(init) - W_raw@H_unit (NMF reconstruction)| = {err:.2e}")
    diur = pd.read_csv(_os.path.join(_REPO_ROOT, "verification", "diurnal_matrix.csv"),
                       index_col=0).to_numpy(np.float32)
    if diur.shape == Bm.T.shape:
        diur = diur.T
    print(f"MAE(B(init), empirical diurnal matrix) = "
          f"{np.abs(Bm - diur).mean():.5f}  (NMF K=2 truncation error)")

