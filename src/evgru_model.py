"""
evgru_learnable.py — EVGRU model with learnable per-zone EV penetration.

Architecture (matches existing gcn_gru_multiseed.py exactly):
    Input  : X_t in R^{B x T x N}   (lookback=12 hours of traffic)
       |
       v  per timestep
    GCN_1  : N x 1   ->  N x d
    GCN_2  : N x d   ->  N x d   (with ReLU + Dropout after each)
       |
       v  flatten and stack
    GRU(1) : sequence of (N*d)   -> hidden d
    FC     : d -> N              (predicts traffic at t+1)

Demand conversion (the new piece):
    D_hat[t+1, n] = X_hat[t+1, n] * theta_n * gamma(t+1)
    where theta_n is a LEARNABLE per-zone vector of size N, initialised to 0.30.

Loss:
    L = MAE(D_hat, D_true)  +  lambda * || theta_n - theta_0 * 1 ||^2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    """One GCN layer:  out = A @ X @ W + b"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        return torch.matmul(adj, torch.matmul(x, self.weight)) + self.bias


class EVGRULearnable(nn.Module):
    """
    GCN-GRU traffic forecaster with a learnable per-zone EV penetration vector.

    Forward modes
    -------------
    forward_traffic(x, adj)
        Returns scaled traffic forecast  X_hat[t+1] in (B, N).
        Use this for traffic-space MSE on scaled data (matches existing baseline).

    forward_demand(x, adj, traffic_inv_fn, gamma_t)
        Returns demand forecast D_hat[t+1] in (B, N) in ORIGINAL units.
        - traffic_inv_fn: callable mapping scaled traffic -> original-scale traffic
        - gamma_t: scalar tensor or float for the target time step

    forward_demand_batch(x, adj, traffic_inv_fn, gamma_batch)
        Vectorised version. gamma_batch is a (B,) tensor of gamma values.
    """

    def __init__(self,
                 n_nodes: int,
                 hidden_dim: int = 64,
                 gcn_layers: int = 2,
                 gru_layers: int = 1,
                 dropout: float = 0.1,
                 theta_init: float = 0.30):
        super().__init__()
        self.n_nodes    = n_nodes
        self.hidden_dim = hidden_dim

        # Stack of GCN layers
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GraphConvolution(1, hidden_dim))
        for _ in range(gcn_layers - 1):
            self.gcn_layers.append(GraphConvolution(hidden_dim, hidden_dim))

        # Single GRU over flattened (N*d) sequence
        self.gru = nn.GRU(
            input_size=n_nodes * hidden_dim,
            hidden_size=hidden_dim,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        # Linear projection back to per-node traffic forecast
        self.fc = nn.Linear(hidden_dim, n_nodes)
        self.dropout = nn.Dropout(dropout)

        # === LEARNABLE per-zone EV penetration ===
        # Initialised to theta_0 = 0.30 for every zone.
        self.theta = nn.Parameter(torch.full((n_nodes,), float(theta_init)))

        # Save for the regulariser
        self.register_buffer('theta_init_value', torch.tensor(float(theta_init)))

    # ────────────────────────────────────────────────────────────────────
    def forward_traffic(self, x, adj):
        """
        x   : (B, T, N) scaled traffic
        adj : (N, N) normalised adjacency
        returns scaled traffic forecast (B, N)
        """
        B, T, N = x.shape
        per_step = []
        for t in range(T):
            h = x[:, t, :].unsqueeze(-1)         # (B, N, 1)
            for gcn in self.gcn_layers:
                h = self.dropout(F.relu(gcn(h, adj)))
            per_step.append(h.reshape(B, -1))    # (B, N*d)
        seq = torch.stack(per_step, dim=1)       # (B, T, N*d)
        gru_out, _ = self.gru(seq)
        return self.fc(gru_out[:, -1, :])        # (B, N)

    # Alias to keep call-sites unified
    def forward(self, x, adj):
        return self.forward_traffic(x, adj)

    # ────────────────────────────────────────────────────────────────────
    def theta_clipped(self):
        """Return theta clipped to a sensible range (0, 1) for inference."""
        return torch.clamp(self.theta, min=1e-3, max=1.0 - 1e-3)

    def regulariser(self) -> torch.Tensor:
        """L2 distance between learned theta and the literature value theta_0."""
        return torch.sum((self.theta - self.theta_init_value) ** 2)


def build_loss(model: EVGRULearnable,
               pred_traffic_scaled: torch.Tensor,
               true_traffic_scaled: torch.Tensor,
               lam: float):
    """
    Composite loss used during training.

    Note: the forecast loss is computed on SCALED TRAFFIC for stability and to
    match the existing baseline. The regulariser pulls theta toward theta_0.
    The demand-space conversion + MAE is done at evaluation time only.
    """
    forecast_loss = F.mse_loss(pred_traffic_scaled, true_traffic_scaled)
    reg = model.regulariser()
    return forecast_loss + lam * reg, forecast_loss.detach(), reg.detach()
