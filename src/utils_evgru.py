"""
utils_evgru.py — Shared utilities for EVGRU v2 (learnable theta_n).

Covers:
  - Loading and downsampling chengdu_didi.npz from 15-min to hourly
  - Chronological 80/10/10 train/val/test split over all 180 days
  - Pearson Top-K correlation graph construction (rebuilt from new train window)
  - gamma(t) lookup table from literature
  - Metric computation (MAE, RMSE, R^2, MAPE)
"""

import os
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ── Constants from literature ────────────────────────────────────────────────
THETA_0 = 0.30                       # IEA 2024 nationwide average
GAMMA_NIGHT = 0.10                   # 0-6h
GAMMA_MORN  = 0.18                   # 6-12h
GAMMA_AFTN  = 0.22                   # 12-18h
GAMMA_EVE   = 0.30                   # 18-24h


def gamma_of_hour(hour: int) -> float:
    """Time-of-day charging probability lookup."""
    if hour < 6:    return GAMMA_NIGHT
    elif hour < 12: return GAMMA_MORN
    elif hour < 18: return GAMMA_AFTN
    else:           return GAMMA_EVE


def load_hourly_data(npz_path: str) -> np.ndarray:
    """
    Load chengdu_didi.npz and downsample 15-min -> hourly via mean of 4.

    Returns:
        np.ndarray of shape (T_hourly, N) where T_hourly = 4320, N = 524.
    """
    raw = np.load(npz_path, allow_pickle=True)['data'].squeeze()    # (17280, 524)
    T_15min, N = raw.shape
    assert T_15min == 17280, f"Expected 17280 timesteps, got {T_15min}"
    assert N == 524, f"Expected 524 nodes, got {N}"

    raw_hourly = raw.reshape(-1, 4, N).mean(axis=1)                 # (4320, 524)
    return raw_hourly.astype(np.float32)


def chronological_split_indices(T: int, train_frac=0.8, val_frac=0.1):
    """
    80/10/10 chronological split over T timesteps.

    Returns:
        (train_end, val_end, test_end) — slice end indices.
    """
    train_end = int(T * train_frac)
    val_end   = int(T * (train_frac + val_frac))
    test_end  = T
    return train_end, val_end, test_end


def build_topk_correlation_graph(traffic_train: np.ndarray, top_k: int = 10) -> np.ndarray:
    """
    Build a symmetric Pearson Top-K adjacency matrix from training-window traffic.

    Args:
        traffic_train: (T_train, N) array of traffic flow over training window only
        top_k: keep top-K correlated neighbours per node

    Returns:
        adj: (N, N) symmetric, non-negative correlation-weighted adjacency
    """
    N = traffic_train.shape[1]
    corr = np.corrcoef(traffic_train.T)
    np.fill_diagonal(corr, 0.0)

    adj = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        top_idx = np.argsort(corr[i])[-top_k:]
        adj[i, top_idx] = corr[i, top_idx]

    # Symmetrise and clip to non-negative
    adj = np.maximum(adj, adj.T)
    adj[adj < 0] = 0
    return adj


def normalise_adj(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalisation:  D^(-1/2) A D^(-1/2)."""
    deg = adj.sum(1)
    d_inv_sqrt = np.zeros_like(deg)
    nonzero = deg > 0
    d_inv_sqrt[nonzero] = deg[nonzero] ** -0.5
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return D_inv_sqrt @ adj @ D_inv_sqrt


def compute_metrics(true_demand: np.ndarray, pred_demand: np.ndarray) -> dict:
    """
    MAE, RMSE, R^2, MAPE on EV demand (post-conversion, original scale).

    Args:
        true_demand: (T_test, N) ground-truth EV demand
        pred_demand: (T_test, N) predicted EV demand
    """
    mae  = mean_absolute_error(true_demand, pred_demand)
    rmse = float(np.sqrt(mean_squared_error(true_demand, pred_demand)))
    r2   = r2_score(true_demand.flatten(), pred_demand.flatten())

    mask = true_demand > 0.01
    if mask.any():
        mape = np.mean(np.abs((true_demand[mask] - pred_demand[mask]) / true_demand[mask])) * 100
    else:
        mape = float('nan')

    return {'MAE': float(mae), 'RMSE': rmse, 'R2': float(r2), 'MAPE': float(mape)}


def gamma_vector_for_indices(time_indices: np.ndarray) -> np.ndarray:
    """Vector of gamma(t mod 24) values for an array of absolute hour indices."""
    return np.array([gamma_of_hour(int(t) % 24) for t in time_indices], dtype=np.float32)


def set_all_seeds(seed: int):
    """Deterministic seeding for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
