"""
eval_multihorizon.py — multi-horizon evaluation of trained EVGRU checkpoints.

Loads a trained checkpoint (single-step model trained with train_main.py) and
performs recursive forecasting at H ∈ {1, 6, 12, 24} steps ahead. No retraining.

Recursive forecasting protocol
------------------------------
For each test starting index t:
  - Take the last L=12 hours of OBSERVED traffic up to time t-1.
  - Predict X_hat[t]  (1-step ahead).
  - To predict t+1: append X_hat[t] to the input window and predict again.
  - Repeat until reaching t+H-1.
  - Convert: D_hat[t+h] = X_hat[t+h] * theta_n * gamma(t+h)
  - Compare against D_true[t+h] = X_true[t+h] * theta_0 * gamma(t+h)

Usage:
    CUDA_VISIBLE_DEVICES=0 python eval_multihorizon.py \
        --ckpt runs/checkpoints/seed42_lam0.01.pt \
        --data chengdu_didi.npz \
        --graph adjacency_180d.npy \
        --horizons 1 6 12 24
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

from utils_evgru import (
    THETA_0, load_hourly_data, chronological_split_indices,
    build_topk_correlation_graph, normalise_adj,
    compute_metrics, gamma_vector_for_indices, set_all_seeds,
)
from evgru_learnable import EVGRULearnable


LOOKBACK = 12       # must match train_main.py
TOP_K    = 10


def recursive_forecast(model: EVGRULearnable,
                       adj_tensor: torch.Tensor,
                       data_scaled: np.ndarray,
                       start_idx: int,
                       horizon: int,
                       device: torch.device) -> np.ndarray:
    """
    Predict horizon-many steps ahead from start_idx using recursive single-step forecasting.

    Args:
        data_scaled: (T, N) full scaled traffic series
        start_idx:   index of the first step we want to predict (i.e., we use
                     data_scaled[start_idx-LOOKBACK : start_idx] as the input window)
        horizon:     number of steps to roll forward (1, 6, 12, 24, ...)

    Returns:
        preds_scaled: (horizon, N) predicted scaled traffic
    """
    N = data_scaled.shape[1]
    window = data_scaled[start_idx - LOOKBACK : start_idx].copy()    # (LOOKBACK, N)
    out = np.zeros((horizon, N), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for h in range(horizon):
            x = torch.from_numpy(window).float().unsqueeze(0).to(device)   # (1, L, N)
            pred = model.forward_traffic(x, adj_tensor).cpu().numpy()[0]   # (N,)
            out[h] = pred
            # Slide window: drop oldest, append prediction
            window = np.concatenate([window[1:], pred[None, :]], axis=0)
    return out


def evaluate_horizon(model: EVGRULearnable,
                     adj_tensor: torch.Tensor,
                     raw_scaled: np.ndarray,
                     scaler: MinMaxScaler,
                     val_end: int, test_end: int,
                     theta_np: np.ndarray,
                     horizon: int,
                     device: torch.device) -> dict:
    """Evaluate the model at a fixed horizon over the entire test set."""
    # Test starts at the first index where we have a full LOOKBACK history
    first_pred_idx = val_end                     # first time step we predict
    last_pred_idx  = test_end - horizon          # so that t + horizon <= test_end
    if last_pred_idx <= first_pred_idx:
        return {'MAE': float('nan'), 'RMSE': float('nan'),
                'R2': float('nan'),  'MAPE': float('nan'),
                'horizon': horizon, 'n_predictions': 0}

    n_starts = last_pred_idx - first_pred_idx
    all_pred_h = np.zeros((n_starts, raw_scaled.shape[1]), dtype=np.float32)
    all_true_h = np.zeros_like(all_pred_h)
    all_h_indices = np.zeros(n_starts, dtype=np.int64)

    print(f"  [horizon={horizon:>2d}h] rolling forecast over {n_starts} starts …", flush=True)
    for i, t0 in enumerate(range(first_pred_idx, last_pred_idx)):
        preds_scaled = recursive_forecast(model, adj_tensor, raw_scaled,
                                          start_idx=t0, horizon=horizon, device=device)
        # Take only the H-th prediction (H steps ahead)
        all_pred_h[i] = preds_scaled[horizon - 1]
        all_true_h[i] = raw_scaled[t0 + horizon - 1]
        all_h_indices[i] = t0 + horizon - 1

    # Inverse-transform to original units
    pred_traffic = scaler.inverse_transform(all_pred_h)
    true_traffic = scaler.inverse_transform(all_true_h)

    # Demand conversion
    gamma_vec = gamma_vector_for_indices(all_h_indices)        # (n_starts,)
    pred_demand = pred_traffic * theta_np[None, :] * gamma_vec[:, None]
    true_demand = true_traffic * THETA_0       * gamma_vec[:, None]

    metrics = compute_metrics(true_demand, pred_demand)
    metrics['horizon']       = horizon
    metrics['n_predictions'] = int(n_starts)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt',     type=str, required=True,
                        help='path to a checkpoint produced by train_main.py')
    parser.add_argument('--data',     type=str, default='chengdu_didi.npz')
    parser.add_argument('--graph',    type=str, default='adjacency_180d.npy')
    parser.add_argument('--horizons', type=int, nargs='+', default=[1, 6, 12, 24])
    parser.add_argument('--outdir',   type=str, default='runs/horizons')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # Load data and rebuild splits identically to training
    print(f"[load] device={device}  data={args.data}")
    raw_hourly = load_hourly_data(args.data)
    T, N = raw_hourly.shape
    train_end, val_end, test_end = chronological_split_indices(T, 0.8, 0.1)

    # Graph (must already exist from training; otherwise rebuild now)
    if Path(args.graph).exists():
        adj = np.load(args.graph).astype(np.float32)
    else:
        print(f"[graph] {args.graph} not found, rebuilding from train window …")
        adj_raw = build_topk_correlation_graph(raw_hourly[:train_end], top_k=TOP_K)
        adj     = normalise_adj(adj_raw).astype(np.float32)
        np.save(args.graph, adj)
    adj_tensor = torch.from_numpy(adj).to(device)

    # Same scaler as training (fit on raw train window)
    scaler     = MinMaxScaler().fit(raw_hourly[:train_end])
    raw_scaled = scaler.transform(raw_hourly).astype(np.float32)

    # Load checkpoint
    print(f"[ckpt] loading {args.ckpt}")
    ckpt   = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = ckpt['config']
    seed_value = int(config.get('seed', 42))
    set_all_seeds(seed_value)

    model = EVGRULearnable(
        n_nodes=config['n_nodes'],     hidden_dim=config['hidden_dim'],
        gcn_layers=config['gcn_layers'], gru_layers=config['gru_layers'],
        dropout=config['dropout'],     theta_init=config['theta_init'],
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    # Extract learned theta
    theta_np = model.theta_clipped().detach().cpu().numpy()        # (N,)

    # Evaluate across horizons
    results_per_h = {}
    for h in args.horizons:
        m = evaluate_horizon(model, adj_tensor, raw_scaled, scaler,
                             val_end, test_end, theta_np, horizon=h, device=device)
        results_per_h[str(h)] = m
        print(f"  [horizon={h:>2d}h] MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  "
              f"R2={m['R2']:.4f}  MAPE={m['MAPE']:.2f}%  (n={m['n_predictions']})")

    # Save results next to the checkpoint
    ckpt_stem = Path(args.ckpt).stem
    out_file  = out / f'horizons_{ckpt_stem}.json'
    with open(out_file, 'w') as f:
        json.dump({
            'ckpt': args.ckpt, 'config': config,
            'horizons': args.horizons, 'results': results_per_h,
        }, f, indent=2)
    print(f"\n[done] saved -> {out_file}")


if __name__ == '__main__':
    main()
