"""
train_main.py — EVGRU v2 main training script (FIXED v2: theta_n now in gradient path).

CRITICAL FIX vs v1:
  v1 computed the loss on SCALED TRAFFIC:  MSE(X_hat_scaled, X_true_scaled).
  theta_n was only applied at evaluation time, so it received zero gradient signal
  during training and remained locked at the initial value 0.30.

  v2 computes the loss in DEMAND SPACE on scaled values:
      D_hat_scaled  = X_hat_scaled  * theta_n * gamma(t)
      D_true_scaled = X_true_scaled * theta_0 * gamma(t)
      L_forecast    = MAE(D_hat_scaled, D_true_scaled)            # demand-space
      L_reg         = lambda * || theta_n - theta_0 * 1 ||^2
      L_total       = L_forecast + L_reg

  This routes the gradient through theta_n, making it genuinely learnable.

Usage (single GPU, single lambda value):
    CUDA_VISIBLE_DEVICES=0 python train_main.py --lam 0.01 --seeds 42 123 456
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

from utils_evgru import (
    THETA_0,
    load_hourly_data, chronological_split_indices,
    build_topk_correlation_graph, normalise_adj,
    compute_metrics, gamma_vector_for_indices, set_all_seeds,
    gamma_of_hour,
)
from evgru_learnable import EVGRULearnable


# ── Defaults (match existing gcn_gru_multiseed.py) ───────────────────────────
LOOKBACK   = 12
HIDDEN_DIM = 64
GCN_LAYERS = 2
GRU_LAYERS = 1
DROPOUT    = 0.1
BATCH_SIZE = 32
EPOCHS     = 100
LR         = 1e-3
PATIENCE   = 10
TOP_K      = 10
GRAD_CLIP  = 5.0


def build_gamma_table(device: torch.device) -> torch.Tensor:
    """Lookup table for gamma(hour_of_day) as a (24,) tensor on the target device."""
    tbl = torch.zeros(24, dtype=torch.float32)
    for h in range(24):
        tbl[h] = gamma_of_hour(h)
    return tbl.to(device)


class TrafficDatasetWithTime(Dataset):
    """
    Sliding-window dataset that ALSO returns the absolute hour index of the target.

    Constructed from a slice  data_full[offset : offset + len(slice)].
    For sample i:
        x        = slice[i : i + lookback]
        y        = slice[i + lookback]
        t_target = offset + i + lookback      (absolute hour in the 4320-hour series)
    """
    def __init__(self, data_slice: np.ndarray, lookback: int, offset: int):
        self.data     = data_slice
        self.lookback = lookback
        self.offset   = int(offset)

    def __len__(self):
        return len(self.data) - self.lookback

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.lookback]
        y = self.data[idx + self.lookback]
        t_target = self.offset + idx + self.lookback
        return (torch.from_numpy(x).float(),
                torch.from_numpy(y).float(),
                torch.tensor(t_target, dtype=torch.long))


def demand_space_loss(model: EVGRULearnable,
                      pred_traffic_scaled: torch.Tensor,
                      true_traffic_scaled: torch.Tensor,
                      t_target: torch.Tensor,
                      gamma_table: torch.Tensor,
                      lam: float):
    """
    Composite demand-space loss with theta_n in the gradient path.

    pred_traffic_scaled : (B, N)
    true_traffic_scaled : (B, N)
    t_target            : (B,) long
    gamma_table         : (24,) float
    """
    gamma_batch = gamma_table[t_target % 24]               # (B,)
    theta_n     = model.theta                              # (N,)  LEARNABLE

    pred_demand = pred_traffic_scaled * theta_n.unsqueeze(0) * gamma_batch.unsqueeze(1)
    true_demand = true_traffic_scaled * model.theta_init_value * gamma_batch.unsqueeze(1)

    forecast_loss = F.l1_loss(pred_demand, true_demand)     # MAE in demand-space
    reg           = model.regulariser()
    return forecast_loss + lam * reg, forecast_loss.detach(), reg.detach()


# ─────────────────────────────────────────────────────────────────────────────
def train_one_seed(seed: int,
                   data_scaled_full: np.ndarray,
                   adj_tensor: torch.Tensor,
                   scaler: MinMaxScaler,
                   train_end: int, val_end: int, test_end: int,
                   N: int, lam: float, device: torch.device,
                   gamma_table: torch.Tensor,
                   ckpt_path: Path) -> dict:
    set_all_seeds(seed)

    # --- Datasets and loaders ------------------------------------------------
    train_ds = TrafficDatasetWithTime(data_scaled_full[:train_end],
                                       LOOKBACK, offset=0)
    val_ds   = TrafficDatasetWithTime(data_scaled_full[train_end - LOOKBACK : val_end],
                                       LOOKBACK, offset=train_end - LOOKBACK)
    test_ds  = TrafficDatasetWithTime(data_scaled_full[val_end - LOOKBACK : test_end],
                                       LOOKBACK, offset=val_end - LOOKBACK)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # --- Model and optimiser -------------------------------------------------
    model = EVGRULearnable(
        n_nodes=N, hidden_dim=HIDDEN_DIM, gcn_layers=GCN_LAYERS,
        gru_layers=GRU_LAYERS, dropout=DROPOUT, theta_init=THETA_0,
    ).to(device)
    optimiser = optim.Adam(model.parameters(), lr=LR)

    best_val      = float('inf')
    patience_c    = 0
    best_state    = None
    theta_history = []

    # --- Training loop with early stopping ----------------------------------
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        ep_loss, ep_n = 0.0, 0
        for x, y, t_target in train_loader:
            x        = x.to(device, non_blocking=True)
            y        = y.to(device, non_blocking=True)
            t_target = t_target.to(device, non_blocking=True)

            optimiser.zero_grad()
            pred = model.forward_traffic(x, adj_tensor)
            total_loss, _, _ = demand_space_loss(
                model, pred, y, t_target, gamma_table, lam)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimiser.step()
            ep_loss += total_loss.item() * x.size(0)
            ep_n    += x.size(0)
        ep_loss /= max(ep_n, 1)

        # Validation (un-regularised demand-space MAE for early stopping)
        model.eval()
        v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for x, y, t_target in val_loader:
                x        = x.to(device, non_blocking=True)
                y        = y.to(device, non_blocking=True)
                t_target = t_target.to(device, non_blocking=True)
                pred = model.forward_traffic(x, adj_tensor)
                _, fl, _ = demand_space_loss(model, pred, y, t_target, gamma_table, lam)
                v_loss += fl.item() * x.size(0)
                v_n    += x.size(0)
        v_loss /= max(v_n, 1)

        # Live theta diagnostics — confirms theta is actually moving
        theta_now = model.theta_clipped().detach().cpu()
        theta_history.append({
            'epoch': epoch,
            'mean':  float(theta_now.mean()),
            'std':   float(theta_now.std()),
            'min':   float(theta_now.min()),
            'max':   float(theta_now.max()),
        })

        elapsed = time.time() - t0
        print(f"  [seed={seed} lam={lam}] epoch {epoch:3d}  "
              f"train={ep_loss:.6f}  val={v_loss:.6f}  "
              f"theta=[{theta_now.min():.4f},{theta_now.max():.4f}] "
              f"mean={theta_now.mean():.4f} std={theta_now.std():.4f}  "
              f"time={elapsed:.1f}s", flush=True)

        if v_loss < best_val - 1e-7:
            best_val   = v_loss
            patience_c = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
            if patience_c >= PATIENCE:
                print(f"  [seed={seed} lam={lam}] early stop at epoch {epoch}", flush=True)
                break

    # --- Reload best weights and save checkpoint ----------------------------
    assert best_state is not None, "No improvement seen; check loss is finite."
    model.load_state_dict(best_state)
    torch.save({
        'state_dict': best_state,
        'config': {
            'n_nodes': N, 'hidden_dim': HIDDEN_DIM, 'gcn_layers': GCN_LAYERS,
            'gru_layers': GRU_LAYERS, 'dropout': DROPOUT, 'theta_init': THETA_0,
            'lookback': LOOKBACK, 'lam': lam, 'seed': seed,
        },
    }, ckpt_path)

    # --- Test evaluation in DEMAND SPACE, ORIGINAL UNITS --------------------
    model.eval()
    preds_scaled, trues_scaled, t_targets = [], [], []
    with torch.no_grad():
        for x, y, t_target in test_loader:
            x = x.to(device, non_blocking=True)
            preds_scaled.append(model.forward_traffic(x, adj_tensor).cpu().numpy())
            trues_scaled.append(y.numpy())
            t_targets.append(t_target.numpy())
    preds_scaled = np.concatenate(preds_scaled)
    trues_scaled = np.concatenate(trues_scaled)
    t_targets    = np.concatenate(t_targets)

    # Inverse-transform back to original traffic units
    preds_traffic = scaler.inverse_transform(preds_scaled)
    trues_traffic = scaler.inverse_transform(trues_scaled)

    # Per-sample gamma at the absolute target hour
    gamma_test = gamma_vector_for_indices(t_targets)

    # Demand conversion: predicted uses LEARNED theta, ground truth uses theta_0
    theta_np    = model.theta_clipped().detach().cpu().numpy()
    pred_demand = preds_traffic * theta_np[None, :] * gamma_test[:, None]
    true_demand = trues_traffic * THETA_0           * gamma_test[:, None]

    metrics = compute_metrics(true_demand, pred_demand)
    metrics['theta_mean']          = float(theta_np.mean())
    metrics['theta_std']           = float(theta_np.std())
    metrics['theta_min']           = float(theta_np.min())
    metrics['theta_max']           = float(theta_np.max())
    metrics['epoch_stop']          = int(epoch)
    metrics['best_val_demand_mae'] = float(best_val)
    metrics['theta_vec']           = theta_np.tolist()
    metrics['theta_history']       = theta_history
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lam',    type=float, required=True,
                        help='regulariser strength on ||theta - theta_0||^2')
    parser.add_argument('--seeds',  type=int,   nargs='+', default=[42, 123, 456])
    parser.add_argument('--data',   type=str,   default='chengdu_didi.npz')
    parser.add_argument('--graph',  type=str,   default='adjacency_180d.npy')
    parser.add_argument('--outdir', type=str,   default='runs')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.outdir)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────
    print(f"[load] device={device}  data={args.data}")
    raw_hourly = load_hourly_data(args.data)             # (4320, 524)
    T, N = raw_hourly.shape
    train_end, val_end, test_end = chronological_split_indices(T, 0.8, 0.1)
    print(f"[split] train=[0:{train_end}]  val=[{train_end}:{val_end}]  "
          f"test=[{val_end}:{test_end}]   T={T} N={N}")

    # ── Graph ─────────────────────────────────────────────────────────────
    if os.path.exists(args.graph):
        adj = np.load(args.graph).astype(np.float32)
        print(f"[graph] loaded cached graph: {args.graph}  density="
              f"{(adj > 0).sum() / (N * N) * 100:.2f}%")
    else:
        print(f"[graph] building Top-{TOP_K} correlation graph from train window …")
        adj_raw = build_topk_correlation_graph(raw_hourly[:train_end], top_k=TOP_K)
        adj     = normalise_adj(adj_raw).astype(np.float32)
        np.save(args.graph, adj)
        print(f"[graph] saved -> {args.graph}  edges={(adj_raw > 0).sum()}  "
              f"density={(adj_raw > 0).sum() / (N * N) * 100:.2f}%")
    adj_tensor = torch.from_numpy(adj).to(device)

    # ── Scaler (fit on TRAIN ONLY, raw traffic) ──────────────────────────
    scaler     = MinMaxScaler().fit(raw_hourly[:train_end])
    raw_scaled = scaler.transform(raw_hourly).astype(np.float32)

    # ── Gamma lookup on device ───────────────────────────────────────────
    gamma_table = build_gamma_table(device)

    # ── Run all seeds ─────────────────────────────────────────────────────
    all_results = []
    for seed in args.seeds:
        print(f"\n[run]  seed={seed}  lam={args.lam}")
        ckpt_path = out / 'checkpoints' / f'seed{seed}_lam{args.lam}.pt'
        metrics   = train_one_seed(
            seed=seed,
            data_scaled_full=raw_scaled,
            adj_tensor=adj_tensor, scaler=scaler,
            train_end=train_end, val_end=val_end, test_end=test_end,
            N=N, lam=args.lam, device=device,
            gamma_table=gamma_table, ckpt_path=ckpt_path,
        )

        # Compact per-seed JSON (drop large arrays)
        per_seed = out / f'results_seed{seed}_lam{args.lam}.json'
        with open(per_seed, 'w') as f:
            json.dump({k: v for k, v in metrics.items()
                       if k not in ('theta_vec', 'theta_history')}, f, indent=2)
        # Full JSON including theta vector and per-epoch history
        with open(out / f'full_seed{seed}_lam{args.lam}.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        printable = {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in metrics.items()
                     if k not in ('theta_vec', 'theta_history')}
        print(f"[seed={seed} lam={args.lam}] done -> {printable}")
        all_results.append(metrics)

    # ── Summary across seeds ─────────────────────────────────────────────
    keys = ['MAE', 'RMSE', 'R2', 'MAPE', 'theta_mean', 'theta_std', 'theta_min', 'theta_max']
    summary = {'lam': args.lam, 'seeds': args.seeds}
    for k in keys:
        vals = [r[k] for r in all_results]
        summary[f'{k}_mean'] = float(np.mean(vals))
        summary[f'{k}_std']  = float(np.std(vals))
    with open(out / f'summary_lam{args.lam}.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"SUMMARY  lam={args.lam}   seeds={args.seeds}")
    print("=" * 70)
    for k in ['MAE', 'RMSE', 'R2', 'MAPE']:
        print(f"  {k:>5s}: {summary[f'{k}_mean']:.4f} ± {summary[f'{k}_std']:.4f}")
    print(f"  theta : mean={summary['theta_mean_mean']:.3f}  "
          f"std={summary['theta_std_mean']:.3f}  "
          f"range=[{summary['theta_min_mean']:.3f}, {summary['theta_max_mean']:.3f}]")


if __name__ == '__main__':
    main()
