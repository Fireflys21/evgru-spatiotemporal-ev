"""
train_init_robustness.py — initialisation-robustness experiment for EVGRU.
                          *** FIXED v2: uses demand_space_loss, not v1 build_loss ***

Question: Does theta_n converge to the same attractor regardless of where it
is initialised? Tested at lam=0 (pure data-driven regime) with five different
initialisation values for theta.

CRITICAL FIX vs the previous version of this script:
  The earlier version imported build_loss from evgru_learnable.py. That function
  computes MSE on scaled traffic; theta_n never enters the computational graph,
  receives zero gradient, and stays pinned at the initialisation value. This is
  the v1 failure mode that motivates the demand-space loss in the first place.

  This version imports demand_space_loss from train_main.py (defined there
  because train_main.py overrides the broken build_loss with the correct v2
  formulation). The loss flows through the demand-conversion layer, putting
  theta_n in the gradient path.

Sweep:
    --theta_inits 0.10 0.20 0.30 0.40 0.50
    --seeds 42 123 456
    --lam 0.0    (fixed; pure data-driven)

Output:
    runs_init_robust_v2/results_init{INIT}_seed{S}.json
    runs_init_robust_v2/summary_init{INIT}.json
    runs_init_robust_v2/summary_all.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler

from utils_evgru import (
    THETA_0,
    load_hourly_data, chronological_split_indices,
    build_topk_correlation_graph, normalise_adj,
    compute_metrics, gamma_vector_for_indices, set_all_seeds,
)
from evgru_learnable import EVGRULearnable

# Reuse the verified v2 training machinery directly from train_main.py
from train_main import (
    build_gamma_table,
    TrafficDatasetWithTime,
    demand_space_loss,
    LOOKBACK, HIDDEN_DIM, GCN_LAYERS, GRU_LAYERS, DROPOUT,
    BATCH_SIZE, EPOCHS, LR, PATIENCE, TOP_K, GRAD_CLIP,
)


def train_one_init_seed(seed, theta_init,
                        data_scaled_full, adj_tensor, scaler,
                        train_end, val_end, test_end,
                        N, lam, device, gamma_table, ckpt_path):
    """
    Identical to train_main.train_one_seed but exposes theta_init.
    Uses demand_space_loss (not the broken build_loss).
    """
    set_all_seeds(seed)

    train_ds = TrafficDatasetWithTime(data_scaled_full[:train_end],
                                       LOOKBACK, offset=0)
    val_ds   = TrafficDatasetWithTime(data_scaled_full[train_end - LOOKBACK : val_end],
                                       LOOKBACK, offset=train_end - LOOKBACK)
    test_ds  = TrafficDatasetWithTime(data_scaled_full[val_end - LOOKBACK : test_end],
                                       LOOKBACK, offset=val_end - LOOKBACK)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # CRITICAL: theta_init is the variable under study; everything else identical.
    model = EVGRULearnable(
        n_nodes=N, hidden_dim=HIDDEN_DIM, gcn_layers=GCN_LAYERS,
        gru_layers=GRU_LAYERS, dropout=DROPOUT, theta_init=theta_init,
    ).to(device)
    optimiser = optim.Adam(model.parameters(), lr=LR)

    best_val, patience_c, best_state = float('inf'), 0, None
    theta_history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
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

        theta_now = model.theta_clipped().detach().cpu()
        theta_history.append({
            'epoch': epoch,
            'mean':  float(theta_now.mean()),
            'std':   float(theta_now.std()),
            'min':   float(theta_now.min()),
            'max':   float(theta_now.max()),
        })

        elapsed = time.time() - t0
        print(f"  [seed={seed} init={theta_init:.2f}] epoch {epoch:3d}  "
              f"val={v_loss:.6f}  "
              f"theta=[{theta_now.min():.4f},{theta_now.max():.4f}] "
              f"mean={theta_now.mean():.4f}  "
              f"time={elapsed:.1f}s", flush=True)

        if v_loss < best_val - 1e-7:
            best_val   = v_loss
            patience_c = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
            if patience_c >= PATIENCE:
                print(f"  [seed={seed} init={theta_init:.2f}] early stop at epoch {epoch}", flush=True)
                break

    assert best_state is not None, "No improvement seen; check loss is finite."
    model.load_state_dict(best_state)
    torch.save({
        'state_dict': best_state,
        'config': {'n_nodes': N, 'theta_init': theta_init, 'seed': seed, 'lam': lam},
    }, ckpt_path)

    # Test evaluation in demand space, original units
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

    preds_traffic = scaler.inverse_transform(preds_scaled)
    trues_traffic = scaler.inverse_transform(trues_scaled)

    theta_np    = model.theta_clipped().detach().cpu().numpy()
    gamma_test  = gamma_vector_for_indices(t_targets)
    pred_demand = preds_traffic * theta_np[None, :] * gamma_test[:, None]
    true_demand = trues_traffic * THETA_0           * gamma_test[:, None]

    metrics = compute_metrics(true_demand, pred_demand)
    metrics['theta_init']  = float(theta_init)
    metrics['theta_mean']  = float(theta_np.mean())
    metrics['theta_std']   = float(theta_np.std())
    metrics['theta_min']   = float(theta_np.min())
    metrics['theta_max']   = float(theta_np.max())
    metrics['theta_drift'] = float(theta_np.mean() - theta_init)
    metrics['epoch_stop']  = int(epoch)
    metrics['theta_vec']   = theta_np.tolist()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--theta_inits', type=float, nargs='+',
                        default=[0.10, 0.20, 0.30, 0.40, 0.50])
    parser.add_argument('--seeds',  type=int,   nargs='+', default=[42, 123, 456])
    parser.add_argument('--lam',    type=float, default=0.0)
    parser.add_argument('--data',   type=str,   default='chengdu_didi.npz')
    parser.add_argument('--graph',  type=str,   default='adjacency_180d.npy')
    parser.add_argument('--outdir', type=str,   default='runs_init_robust_v2')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.outdir)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)

    print(f"[init-robust-v2] device={device}  data={args.data}")
    print(f"[init-robust-v2] theta_inits={args.theta_inits}")
    print(f"[init-robust-v2] seeds={args.seeds}  lam={args.lam}")
    print(f"[init-robust-v2] total runs = {len(args.theta_inits) * len(args.seeds)}")

    raw_hourly = load_hourly_data(args.data)
    T, N = raw_hourly.shape
    train_end, val_end, test_end = chronological_split_indices(T, 0.8, 0.1)
    print(f"[split] train=[0:{train_end}]  val=[{train_end}:{val_end}]  "
          f"test=[{val_end}:{test_end}]   T={T} N={N}")

    if os.path.exists(args.graph):
        adj = np.load(args.graph).astype(np.float32)
        print(f"[graph] loaded cached graph: {args.graph}")
    else:
        adj_raw = build_topk_correlation_graph(raw_hourly[:train_end], top_k=TOP_K)
        adj     = normalise_adj(adj_raw).astype(np.float32)
        np.save(args.graph, adj)
        print(f"[graph] built and cached: {args.graph}")
    adj_tensor = torch.from_numpy(adj).to(device)

    scaler     = MinMaxScaler().fit(raw_hourly[:train_end])
    raw_scaled = scaler.transform(raw_hourly).astype(np.float32)
    gamma_table = build_gamma_table(device)

    all_results = {}
    t_overall = time.time()
    for theta_init in args.theta_inits:
        all_results[theta_init] = []
        for seed in args.seeds:
            tag = f"init{theta_init:.2f}_seed{seed}"
            print(f"\n[run] {tag}")
            ckpt_path = out / 'checkpoints' / f'{tag}.pt'
            metrics = train_one_init_seed(
                seed=seed, theta_init=theta_init,
                data_scaled_full=raw_scaled,
                adj_tensor=adj_tensor, scaler=scaler,
                train_end=train_end, val_end=val_end, test_end=test_end,
                N=N, lam=args.lam, device=device,
                gamma_table=gamma_table, ckpt_path=ckpt_path,
            )
            with open(out / f'results_{tag}.json', 'w') as f:
                json.dump({k: v for k, v in metrics.items() if k != 'theta_vec'}, f, indent=2)
            with open(out / f'full_{tag}.json', 'w') as f:
                json.dump(metrics, f, indent=2)
            printable = {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in metrics.items() if k != 'theta_vec'}
            print(f"[done] {tag} -> {printable}")
            all_results[theta_init].append(metrics)

        summary = {'theta_init': float(theta_init), 'seeds': args.seeds, 'lam': args.lam}
        for k in ['MAE', 'RMSE', 'R2', 'MAPE',
                  'theta_mean', 'theta_std', 'theta_drift']:
            vals = [r[k] for r in all_results[theta_init]]
            summary[f'{k}_mean'] = float(np.mean(vals))
            summary[f'{k}_std']  = float(np.std(vals))
        with open(out / f'summary_init{theta_init:.2f}.json', 'w') as f:
            json.dump(summary, f, indent=2)

    cross_init = {'theta_inits': args.theta_inits, 'seeds': args.seeds, 'lam': args.lam}
    for theta_init in args.theta_inits:
        results = all_results[theta_init]
        cross_init[f'init{theta_init:.2f}_theta_mean']   = float(np.mean([r['theta_mean']  for r in results]))
        cross_init[f'init{theta_init:.2f}_theta_std']    = float(np.std ([r['theta_mean']  for r in results]))
        cross_init[f'init{theta_init:.2f}_theta_drift']  = float(np.mean([r['theta_drift'] for r in results]))
        cross_init[f'init{theta_init:.2f}_MAE']          = float(np.mean([r['MAE']         for r in results]))
        cross_init[f'init{theta_init:.2f}_R2']           = float(np.mean([r['R2']          for r in results]))

    pearson_matrix = {}
    inits = list(args.theta_inits)
    for i, init_a in enumerate(inits):
        for init_b in inits[i+1:]:
            corrs_same_seed = []
            for s_idx, seed in enumerate(args.seeds):
                vec_a = np.array(all_results[init_a][s_idx]['theta_vec'])
                vec_b = np.array(all_results[init_b][s_idx]['theta_vec'])
                if vec_a.std() > 1e-9 and vec_b.std() > 1e-9:
                    corrs_same_seed.append(float(np.corrcoef(vec_a, vec_b)[0, 1]))
            if corrs_same_seed:
                pearson_matrix[f'{init_a:.2f}_vs_{init_b:.2f}'] = {
                    'mean': float(np.mean(corrs_same_seed)),
                    'std':  float(np.std(corrs_same_seed)),
                    'per_seed': corrs_same_seed,
                }
            else:
                pearson_matrix[f'{init_a:.2f}_vs_{init_b:.2f}'] = {
                    'mean': None, 'std': None,
                    'per_seed': [], 'note': 'theta constant in at least one run',
                }
    cross_init['pearson_init_vs_init'] = pearson_matrix
    cross_init['total_wall_clock_seconds'] = float(time.time() - t_overall)

    with open(out / 'summary_all.json', 'w') as f:
        json.dump(cross_init, f, indent=2)

    print("\n" + "=" * 70)
    print(f"INIT-ROBUSTNESS SUMMARY (FIXED v2)  (lam={args.lam}, seeds={args.seeds})")
    print("=" * 70)
    print(f"{'init':>6s} {'theta_mean':>12s} {'theta_std':>10s} {'drift':>8s} {'MAE':>8s}")
    for theta_init in args.theta_inits:
        tm = cross_init[f'init{theta_init:.2f}_theta_mean']
        ts = cross_init[f'init{theta_init:.2f}_theta_std']
        td = cross_init[f'init{theta_init:.2f}_theta_drift']
        mae = cross_init[f'init{theta_init:.2f}_MAE']
        print(f"{theta_init:>6.2f} {tm:>12.4f} {ts:>10.4f} {td:>+8.4f} {mae:>8.4f}")
    print("\nPearson correlations of theta vectors between init pairs (same seed):")
    for pair, stats in pearson_matrix.items():
        if stats.get('mean') is not None:
            print(f"  {pair}: {stats['mean']:.3f} ± {stats['std']:.3f}")
        else:
            print(f"  {pair}: {stats.get('note', 'n/a')}")
    print(f"\nTotal wall-clock: {cross_init['total_wall_clock_seconds']:.1f} s")
    print(f"Saved: {out / 'summary_all.json'}\n")


if __name__ == '__main__':
    main()
