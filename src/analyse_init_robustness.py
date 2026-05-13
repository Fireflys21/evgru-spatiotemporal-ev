"""
analyse_init_robust.py — post-hoc analysis of init-robustness results.

Reads the per-run JSON files produced by train_init_robustness_v2.py and
extracts additional findings useful for the paper:

  1. Spearman rank correlation across init pairs (in addition to Pearson)
  2. Per-node std across initialisations (does each node's theta converge?)
  3. Drift-vs-init linear regression (is the downward drift consistent?)
  4. Per-init paired t-test on MAE (is MAE statistically different across inits?)

No new training. Just analysis of the existing JSON files.

Usage:
    python analyse_init_robust.py --indir runs_init_robust_v2
"""

import argparse
import json
import numpy as np
from pathlib import Path
from itertools import combinations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--indir', type=str, default='runs_init_robust_v2')
    parser.add_argument('--theta_inits', type=float, nargs='+',
                        default=[0.10, 0.20, 0.30, 0.40, 0.50])
    parser.add_argument('--seeds', type=int, nargs='+',
                        default=[42, 123, 456])
    args = parser.parse_args()

    indir = Path(args.indir)
    if not indir.exists():
        print(f"ERROR: directory not found: {indir}")
        return

    # Load all full_*.json files (these contain theta_vec)
    runs = {}  # (init, seed) -> dict with theta_vec, MAE, theta_mean, etc.
    for ti in args.theta_inits:
        for s in args.seeds:
            fp = indir / f'full_init{ti:.2f}_seed{s}.json'
            if not fp.exists():
                print(f"WARN: missing {fp}")
                continue
            with open(fp) as f:
                runs[(ti, s)] = json.load(f)
    print(f"Loaded {len(runs)} per-run records.")
    if not runs:
        return

    inits = list(args.theta_inits)
    seeds = list(args.seeds)
    N = len(runs[(inits[0], seeds[0])]['theta_vec'])
    print(f"N = {N} nodes per theta vector.\n")

    # ── 1. Pearson and Spearman correlations across init pairs ────────────
    from scipy.stats import spearmanr
    pearson_pairs = {}
    spearman_pairs = {}
    for init_a, init_b in combinations(inits, 2):
        p_list, s_list = [], []
        for s in seeds:
            va = np.array(runs[(init_a, s)]['theta_vec'])
            vb = np.array(runs[(init_b, s)]['theta_vec'])
            if va.std() > 1e-9 and vb.std() > 1e-9:
                p_list.append(float(np.corrcoef(va, vb)[0, 1]))
                s_list.append(float(spearmanr(va, vb).correlation))
        pearson_pairs[f'{init_a:.2f}_vs_{init_b:.2f}']  = (np.mean(p_list), np.std(p_list))
        spearman_pairs[f'{init_a:.2f}_vs_{init_b:.2f}'] = (np.mean(s_list), np.std(s_list))

    print("=" * 70)
    print("Pearson and Spearman across init pairs (mean ± std across 3 seeds)")
    print("=" * 70)
    print(f"{'pair':>14s} {'Pearson':>16s} {'Spearman':>16s}")
    for pair in pearson_pairs:
        pm, ps = pearson_pairs[pair]
        sm, ss = spearman_pairs[pair]
        print(f"{pair:>14s} {pm:>10.4f}±{ps:.4f} {sm:>10.4f}±{ss:.4f}")

    # ── 2. Per-node std across initialisations ────────────────────────────
    # For each node n: theta_n[init, seed] is a 5x3 matrix.
    # We average across seeds first, then compute std across inits.
    theta_array = np.zeros((len(inits), len(seeds), N), dtype=np.float64)
    for i, ti in enumerate(inits):
        for j, s in enumerate(seeds):
            theta_array[i, j, :] = np.array(runs[(ti, s)]['theta_vec'])
    theta_seed_mean = theta_array.mean(axis=1)              # (n_inits, N)
    per_node_std_across_inits = theta_seed_mean.std(axis=0)  # (N,)

    print()
    print("=" * 70)
    print("Per-node std of theta_n ACROSS initialisations (after seed averaging)")
    print("=" * 70)
    print(f"  median           : {np.median(per_node_std_across_inits):.4f}")
    print(f"  mean             : {per_node_std_across_inits.mean():.4f}")
    print(f"  90th percentile  : {np.percentile(per_node_std_across_inits, 90):.4f}")
    print(f"  max              : {per_node_std_across_inits.max():.4f}")
    print(f"  fraction < 0.10  : {(per_node_std_across_inits < 0.10).mean():.3f}")
    print(f"  fraction < 0.05  : {(per_node_std_across_inits < 0.05).mean():.3f}")

    # ── 3. Drift consistency: theta_mean = a + b * init? ──────────────────
    # If b ≈ 1 and a = -0.08, drift is a constant downward shift.
    # If b < 1, model is dragging higher inits toward a lower equilibrium.
    init_vec = []
    mean_vec = []
    drift_vec = []
    for ti in inits:
        for s in seeds:
            init_vec.append(ti)
            mean_vec.append(runs[(ti, s)]['theta_mean'])
            drift_vec.append(runs[(ti, s)]['theta_drift'])
    init_vec  = np.array(init_vec)
    mean_vec  = np.array(mean_vec)
    drift_vec = np.array(drift_vec)

    # Linear regression: mean = a + b * init
    b_slope, a_intercept = np.polyfit(init_vec, mean_vec, 1)
    # Correlation of (init, mean)
    r_init_mean = float(np.corrcoef(init_vec, mean_vec)[0, 1])

    print()
    print("=" * 70)
    print("Drift consistency:  theta_mean = a + b * theta_init")
    print("=" * 70)
    print(f"  slope b      : {b_slope:.4f}        (1.00 = pure shift; <1 = partial pull)")
    print(f"  intercept a  : {a_intercept:.4f}")
    print(f"  r(init,mean) : {r_init_mean:.4f}")
    print(f"  mean drift   : {drift_vec.mean():.4f} ± {drift_vec.std():.4f}")

    # ── 4. Paired t-test on MAE (per seed): is each init MAE different? ───
    from scipy.stats import ttest_rel
    print()
    print("=" * 70)
    print("Paired t-test on MAE across initialisations (3-seed paired samples)")
    print("=" * 70)
    print(f"{'pair':>14s} {'init_a MAE':>11s} {'init_b MAE':>11s} {'p-value':>12s}")
    mae_by_init = {ti: [runs[(ti, s)]['MAE'] for s in seeds] for ti in inits}
    pvalues = {}
    for init_a, init_b in combinations(inits, 2):
        t_stat, p_val = ttest_rel(mae_by_init[init_a], mae_by_init[init_b])
        pvalues[f'{init_a:.2f}_vs_{init_b:.2f}'] = float(p_val)
        ma = np.mean(mae_by_init[init_a])
        mb = np.mean(mae_by_init[init_b])
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        print(f"{init_a:.2f} vs {init_b:.2f}  {ma:>11.4f} {mb:>11.4f} {p_val:>10.4f} {sig}")

    # ── Save analysis JSON ────────────────────────────────────────────────
    out = {
        'pearson_across_inits':  {k: {'mean': float(v[0]), 'std': float(v[1])}
                                   for k, v in pearson_pairs.items()},
        'spearman_across_inits': {k: {'mean': float(v[0]), 'std': float(v[1])}
                                   for k, v in spearman_pairs.items()},
        'per_node_std_across_inits': {
            'median': float(np.median(per_node_std_across_inits)),
            'mean':   float(per_node_std_across_inits.mean()),
            'p90':    float(np.percentile(per_node_std_across_inits, 90)),
            'max':    float(per_node_std_across_inits.max()),
            'fraction_below_0.10': float((per_node_std_across_inits < 0.10).mean()),
            'fraction_below_0.05': float((per_node_std_across_inits < 0.05).mean()),
        },
        'drift_regression': {
            'slope':     float(b_slope),
            'intercept': float(a_intercept),
            'r_init_mean': r_init_mean,
            'mean_drift_overall': float(drift_vec.mean()),
            'std_drift_overall':  float(drift_vec.std()),
        },
        'paired_ttest_mae': pvalues,
    }
    out_path = indir / 'analysis_init_robust.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
