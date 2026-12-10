"""Fast CPU verification for manuscript tables:
  1) NMF K=2 stability across 10 random initializations vs nndsvd (occ & kWh)
  2) Exact R^2 decomposition (global vs per-zone centered vs hourly variance) for K=1..5
  3) Learned kappa_n summary from Checkpoint 1 adaptive runs."""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import glob
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.model_selection import KFold

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))
import urbanev_evgru_adapter as adapter

DATA = _os.path.join(_REPO_ROOT, "data")
OUT = _os.path.join(_REPO_ROOT, "results") + "/stage3/math_verification"
os.makedirs(OUT, exist_ok=True)


def load_fold6_train(target_var):
    fname = "occupancy.csv" if target_var == "occupancy" else "volume.csv"
    df = pd.read_csv(f"{DATA}/{fname}", header=0, index_col=0)
    time = pd.to_datetime(df.index)
    zones = list(df.columns)
    tr, _, _ = adapter.split_cv_boundaries(time, 6)
    raw = df.to_numpy(dtype=np.float64)
    if target_var == "occupancy":
        cc = adapter._load_zone_charge_counts(zones).to_numpy(dtype=np.float64)
        X = raw[:tr] / cc
    else:
        X = raw[:tr] / np.maximum(raw[:tr].max(axis=0), 1e-8)
    hrs = time.hour.to_numpy()[:tr]
    G = np.maximum(np.stack([X[hrs == h].mean(axis=0) for h in range(24)], axis=1), 0.0)
    return X, hrs, G


def align_k2(W, H):
    s = np.maximum(H.sum(axis=1, keepdims=True), 1e-12)
    Hn, Wn = H / s, W * s.T
    res = int(np.argmax(Hn[:, 0:7].mean(axis=1) / (Hn[:, 10:19].mean(axis=1) + 1e-12)))
    o = [res, 1 - res]
    Hn, Wn = Hn[o], Wn[:, o]
    W_norm = Wn / np.maximum(Wn.sum(axis=1, keepdims=True), 1e-12)
    return W_norm, Hn


def r_corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


for target in ("occupancy", "volume"):
    X, hrs, G = load_fold6_train(target)

    # 1) NMF random-init stability (10 random seeds vs nndsvd)
    m_ref = NMF(n_components=2, init="nndsvd", random_state=42, max_iter=5000)
    W_ref, H_ref = align_k2(m_ref.fit_transform(G), m_ref.components_)
    dom_ref = W_ref.argmax(axis=1)
    stab_rows = []
    for seed in range(10):
        m = NMF(n_components=2, init="random", random_state=seed, max_iter=5000)
        W_s, H_s = align_k2(m.fit_transform(G), m.components_)
        stab_rows.append({
            "seed": seed,
            "r_H0": r_corr(H_s[0], H_ref[0]),
            "r_H1": r_corr(H_s[1], H_ref[1]),
            "r_W0": r_corr(W_s[:, 0], W_ref[:, 0]),
            "max_W_diff": float(np.abs(W_s - W_ref).max()),
            "dom_agree": float((W_s.argmax(axis=1) == dom_ref).mean()),
        })
    sdf = pd.DataFrame(stab_rows)
    sdf.to_csv(f"{OUT}/nmf_random_init_{target}.csv", index=False)
    print(f"\n=== NMF K=2 RANDOM-INIT STABILITY ({target.upper()}, 10 random seeds vs nndsvd) ===")
    print(f"  r(H_res):  min={sdf.r_H0.min():.6f}, mean={sdf.r_H0.mean():.6f}")
    print(f"  r(H_work): min={sdf.r_H1.min():.6f}, mean={sdf.r_H1.mean():.6f}")
    print(f"  r(W_norm): min={sdf.r_W0.min():.6f}, mean={sdf.r_W0.mean():.6f}")
    print(f"  dom agree: min={sdf.dom_agree.min()*100:.2f}%, mean={sdf.dom_agree.mean()*100:.2f}%")

    # 2) Exact R^2 decomposition for K=1..5 + unrestricted G
    tot_var = ((X - X.mean(axis=0, keepdims=True)) ** 2).mean()
    # Unrestricted per-zone diurnal hourly variance share (within-zone)
    X_hat_G = G[:, hrs].T
    diur_var_share = 1.0 - ((X - X_hat_G) ** 2).mean() / tot_var
    # Also pooled total variance (matching Eq. 2 law of total variance)
    tot_var_pooled = ((X - X.mean()) ** 2).mean()
    diur_var_pooled = 1.0 - ((X - X_hat_G) ** 2).mean() / tot_var_pooled

    r2_rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for K in range(1, 6):
        m = NMF(n_components=K, init="nndsvd", random_state=42, max_iter=5000)
        G_hat = m.fit_transform(G) @ m.components_
        r2_global = 1.0 - ((G - G_hat) ** 2).sum() / ((G - G.mean()) ** 2).sum()
        # Per-zone centered R^2 (within-zone diurnal shape only)
        num_z = ((G - G_hat) ** 2).sum(axis=1)
        den_z = ((G - G.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        r2_z = 1.0 - num_z / np.maximum(den_z, 1e-12)
        # 5-fold held-out zone CV global R^2
        cv_err, cv_tot = 0.0, 0.0
        for tr_z, te_z in kf.split(G):
            mc = NMF(n_components=K, init="nndsvd", random_state=42, max_iter=5000).fit(G[tr_z])
            Gh_te = mc.transform(G[te_z]) @ mc.components_
            cv_err += ((G[te_z] - Gh_te) ** 2).sum()
            cv_tot += ((G[te_z] - G[te_z].mean()) ** 2).sum()
        r2_cv = 1.0 - cv_err / cv_tot
        # Hourly within-zone variance explained
        X_hat_K = G_hat[:, hrs].T
        hr_within_r2 = 1.0 - ((X - X_hat_K) ** 2).mean() / tot_var
        r2_rows.append({
            "K": K,
            "global_R2": r2_global,
            "heldout_zone_CV_R2": r2_cv,
            "per_zone_centered_R2_mean": float(r2_z.mean()),
            "per_zone_centered_R2_median": float(np.median(r2_z)),
            "n_zones_R2_lt0": int((r2_z < 0).sum()),
            "within_zone_hourly_R2": hr_within_r2,
            "pct_of_diurnal_ceiling": hr_within_r2 / diur_var_share * 100.0,
        })
    rdf = pd.DataFrame(r2_rows)
    rdf.to_csv(f"{OUT}/r2_decomposition_{target}.csv", index=False)
    print(f"\n=== EXACT R^2 DECOMPOSITION ({target.upper()}, fold-6 train; within-zone diurnal ceiling={diur_var_share:.4f}, pooled={diur_var_pooled:.4f}) ===")
    print(rdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# 3) Learned kappa_n summary from Stage 3 Checkpoint 1
print("\n=== LEARNED KAPPA SUMMARY (Checkpoint 1) ===")
for target in ("occupancy", "volume"):
    p = f_os.path.join(_REPO_ROOT, "results") + "/stage3/{target}/sweep_log.csv"
    if os.path.exists(p):
        df = pd.read_csv(p)
        if "kappa_median" in df.columns:
            sub = df.dropna(subset=["kappa_median"])
            g = sub.groupby(["pred_len", "arm"])[["kappa_median", "kappa_mean"]].mean()
            print(f"--- {target.upper()} ---")
            print(g.to_string(float_format=lambda x: f"{x:.4f}"))

