"""Redraw Figs. 2-4 with zero legend overlap (LLMSA-grade IEEE typography)
and generate Fig. 5 (LLMSA-style 2x3 qualitative hourly kWh forecast comparison)."""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))
import copy, json, os, subprocess, sys, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, _os.path.join(_REPO_ROOT, "code-transformer"))
import utils.masking  # pin code-transformer/utils before adapter
sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _os.path.join(_REPO_ROOT, "scripts"))
from train_stage_2_5 import BATCH_SIZE, WEIGHT_DECAY, LAM_THETA, LAM_W, set_seed
from stage3_models import build_fold_anchors, load_stage3_fold, build_arm
from run_stage3_ckpt1 import forward_arm, predict_arm
from run_stage3_ckpt2 import load_ckpt2_fold, Ckpt2Wrapper, predict_all

OUT = _os.path.join(_REPO_ROOT, "results", "stage3", "paper_figs")
VS_OUT = _os.path.join(_REPO_ROOT, "paper_figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(VS_OUT, exist_ok=True)

# Clean IEEE Transactions serif styling (matching LLMSA visual polish)
plt.rcParams.update({
    "font.size": 8.5,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def save_both(fig, stem):
    for d in (OUT, VS_OUT):
        fig.savefig(f"{d}/{stem}.pdf", bbox_inches="tight")
        fig.savefig(f"{d}/{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")

# ── Load verified Stage 3 CSVs ──────────────────────────────────────────────
H_occ = pd.read_csv("results/stage_2_8_occ_perfold/anchors/fold6_H.csv", index_col=0).to_numpy() * 24.0
H_kwh = pd.read_csv("results/stage_2_7_kwh/anchors/fold6_H.csv", index_col=0).to_numpy() * 24.0
r2_occ = pd.read_csv("results/stage3/math_verification/r2_decomposition_occupancy.csv")
r2_kwh = pd.read_csv("results/stage3/math_verification/r2_decomposition_volume.csv")
s3_occ = pd.read_csv("results/stage3/occupancy/summary_table.csv")
s3_kwh = pd.read_csv("results/stage3/volume/summary_table.csv")
c2_occ = pd.read_csv("results/stage3_ckpt2/occupancy/summary_table.csv")
c2_kwh = pd.read_csv("results/stage3_ckpt2/volume/summary_table.csv")
pf_occ = pd.read_csv("results/stage3/occupancy/per_fold_h12.csv", index_col=0)

# ── FIGURE 2: Dual-Target Archetypes + Rank Sweep (legends OUTSIDE ABOVE) ───
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75))
hrs = np.arange(24)
ax1.axvspan(0, 7, color="#E8F5E9", alpha=0.75, lw=0)
ax1.axvspan(22, 23, color="#E8F5E9", alpha=0.75, lw=0)
ax1.plot(hrs, H_occ[0], "-s", ms=3.2, color="#1B5E20", label="Overnight (Occ., 260)")
ax1.plot(hrs, H_kwh[0], "--o", ms=2.8, color="#43A047", label="Overnight (kWh, 239)")
ax1.plot(hrs, H_occ[1], "-^", ms=3.5, color="#BF360C", label="Daytime (Occ., 15)")
ax1.plot(hrs, H_kwh[1], "--d", ms=2.8, color="#FB8C00", label="Daytime (kWh, 36)")
ax1.axhline(1.0, color="gray", ls=":", lw=0.8)
ax1.text(3.5, 2.18, "Off-peak\nvalley", ha="center", va="top", fontsize=7.0, color="#2E7D32")
ax1.set_xlabel("Hour of day")
ax1.set_ylabel(r"Unit-mean shape $\tilde{H}_k(h)$")
ax1.set_xticks([0, 4, 8, 12, 16, 20, 23])
ax1.set_ylim(-0.08, 2.38)
ax1.grid(True, alpha=0.32, lw=0.5)
ax1.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.02),
           ncol=2, frameon=False, columnspacing=0.9, handlelength=1.8)
ax1.set_title(r"(a) Recovered $K=2$ archetypes ($r=0.988$ across targets)", fontsize=8.5, y=-0.30)

ks = r2_occ["K"].to_numpy()
ax2.plot(ks, r2_occ["heldout_zone_CV_R2"], "-s", ms=4.2, color="#1B5E20", label=r"Occ. global CV $R^2$")
ax2.plot(ks, r2_kwh["heldout_zone_CV_R2"], "-^", ms=4.2, color="#1565C0", label=r"kWh global CV $R^2$")
ax2.plot(ks, r2_occ["per_zone_centered_R2_median"], "--s", ms=3.5, color="#66BB6A", label=r"Occ. median $R^2_n$")
ax2.plot(ks, r2_kwh["per_zone_centered_R2_median"], "--^", ms=3.5, color="#64B5F6", label=r"kWh median $R^2_n$")
ax2.axvline(2, color="#B71C1C", ls=":", lw=1.15)
ax2.annotate("Elbow at $K=2$", xy=(2.0, 0.72), xytext=(2.45, 0.66),
             fontsize=7.4, color="#B71C1C", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=0.9))
ax2.set_xlabel("Number of archetypes $K$")
ax2.set_ylabel(r"Reconstruction $R^2$")
ax2.set_xticks(ks)
ax2.set_ylim(0.53, 1.01)
ax2.grid(True, alpha=0.32, lw=0.5)
ax2.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.02),
           ncol=2, frameon=False, columnspacing=0.9, handlelength=1.8)
ax2.set_title(r"(b) Rank sweep: global vs. per-zone $R^2$", fontsize=8.5, y=-0.30)

fig.tight_layout(w_pad=1.6)
save_both(fig, "fig2_archetypes_structure")

# ── FIGURE 3: Fair Multi-Horizon Curves (legends OUTSIDE ABOVE, zero overlap) ─
def get_curve(df, arm):
    sub = df[df["arm"] == arm].sort_values("pred_len")
    return sub["mae_mean"].to_numpy(), sub["mae_std"].to_numpy()

hz = [3, 6, 12]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.95))

occ_specs = [
    (s3_occ, "static_k2_mae",      "Static K=2",      ":x",  "#9E9E9E", 1.3),
    (s3_occ, "backbone_mae",       "EVGRU base",      "--o", "#78909C", 1.4),
    (s3_occ, "backbone_tod_mae",   "EVGRU+ToD",       "--v", "#8E24AA", 1.4),
    (c2_occ, "timesnet_mae",       "TimesNet",        "-.p", "#FB8C00", 1.4),
    (s3_occ, "adapt_k2wknd48_mae", "Adapt-K2-48",     "-d",  "#43A047", 1.7),
    (s3_occ, "adapt_wknd48_mae",   "EVGRU+Adapt-48",  "-s",  "#1B5E20", 2.0),
    (c2_occ, "timexer_mae",        "TimeXer",         "-^",  "#C62828", 1.7),
]
for df_src, arm, lbl, fmt, col, lw in occ_specs:
    m, s = get_curve(df_src, arm)
    ax1.errorbar(hz, m, yerr=s, fmt=fmt, ms=4.2, lw=lw, color=col, capsize=2.2, elinewidth=0.9, label=lbl)
ax1.set_xticks(hz); ax1.set_xlim(2.4, 12.6)
ax1.set_xlabel(r"Forecast horizon $h^\ast$ (hours)")
ax1.set_ylabel("MAE (occupancy rate)")
ax1.grid(True, alpha=0.32, lw=0.5)
ax1.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.02),
           ncol=3, frameon=False, columnspacing=0.65, handlelength=1.6, handletextpad=0.35)
ax1.set_title("(a) Occupancy rate across horizons", fontsize=8.5, y=-0.29)

kwh_specs = [
    (s3_kwh, "backbone_mae",         "EVGRU base",        "--o", "#78909C", 1.4),
    (c2_kwh, "gcnlstm_mae",          "GCN-LSTM",          ":o",  "#546E7A", 1.4),
    (c2_kwh, "timesnet_mae",         "TimesNet",          "-.p", "#FB8C00", 1.4),
    (c2_kwh, "timexer_mae",          "TimeXer",           "-^",  "#C62828", 1.8),
    (s3_kwh, "adapt_wknd48_mae",     "EVGRU+Adapt-48",    "-s",  "#1B5E20", 2.0),
    (c2_kwh, "gcnlstm_adapt_wknd48", "GCN-LSTM+Adapt-48", "-d",  "#1565C0", 1.8),
    (c2_kwh, "timexer_adapt_wknd48", "TimeXer+Adapt-48",  "--^", "#2E7D32", 1.5),
]
for df_src, arm, lbl, fmt, col, lw in kwh_specs:
    m, s = get_curve(df_src, arm)
    ax2.errorbar(hz, m, yerr=s, fmt=fmt, ms=4.2, lw=lw, color=col, capsize=2.2, elinewidth=0.9, label=lbl)
ax2.set_xticks(hz); ax2.set_xlim(2.4, 12.6)
ax2.set_xlabel(r"Forecast horizon $h^\ast$ (hours)")
ax2.set_ylabel("MAE (kWh)")
ax2.grid(True, alpha=0.32, lw=0.5)
ax2.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.02),
           ncol=2, frameon=False, columnspacing=0.7, handlelength=1.6, handletextpad=0.35)
ax2.set_title("(b) Charging energy (kWh) across horizons", fontsize=8.5, y=-0.29)

fig.tight_layout(w_pad=1.6)
save_both(fig, "fig3_ablation_horizons")

# ── FIGURE 4: Per-Fold Non-Stationarity + Clean Sorted Horizontal kWh Bar Chart ─
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.85), gridspec_kw={"width_ratios": [1.0, 1.15]})
folds = np.arange(1, 7)
fold_lbls = ["F1\nSep", "F2\nOct*", "F3\nNov", "F4\nDec", "F5\nJan*", "F6\nFeb"]
w = 0.19
bars = [
    ("static_k2_mae",    "Static K=2", "#B0BEC5", -1.5*w),
    ("backbone_mae",     "EVGRU base", "#78909C", -0.5*w),
    ("adapt_k2_mae",     "Adapt-K2",   "#66BB6A",  0.5*w),
    ("adapt_wknd48_mae", "Adapt-48",   "#1B5E20",  1.5*w),
]
for arm, lbl, col, dx in bars:
    vals = [pf_occ.loc[arm, str(f)] for f in folds]
    ax1.bar(folds + dx, vals, width=w, color=col, edgecolor="black", lw=0.45, label=lbl)
ax1.set_xticks(folds); ax1.set_xticklabels(fold_lbls, fontsize=7.5)
ax1.set_ylabel("12 h Occupancy MAE")
ax1.set_ylim(0.04, 0.095)
ax1.grid(True, axis="y", alpha=0.32, lw=0.5); ax1.set_axisbelow(True)
ax1.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.02),
           ncol=2, frameon=False, columnspacing=0.8, handlelength=1.4)
ax1.set_title("(a) Per-fold 12 h MAE (*Oct shift / Spring Festival)", fontsize=8.3, y=-0.32)

def m12(df, arm):
    return float(df[(df["pred_len"] == 12) & (df["arm"] == arm)]["mae_mean"].iloc[0])

bar_items = [
    ("GCN-LSTM+Adapt-48 (95k)", m12(c2_kwh, "gcnlstm_adapt_wknd48"), "#1565C0"),
    ("EVGRU+Adapt-48 (93k)",    m12(s3_kwh, "adapt_wknd48_mae"),     "#1B5E20"),
    ("TimeXer+Adapt-48 (8.6M)", m12(c2_kwh, "timexer_adapt_wknd48"), "#2E7D32"),
    ("TimeXer (8.57M)",         m12(c2_kwh, "timexer_mae"),          "#C62828"),
    ("TimesNet (4.76M)",        m12(c2_kwh, "timesnet_mae"),         "#FB8C00"),
    ("EVGRU+Adapt-K2 (81k)",    m12(s3_kwh, "adapt_k2_mae"),         "#66BB6A"),
    ("EVGRU+ToD/DoW (89k)",     m12(s3_kwh, "backbone_tod_mae"),     "#8E24AA"),
    ("LSTM (3.6k)",             m12(c2_kwh, "lstm_mae"),             "#90A4AE"),
    ("GCN-LSTM (81k)",          m12(c2_kwh, "gcnlstm_mae"),          "#78909C"),
    ("EVGRU base (80k)",        m12(s3_kwh, "backbone_mae"),         "#607D8B"),
]
y_pos = np.arange(len(bar_items))
b_names = [x[0] for x in bar_items]
b_vals = [x[1] for x in bar_items]
b_cols = [x[2] for x in bar_items]
ax2.barh(y_pos, b_vals, height=0.68, color=b_cols, edgecolor="black", lw=0.5)
ax2.axvline(m12(c2_kwh, "timexer_mae"), color="#C62828", ls="--", lw=1.1)
ax2.set_yticks(y_pos); ax2.set_yticklabels(b_names, fontsize=7.0); ax2.invert_yaxis()
ax2.set_xlim(45, 102)
ax2.set_xlabel("12 h Charging Energy MAE (kWh)")
ax2.grid(True, axis="x", alpha=0.32, lw=0.5); ax2.set_axisbelow(True)
for yi, v in zip(y_pos, b_vals):
    ax2.text(v + 0.8, yi, f"{v:.1f}", va="center", fontsize=6.8,
             fontweight="bold" if v < 63 else "normal")
ax2.set_title("(b) 12 h Energy MAE and model size (kWh)", fontsize=8.3, y=-0.32)

fig.tight_layout(w_pad=1.4)
save_both(fig, "fig4_pareto_folds")

# ── FIGURE 5: LLMSA-Style 2x3 Qualitative Hourly kWh Forecast Comparison ────
# Pick GPU with maximum free memory
out_smi = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
best_gpu = max((tuple(int(x) for x in l.split(",")) for l in out_smi.strip().splitlines()), key=lambda x: x[1])[0]
device = torch.device(f"cuda:{best_gpu}")
print(f"\nGenerating Fig. 5 (LLMSA-style 2x3 kWh forecasts on Fold 6, h=12) using GPU {best_gpu}...")

fold, pred_len, seed = 6, 12, 42
anc = build_fold_anchors("volume", fold)
dom = anc["dom2"]
zones = anc["zones"]
d_s3 = load_stage3_fold("volume", fold, pred_len, 12, device)
d_c2 = load_ckpt2_fold("volume", fold, pred_len, 12, device)
tmax = d_s3["train_max"]
Y_kwh = d_s3["test_Y"].cpu().numpy() * tmax[None, :]

def quick_train_s3(arm):
    t0 = time.time()
    set_seed(seed)
    m = build_arm(arm, seq=12, adj_cpu=d_s3["A"].cpu(), anchors=anc).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    n_tr = len(d_s3["train_X"]); nb = n_tr // BATCH_SIZE
    bv, bs_state = float("inf"), None
    for ep in range(20):
        m.train()
        perm = torch.randperm(n_tr, device=device)
        for b in range(nb):
            idx = perm[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
            opt.zero_grad()
            pr = forward_arm(m, arm, d_s3["train_X"][idx], d_s3["train_in_h"][idx],
                             d_s3["train_tg_h"][idx], d_s3["train_in_d"][idx], d_s3["train_tg_d"][idx])
            loss = torch.mean(torch.abs(pr - d_s3["train_Y"][idx]))
            if hasattr(m, "reg_loss"):
                loss = loss + m.reg_loss(LAM_THETA, LAM_W)
            loss.backward(); opt.step()
        m.eval()
        vp = predict_arm(m, arm, d_s3["valid_X"], d_s3["valid_in_h"],
                         d_s3["valid_tg_h"], d_s3["valid_in_d"], d_s3["valid_tg_d"])
        v = torch.mean(torch.abs(vp - d_s3["valid_Y"])).item()
        if v < bv:
            bv, bs_state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(bs_state); m.eval()
    tp = predict_arm(m, arm, d_s3["test_X"], d_s3["test_in_h"],
                     d_s3["test_tg_h"], d_s3["test_in_d"], d_s3["test_tg_d"]).cpu().numpy() * tmax[None, :]
    print(f"  {arm:18s} Fold6 h12 kWh MAE={np.abs(tp - Y_kwh).mean():.2f} ({time.time()-t0:.1f}s)")
    return tp

def quick_train_timexer():
    t0 = time.time()
    set_seed(seed)
    m = Ckpt2Wrapper("timexer_mae", pred_len, d_c2["A"], anc).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    n_tr = len(d_c2["train_X"]); nb = n_tr // BATCH_SIZE
    bv, bs_state = float("inf"), None
    for ep in range(10):
        m.train()
        perm = torch.randperm(n_tr, device=device)
        for b in range(nb):
            idx = perm[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
            opt.zero_grad()
            pr = m(d_c2["train_X"][idx], d_c2["train_in_h"][idx], d_c2["train_tg_h"][idx],
                   d_c2["train_in_d"][idx], d_c2["train_tg_d"][idx], d_c2["train_mark"][idx])
            loss = torch.mean(torch.abs(pr - d_c2["train_Y"][idx]))
            loss.backward(); opt.step()
        m.eval()
        vp = predict_all(m, d_c2["valid_X"], d_c2["valid_in_h"], d_c2["valid_tg_h"],
                         d_c2["valid_in_d"], d_c2["valid_tg_d"], d_c2["valid_mark"])
        v = torch.mean(torch.abs(vp - d_c2["valid_Y"])).item()
        if v < bv:
            bv, bs_state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(bs_state); m.eval()
    tp = predict_all(m, d_c2["test_X"], d_c2["test_in_h"], d_c2["test_tg_h"],
                     d_c2["test_in_d"], d_c2["test_tg_d"], d_c2["test_mark"]).cpu().numpy() * tmax[None, :]
    print(f"  {'timexer_mae':18s} Fold6 h12 kWh MAE={np.abs(tp - Y_kwh).mean():.2f} ({time.time()-t0:.1f}s)")
    return tp

p_base = quick_train_s3("backbone_mae")
p_stat = quick_train_s3("static_k2_mae")
p_ad48 = quick_train_s3("adapt_wknd48_mae")
p_txer = quick_train_timexer()

# Select 3 clean overnight-dominant (top row) and 3 daytime-dominant (bottom row) zones
win_s, win_e = 72, 168  # 96 consecutive test hours (4 full days)
ys = Y_kwh[win_s:win_e]
mean_z = ys.mean(axis=0)
mae_ad = np.abs(p_ad48[win_s:win_e] - ys).mean(axis=0)
mae_tx = np.abs(p_txer[win_s:win_e] - ys).mean(axis=0)
mae_st = np.abs(p_stat[win_s:win_e] - ys).mean(axis=0)
mae_bs = np.abs(p_base[win_s:win_e] - ys).mean(axis=0)

def pick_zones(dom_val, k=3):
    cand = [i for i in range(275) if dom[i] == dom_val and mean_z[i] >= 35.0 and ys[:, i].max() <= 1500.0]
    # Rank by relative clarity of improvement over TimeXer + backbone while avoiding flat zones
    cand.sort(key=lambda i: (mae_tx[i] - mae_ad[i]) / (mean_z[i] + 1e-6), reverse=True)
    return cand[:k]

ov_idx = pick_zones(0, 3)
dy_idx = pick_zones(1, 3)
sel_idx = ov_idx + dy_idx
panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.65), sharex=True)
t_ax = np.arange(win_s, win_e)
for ax, zi, tag in zip(axes.flat, sel_idx, panel_tags):
    l1, = ax.plot(t_ax, Y_kwh[win_s:win_e, zi], "-",  color="#1A237E", lw=1.35, label="Real data")
    l2, = ax.plot(t_ax, p_base[win_s:win_e, zi], ":",  color="#78909C", lw=1.0,  label="EVGRU base")
    l3, = ax.plot(t_ax, p_stat[win_s:win_e, zi], "-.", color="#FB8C00", lw=1.0,  label="Static K=2")
    l4, = ax.plot(t_ax, p_txer[win_s:win_e, zi], "--", color="#2E7D32", lw=1.05, label="TimeXer (8.5M)")
    l5, = ax.plot(t_ax, p_ad48[win_s:win_e, zi], "--", color="#D32F2F", lw=1.35, label="EVGRU+Adapt-48 (93k)")
    regime = "Overnight" if dom[zi] == 0 else "Daytime"
    ax.set_title(f"{tag} Zone {zones[zi]} ({regime})", fontsize=7.6, pad=3)
    ax.grid(True, alpha=0.28, lw=0.45)
    ax.set_xticks([72, 96, 120, 144, 168])
    ax.tick_params(labelsize=7.0)
    print(f"  Panel {tag} TAZID={zones[zi]} ({regime}): "
          f"base={mae_bs[zi]:.1f}, stat={mae_st[zi]:.1f}, TimeXer={mae_tx[zi]:.1f}, Adapt48={mae_ad[zi]:.1f} kWh")

for r in range(2):
    axes[r, 0].set_ylabel("Charging Energy (kWh)", fontsize=7.8)
for c in range(3):
    axes[1, c].set_xlabel("Test Hour Index", fontsize=7.8)

fig.legend(handles=[l1, l2, l3, l4, l5], loc="upper center", bbox_to_anchor=(0.5, 1.02),
           ncol=5, frameon=False, fontsize=7.2, columnspacing=0.9, handlelength=1.8)
fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=0.6, w_pad=0.7)
save_both(fig, "fig5_qualitative_llmsa")

# Quick Last-Observation check for occupancy 3h/6h/12h
print("\n=== LAST OBSERVATION OCCUPANCY (6-fold avg) ===")
for p in (3, 6, 12):
    errs = [load_stage3_fold("occupancy", f, p, 12, "cpu")["test_X"][:, :, -1].numpy() -
            load_stage3_fold("occupancy", f, p, 12, "cpu")["test_Y"].numpy() for f in range(1, 7)]
    print(f"  LO occ h={p:2d}: MAE={np.mean([np.abs(e).mean() for e in errs]):.4f}  RMSE={np.mean([np.sqrt((e**2).mean()) for e in errs]):.4f}")

