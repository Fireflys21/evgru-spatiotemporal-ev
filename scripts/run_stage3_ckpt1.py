"""Stage 3 Checkpoint 1 runner:
  1) Instant closed-form baselines (R === 0) for occupancy & volume
  2) Multi-GPU resumable sweep over all 10 fair MAE neural arms
  3) Full summary: 6-fold avg ± 3-seed std, per-fold table, majority vs minority
     zones, and proper fold-level (n=6, zero pseudoreplication) + 18-cell paired tests."""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import argparse
import copy
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))

from train_stage_2_5 import EPOCHS, BATCH_SIZE, WEIGHT_DECAY, LAM_THETA, LAM_W, set_seed
from stage3_models import ARMS, build_fold_anchors, load_stage3_fold, build_arm

CODE_S3 = _os.path.join(_REPO_ROOT, "src")
RES_ROOT = _os.path.join(_REPO_ROOT, "results") + "/stage3"
FOLDS, SEEDS, PRED_LENS = [1, 2, 3, 4, 5, 6], [42, 43, 44], [3, 6, 12]


def run_closed_form(target_var: str):
    """Evaluate all closed-form (R === 0) static & Ridge-MAP adaptive anchors."""
    device = torch.device("cpu")
    rows = []
    for fold in FOLDS:
        anc = build_fold_anchors(target_var, fold)
        dom = anc["dom2"]
        for p in PRED_LENS:
            d = load_stage3_fold(target_var, fold, p, 12, device)
            occ = d["test_X"].numpy()          # (n, N, 12)
            Y = d["test_Y"].numpy()            # (n, N)
            in_h = d["test_in_h"].numpy()
            tg_h = d["test_tg_h"].numpy()
            in_d = d["test_in_d"].numpy()
            tg_d = d["test_tg_d"].numpy()
            in_48 = (in_d >= 5).astype(np.int64) * 24 + in_h
            tg_48 = (tg_d >= 5).astype(np.int64) * 24 + tg_h
            th = anc["theta"]
            tmax = d["train_max"]

            shapes = {
                "k1": (anc["W1"] @ (24.0 * anc["H1"]), False),
                "k2": (anc["W2"] @ (24.0 * anc["H2"]), False),
                "k3": (anc["W3"] @ (24.0 * anc["H3"]), False),
                "emp24": (anc["S_emp24"], False),
                "wknd48": (anc["S_wknd48"], True),
            }
            for name, (S, is48) in shapes.items():
                ii, it = (in_48, tg_48) if is48 else (in_h, tg_h)
                # Static R === 0
                Bm = th[:, None] * S
                pred_st = Bm[:, it].T
                # Adaptive Ridge-MAP (kappa=2.0) R === 0
                s_in = S[:, ii].transpose(1, 0, 2)
                s_out = S[:, it].T
                kappa = 2.0
                alpha = np.clip(((occ * s_in).sum(-1) + kappa * th[None, :]) /
                                ((s_in ** 2).sum(-1) + kappa), 0.0, 2.0)
                pred_ad = alpha * s_out

                for mode, pred in (("only_static", pred_st), ("only_adapt", pred_ad)):
                    err = pred - Y
                    rec = {
                        "target": target_var, "model": f"{mode}_{name}", "fold": fold, "pred_len": p,
                        "mae_norm": float(np.abs(err).mean()),
                        "rmse_norm": float(np.sqrt((err ** 2).mean())),
                        "mae_maj": float(np.abs(err[:, dom == 0]).mean()),
                        "mae_min": float(np.abs(err[:, dom == 1]).mean()),
                    }
                    if tmax is not None:
                        ek = err * tmax[None, :]
                        rec["mae_kwh"] = float(np.abs(ek).mean())
                        rec["rmse_kwh"] = float(np.sqrt((ek ** 2).mean()))
                        rec["mae_kwh_maj"] = float(np.abs(ek[:, dom == 0]).mean())
                        rec["mae_kwh_min"] = float(np.abs(ek[:, dom == 1]).mean())
                    rows.append(rec)

    df = pd.DataFrame(rows)
    out_dir = f"{RES_ROOT}/{target_var}"
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(f"{out_dir}/closed_form_per_fold.csv", index=False)
    agg_cols = [c for c in ("mae_norm", "rmse_norm", "mae_maj", "mae_min",
                            "mae_kwh", "rmse_kwh") if c in df.columns]
    summ = df.groupby(["pred_len", "model"], as_index=False)[agg_cols].mean()
    summ.to_csv(f"{out_dir}/closed_form_summary.csv", index=False)
    print(f"\n=== CLOSED-FORM (R === 0) SUMMARY: {target_var.upper()} (6-fold avg) ===")
    print(summ.sort_values(["pred_len", "mae_kwh" if "mae_kwh" in summ else "mae_norm"]).to_string(index=False, float_format=lambda x: f"{x:.5f}"))


def forward_arm(model, arm, X, in_h, tg_h, in_d, tg_d):
    if arm == "backbone_mae":
        return model(X)
    return model(X, in_h, tg_h, in_d, tg_d)


def predict_arm(model, arm, X, in_h, tg_h, in_d, tg_d, bs=512):
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            outs.append(forward_arm(model, arm, X[s:s+bs], in_h[s:s+bs],
                                    tg_h[s:s+bs], in_d[s:s+bs], tg_d[s:s+bs]))
    return torch.cat(outs)


def train_single(target_var: str, arm: str, fold: int, seed: int, pred_len: int, device_str: str):
    outdir = f"{RES_ROOT}/{target_var}/runs"
    run = f"{arm}_f{fold}_s{seed}_p{pred_len}"
    rundir = os.path.join(outdir, run)
    os.makedirs(rundir, exist_ok=True)
    device = torch.device(device_str)

    set_seed(seed)
    anc = build_fold_anchors(target_var, fold)
    d = load_stage3_fold(target_var, fold, pred_len, 12, device)
    assert anc["zones"] == d["zones"]

    model = build_arm(arm, seq=12, adj_cpu=d["A"].cpu(), anchors=anc).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optim = torch.optim.Adam(model.parameters(), weight_decay=WEIGHT_DECAY)

    n_train = len(d["train_X"])
    n_batches = n_train // BATCH_SIZE
    best_val, best_epoch, best_state = float("inf"), -1, None
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for b in range(n_batches):
            idx = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            optim.zero_grad()
            pred = forward_arm(model, arm, d["train_X"][idx], d["train_in_h"][idx],
                               d["train_tg_h"][idx], d["train_in_d"][idx], d["train_tg_d"][idx])
            loss = torch.mean(torch.abs(pred - d["train_Y"][idx]))
            if hasattr(model, "reg_loss"):
                loss = loss + model.reg_loss(LAM_THETA, LAM_W)
            loss.backward()
            optim.step()
        model.eval()
        v_pred = predict_arm(model, arm, d["valid_X"], d["valid_in_h"],
                             d["valid_tg_h"], d["valid_in_d"], d["valid_tg_d"])
        val = torch.mean(torch.abs(v_pred - d["valid_Y"])).item()
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
    wall = time.time() - t0

    model.load_state_dict(best_state)
    model.eval()
    t_pred = predict_arm(model, arm, d["test_X"], d["test_in_h"],
                         d["test_tg_h"], d["test_in_d"], d["test_tg_d"]).cpu().numpy()
    Y_np = d["test_Y"].cpu().numpy()
    err = t_pred - Y_np
    dom = anc["dom2"]

    metrics = {
        "target": target_var, "arm": arm, "fold": fold, "seed": seed, "pred_len": pred_len,
        "mae_norm": float(np.abs(err).mean()),
        "rmse_norm": float(np.sqrt((err ** 2).mean())),
        "mae_maj": float(np.abs(err[:, dom == 0]).mean()),
        "mae_min": float(np.abs(err[:, dom == 1]).mean()),
        "n_maj": int((dom == 0).sum()), "n_min": int((dom == 1).sum()),
        "best_epoch": best_epoch, "wall_s": wall, "n_params": n_params,
    }
    if d["train_max"] is not None:
        ek = err * d["train_max"][None, :]
        metrics["mae_kwh"] = float(np.abs(ek).mean())
        metrics["rmse_kwh"] = float(np.sqrt((ek ** 2).mean()))
        metrics["mae_kwh_maj"] = float(np.abs(ek[:, dom == 0]).mean())
        metrics["mae_kwh_min"] = float(np.abs(ek[:, dom == 1]).mean())
    if hasattr(model, "kappa_raw"):
        k_np = torch.nn.functional.softplus(model.kappa_raw).detach().cpu().numpy()
        metrics["kappa_median"] = float(np.median(k_np))
        metrics["kappa_mean"] = float(k_np.mean())

    with open(os.path.join(rundir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{target_var}:{run}] ep={best_epoch:2d} mae={metrics['mae_norm']:.5f} "
          f"(maj={metrics['mae_maj']:.5f}, min={metrics['mae_min']:.5f}) {wall:.1f}s")


def free_gpus(min_free_mb=4096):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    slots = []
    for line in out.strip().splitlines():
        i, free = (int(x) for x in line.split(","))
        n_w = 2 if free >= 10000 else (1 if free >= min_free_mb else 0)
        print(f"  GPU {i}: {free} MiB free -> {n_w} workers")
        slots.extend([i] * n_w)
    return slots


def summarize(target_var: str, arms):
    out_dir = f"{RES_ROOT}/{target_var}"
    runs_dir = f"{out_dir}/runs"
    rows = []
    for arm, f, s, p in itertools.product(arms, FOLDS, SEEDS, PRED_LENS):
        mp = f"{runs_dir}/{arm}_f{f}_s{s}_p{p}/metrics.json"
        if os.path.exists(mp):
            rows.append(json.load(open(mp)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out_dir}/sweep_log.csv", index=False)

    primary = "mae_kwh" if target_var == "volume" else "mae_norm"
    rmse_col = "rmse_kwh" if target_var == "volume" else "rmse_norm"
    maj_col = "mae_kwh_maj" if target_var == "volume" else "mae_maj"
    min_col = "mae_kwh_min" if target_var == "volume" else "mae_min"

    # 6-fold avg per seed, then mean ± std over 3 seeds
    per_seed = df.groupby(["pred_len", "arm", "seed"], as_index=False)[
        [primary, rmse_col, maj_col, min_col, "best_epoch"]].mean()
    med_ep = df.groupby(["pred_len", "arm"], as_index=False)["best_epoch"].median().rename(
        columns={"best_epoch": "med_ep"})
    agg = per_seed.groupby(["pred_len", "arm"], as_index=False).agg(
        mae_mean=(primary, "mean"), mae_std=(primary, "std"),
        rmse_mean=(rmse_col, "mean"), rmse_std=(rmse_col, "std"),
        maj_mean=(maj_col, "mean"), min_mean=(min_col, "mean"),
    ).merge(med_ep, on=["pred_len", "arm"])
    agg.to_csv(f"{out_dir}/summary_table.csv", index=False)
    print(f"\n=== STAGE 3 NEURAL SUMMARY: {target_var.upper()} ({primary}, 6-fold avg, mean ± std over 3 seeds) ===")
    print(agg.sort_values(["pred_len", "mae_mean"]).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # Per-fold breakdown (3-seed mean) at h=12
    pf = df[df["pred_len"] == 12].groupby(["arm", "fold"])[primary].mean().unstack("fold")
    pf["mean"] = pf.mean(axis=1)
    pf.to_csv(f"{out_dir}/per_fold_h12.csv")
    print(f"\n=== PER-FOLD {primary} AT h=12 ({target_var.upper()}) ===")
    print(pf.sort_values("mean").to_string(float_format=lambda x: f"{x:.5f}"))

    # Paired tests (proper fold-level n=6 AND 18-cell)
    pairs = [
        ("adapt_k2_mae", "backbone_mae"),
        ("adapt_k2_mae", "backbone_tod_mae"),
        ("adapt_k2_mae", "static_k2_mae"),
        ("adapt_k2_mae", "adapt_k1_mae"),
        ("adapt_k2_mae", "adapt_emp24_mae"),
        ("static_k2_mae", "backbone_mae"),
        ("static_k2_mae", "static_k1_mae"),
        ("static_k2_mae", "backbone_tod_mae"),
        ("adapt_k2wknd48_mae", "backbone_mae"),
        ("adapt_k2wknd48_mae", "backbone_tod_mae"),
        ("adapt_k2wknd48_mae", "adapt_k2_mae"),
        ("adapt_wknd48_mae", "backbone_mae"),
        ("adapt_wknd48_mae", "backbone_tod_mae"),
        ("adapt_emp24_mae", "backbone_mae"),
        ("adapt_emp24_mae", "backbone_tod_mae"),
    ]
    trows = []
    for p in PRED_LENS:
        sub = df[df["pred_len"] == p]
        for a, b in pairs:
            sa = sub[sub["arm"] == a].set_index(["fold", "seed"])[primary]
            sb = sub[sub["arm"] == b].set_index(["fold", "seed"])[primary]
            idx = sa.index.intersection(sb.index)
            if len(idx) == 0:
                continue
            va, vb = sa.loc[idx].to_numpy(), sb.loc[idx].to_numpy()
            # Proper fold-level (n=6, seed-averaged per fold)
            fa = sub[sub["arm"] == a].groupby("fold")[primary].mean()
            fb = sub[sub["arm"] == b].groupby("fold")[primary].mean()
            fidx = fa.index.intersection(fb.index)
            fva, fvb = fa.loc[fidx].to_numpy(), fb.loc[fidx].to_numpy()
            t6, p6 = stats.ttest_rel(fva, fvb)
            try:
                w6 = stats.wilcoxon(fva - fvb).pvalue
            except Exception:
                w6 = np.nan
            t18, p18 = stats.ttest_rel(va, vb)
            trows.append({
                "pred_len": p, "A": a, "B": b,
                "mean_A": float(va.mean()), "mean_B": float(vb.mean()),
                "rel_improv_pct": float((vb.mean() - va.mean()) / vb.mean() * 100.0),
                "fold_wins_of_6": int((fva < fvb).sum()),
                "p_fold6_t": float(p6), "p_fold6_wilc": float(w6), "p_18cell_t": float(p18),
            })
    tdf = pd.DataFrame(trows)
    tdf.to_csv(f"{out_dir}/paired_tests.csv", index=False)
    print(f"\n=== PAIRED TESTS ({target_var.upper()}, {primary}) ===")
    print(tdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["closed_form", "sweep", "worker", "summary"], required=True)
    ap.add_argument("--target", choices=["occupancy", "volume"], default="occupancy")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--arm", default="")
    ap.add_argument("--fold", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pred_len", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.mode == "closed_form":
        run_closed_form(args.target)
    elif args.mode == "worker":
        train_single(args.target, args.arm, args.fold, args.seed, args.pred_len, args.device)
    elif args.mode == "summary":
        summarize(args.target, args.arms)
    elif args.mode == "sweep":
        run_closed_form(args.target)
        runs_dir = f"{RES_ROOT}/{args.target}/runs"
        os.makedirs(runs_dir, exist_ok=True)
        jobs = list(itertools.product(args.arms, FOLDS, SEEDS, PRED_LENS))
        pending = [j for j in jobs if not os.path.exists(f"{runs_dir}/{j[0]}_f{j[1]}_s{j[2]}_p{j[3]}/metrics.json")]
        print(f"\n[{args.target}] {len(jobs)} total jobs, {len(pending)} pending")
        if pending:
            slots = free_gpus()
            assert slots, "No free GPUs"
            q = queue.Queue()
            for j in pending:
                q.put((j, 0))
            lock, t0, done, fails = threading.Lock(), time.time(), [0], []

            def worker_fn(gpu):
                while True:
                    try:
                        j, tries = q.get_nowait()
                    except queue.Empty:
                        return
                    arm, f, s, p = j
                    cmd = [sys.executable, f"{CODE_S3}/run_stage3_ckpt1.py",
                           "--mode", "worker", "--target", args.target,
                           "--arm", arm, "--fold", str(f), "--seed", str(s),
                           "--pred_len", str(p), "--device", "cuda:0"]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
                    with lock:
                        if r.returncode == 0:
                            done[0] += 1
                            if done[0] % 20 == 0 or done[0] == len(pending):
                                last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
                                print(f"  [{done[0]}/{len(pending)} {time.time()-t0:.0f}s] {last}", flush=True)
                        elif "out of memory" in r.stderr.lower() and tries < 2:
                            q.put((j, tries + 1))
                        else:
                            fails.append((j, r.stderr[-500:]))
                            print(f"  FAIL {j} gpu{gpu}: {r.stderr[-300:]}", flush=True)

            threads = [threading.Thread(target=worker_fn, args=(g,)) for g in slots]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            print(f"\nSweep finished in {time.time()-t0:.0f}s | failures={len(fails)}")
        summarize(args.target, args.arms)


if __name__ == "__main__":
    main()

