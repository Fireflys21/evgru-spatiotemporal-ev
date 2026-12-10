"""Stage 3 Checkpoint 2:
  1) Fair same-loss (MAE) multi-horizon official baselines:
     lstm_mae, gcnlstm_mae, timesnet_mae, timexer_mae (3h, 6h, 12h)
  2) Backbone-agnostic Ridge-MAP Adaptive Anchor attachment:
     gcnlstm_adapt_k2, gcnlstm_adapt_wknd48, timexer_adapt_k2, timexer_adapt_wknd48
  All strictly leakage-free per-fold, evaluated on BOTH occupancy and volume (kWh)."""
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
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _os.path.join(_REPO_ROOT, "code-transformer"))

import importlib.util, types
for _m in ("torch_geometric_temporal", "torch_geometric_temporal.nn",
           "torch_geometric_temporal.nn.attention",
           "torch_geometric_temporal.nn.attention.astgcn"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["torch_geometric_temporal.nn.attention.astgcn"].ASTGCN = nn.Module
_ref = types.ModuleType("reformer_pytorch")
_ref.LSHSelfAttention = nn.Module
sys.modules.setdefault("reformer_pytorch", _ref)

_spec = importlib.util.spec_from_file_location("official_baselines", _os.path.join(_REPO_ROOT, "code", "baselines.py"))
official_baselines = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(official_baselines)
from models import TimeXer as timexer_mod
from models import TimesNet as timesnet_mod
from utils.timefeatures import time_features

import urbanev_evgru_adapter as adapter
from train_stage_2_5 import BATCH_SIZE, WEIGHT_DECAY, LAM_THETA, LAM_W, set_seed
from stage3_models import inv_softplus, logit, build_fold_anchors

CODE_S3 = _os.path.join(_REPO_ROOT, "src")
RES_ROOT = _os.path.join(_REPO_ROOT, "results") + "/stage3_ckpt2"
FOLDS, SEEDS, PRED_LENS = [1, 2, 3, 4, 5, 6], [42, 43, 44], [3, 6, 12]

CKPT2_ARMS = (
    "lstm_mae",
    "gcnlstm_mae",
    "gcnlstm_adapt_k2",
    "gcnlstm_adapt_wknd48",
    "timesnet_mae",
    "timexer_mae",
    "timexer_adapt_k2",
    "timexer_adapt_wknd48",
)


def load_ckpt2_fold(target_var: str, fold: int, pred_len: int, seq_len: int, device):
    kwargs = dict(fold=fold, pred_len=pred_len, seq_len=seq_len,
                  target_var=target_var, use_weather=False, use_poi=False,
                  adj_variant="symmetric")
    if target_var == "volume":
        kwargs["norm"] = "train_max"
    data = adapter.load_urbanev_fold(**kwargs)
    out = {
        "A": torch.from_numpy(data["A"]).to(device),
        "zones": [str(z) for z in data["meta"]["zone_cols"]],
        "train_max": (np.asarray(data["scalers"]["target"].train_max, dtype=np.float32).reshape(-1)
                      if target_var == "volume" else None),
    }
    for s in ("train", "valid", "test"):
        X, Y = data[f"{s}_X"], data[f"{s}_Y"]
        n = len(X)
        t_idx = data["time"][s]
        hrs = np.asarray(t_idx.hour, dtype=np.int64)
        dow = np.asarray(t_idx.dayofweek, dtype=np.int64)
        # Official code-transformer time features (4 features for freq='h')
        marks = time_features(pd.DatetimeIndex(t_idx), freq="h").T.astype(np.float32)  # (L, 4)
        in_h = np.lib.stride_tricks.sliding_window_view(hrs, seq_len)[:n]
        in_d = np.lib.stride_tricks.sliding_window_view(dow, seq_len)[:n]
        in_m = np.lib.stride_tricks.sliding_window_view(marks, seq_len, axis=0)[:n].transpose(0, 2, 1)
        off = seq_len + pred_len - 1
        tg_h = hrs[off: off + n]
        tg_d = dow[off: off + n]
        assert (tg_h == np.asarray(data["target_time"][s].hour)).all()
        out[f"{s}_X"] = torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).to(device)  # (n, N, T)
        out[f"{s}_Y"] = torch.from_numpy(Y).to(device)
        out[f"{s}_in_h"] = torch.from_numpy(np.ascontiguousarray(in_h)).to(device)
        out[f"{s}_tg_h"] = torch.from_numpy(np.ascontiguousarray(tg_h)).to(device)
        out[f"{s}_in_d"] = torch.from_numpy(np.ascontiguousarray(in_d)).to(device)
        out[f"{s}_tg_d"] = torch.from_numpy(np.ascontiguousarray(tg_d)).to(device)
        out[f"{s}_mark"] = torch.from_numpy(np.ascontiguousarray(in_m)).to(device)  # (n, T, 4)
    return out


def make_transformer_cfg(pred_len: int, use_norm: int, node: int = 275, d_model: int = 512, d_ff: int = 2048):
    return SimpleNamespace(
        task_name="long_term_forecast",
        features="M",
        seq_len=12,
        label_len=12,
        pred_len=pred_len,
        enc_in=node,
        dec_in=node,
        c_out=node,
        d_model=d_model,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=d_ff,
        top_k=5,
        num_kernels=6,
        factor=1,
        dropout=0.1,
        embed="timeF",
        freq="h",
        activation="gelu",
        use_norm=use_norm,
        patch_len=12,
    )


class RidgeMAPAnchorBlock(nn.Module):
    """Backbone-agnostic Ridge-MAP window-adaptive anchor module."""

    def __init__(self, anchor_kind: str, anchors: dict, node: int = 275, kappa_init: float = 2.0):
        super().__init__()
        self.anchor_kind = anchor_kind
        self.is_48 = (anchor_kind == "wknd48")
        self.M = 48.0 if self.is_48 else 24.0
        theta_init = torch.from_numpy(anchors["theta"].astype(np.float32))
        self.register_buffer("theta_init", theta_init)
        self.theta_raw = nn.Parameter(logit(theta_init))
        if anchor_kind == "k2":
            self.K = 2
            W_init = torch.from_numpy(anchors["W2"].astype(np.float32))
            H_init = torch.from_numpy(anchors["H2"].astype(np.float32))
            self.register_buffer("W_nmf", W_init)
            self.w_logits = nn.Parameter(torch.log(W_init.clamp(min=1e-6)))
            self.h_raw = nn.Parameter(inv_softplus(24.0 * H_init))
        elif anchor_kind == "wknd48":
            self.K = 0
            S_init = torch.from_numpy(anchors["S_wknd48"].astype(np.float32))
            self.register_buffer("S_init", S_init)
            self.s_raw = nn.Parameter(inv_softplus(S_init))
        else:
            raise ValueError(anchor_kind)
        self.kappa_raw = nn.Parameter(inv_softplus(torch.full((node,), float(kappa_init))))

    def theta(self):
        return torch.sigmoid(self.theta_raw)

    def shape_matrix(self):
        if self.K == 2:
            W = torch.softmax(self.w_logits, dim=1)
            Hp = F.softplus(self.h_raw)
            H = 24.0 * Hp / Hp.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return W @ H
        Sp = F.softplus(self.s_raw)
        return self.M * Sp / Sp.sum(dim=1, keepdim=True).clamp(min=1e-6)

    def decompose(self, occ, in_h, tg_h, in_d, tg_d):
        idx_in = ((in_d >= 5).long() * 24 + in_h) if self.is_48 else in_h
        idx_tg = ((tg_d >= 5).long() * 24 + tg_h) if self.is_48 else tg_h
        S = self.shape_matrix()
        s_in = S[:, idx_in].permute(1, 0, 2)
        s_out = S[:, idx_tg].t()
        kappa = F.softplus(self.kappa_raw).unsqueeze(0)
        theta = self.theta().unsqueeze(0)
        alpha = (((occ * s_in).sum(dim=-1) + kappa * theta) /
                 ((s_in * s_in).sum(dim=-1) + kappa)).clamp(0.0, 2.0)
        return alpha.unsqueeze(-1) * s_in, alpha * s_out

    def reg_loss(self, lam_theta=1e-3, lam_w=1e-3):
        reg = lam_theta * torch.sum((self.theta() - self.theta_init) ** 2)
        if self.K == 2:
            W = torch.softmax(self.w_logits, dim=1)
            reg = reg + lam_w * torch.sum((W - self.W_nmf) ** 2)
        else:
            S = self.shape_matrix()
            reg = reg + lam_w * torch.mean((S - self.S_init) ** 2) * S.size(0)
        return reg


class Ckpt2Wrapper(nn.Module):
    def __init__(self, arm: str, pred_len: int, adj_device: torch.Tensor, anchors: dict):
        super().__init__()
        self.arm = arm
        self.anchor = None
        if arm == "lstm_mae":
            self.net = official_baselines.Lstm(seq=12, n_fea=1, node=275)
            self.kind = "rnn"
        elif arm.startswith("gcnlstm"):
            self.net = official_baselines.Gcnlstm(
                seq=12, n_fea=1, adj_dense=adj_device, node=275,
                gcn_out=32, gcn_layers=1, lstm_hidden_dim=32, lstm_layers=1, hidden_dim=32)
            self.kind = "rnn"
            if arm == "gcnlstm_adapt_k2":
                self.anchor = RidgeMAPAnchorBlock("k2", anchors)
            elif arm == "gcnlstm_adapt_wknd48":
                self.anchor = RidgeMAPAnchorBlock("wknd48", anchors)
        elif arm == "timesnet_mae":
            self.net = timesnet_mod.Model(make_transformer_cfg(pred_len, use_norm=1, d_model=64, d_ff=64))
            self.kind = "timesnet"
        elif arm.startswith("timexer"):
            use_norm = 1 if arm == "timexer_mae" else 0
            self.net = timexer_mod.Model(make_transformer_cfg(pred_len, use_norm=use_norm))
            self.kind = "timexer"
            if arm == "timexer_adapt_k2":
                self.anchor = RidgeMAPAnchorBlock("k2", anchors)
            elif arm == "timexer_adapt_wknd48":
                self.anchor = RidgeMAPAnchorBlock("wknd48", anchors)
        else:
            raise ValueError(arm)

    def _call_backbone(self, x_bnt, x_mark):
        if self.kind == "rnn":
            out = self.net(x_bnt, extra_feat="None")
            if out.dim() == 1:
                out = out.unsqueeze(0)
            return out
        x_btn = x_bnt.transpose(1, 2)  # (B, T, N)
        if self.kind == "timesnet":
            return self.net.forecast(x_btn, x_mark, None, None)[:, -1, :]
        return self.net.forecast_multi(x_btn, x_mark, None, None)[:, -1, :]

    def forward(self, occ, in_h, tg_h, in_d, tg_d, x_mark):
        if self.anchor is None:
            return self._call_backbone(occ, x_mark)
        b_in, b_out = self.anchor.decompose(occ, in_h, tg_h, in_d, tg_d)
        resid = self._call_backbone(occ - b_in, x_mark)
        return b_out + resid


def predict_all(model, X, in_h, tg_h, in_d, tg_d, mark, bs=128):
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            outs.append(model(X[s:s+bs], in_h[s:s+bs], tg_h[s:s+bs],
                              in_d[s:s+bs], tg_d[s:s+bs], mark[s:s+bs]))
    return torch.cat(outs)


def smoke_test():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    anc = build_fold_anchors("occupancy", 1)
    d = load_ckpt2_fold("occupancy", 1, 12, 12, device)
    for arm in CKPT2_ARMS:
        m = Ckpt2Wrapper(arm, 12, d["A"], anc).to(device)
        out = m(d["train_X"][:4], d["train_in_h"][:4], d["train_tg_h"][:4],
                d["train_in_d"][:4], d["train_tg_d"][:4], d["train_mark"][:4])
        assert out.shape == (4, 275) and torch.isfinite(out).all(), f"{arm} failed: {out.shape}"
        loss = torch.mean(torch.abs(out - d["train_Y"][:4]))
        if m.anchor is not None:
            loss = loss + m.anchor.reg_loss(LAM_THETA, LAM_W)
        loss.backward()
        n_p = sum(p.numel() for p in m.parameters())
        print(f"  SMOKE PASS: {arm:22s} | params={n_p:>10,} | out={tuple(out.shape)}")


def train_single(target_var: str, arm: str, fold: int, seed: int, pred_len: int, device_str: str):
    outdir = f"{RES_ROOT}/{target_var}/runs"
    run = f"{arm}_f{fold}_s{seed}_p{pred_len}"
    rundir = os.path.join(outdir, run)
    os.makedirs(rundir, exist_ok=True)
    device = torch.device(device_str)

    set_seed(seed)
    anc = build_fold_anchors(target_var, fold)
    d = load_ckpt2_fold(target_var, fold, pred_len, 12, device)
    assert anc["zones"] == d["zones"]

    model = Ckpt2Wrapper(arm, pred_len, d["A"], anc).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    is_tr = arm.startswith(("timexer", "timesnet"))
    epochs = 10 if is_tr else 20
    lr = 1e-4 if is_tr else 1e-3
    wd = 0.0 if is_tr else WEIGHT_DECAY
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    n_train = len(d["train_X"])
    n_batches = n_train // BATCH_SIZE
    best_val, best_epoch, best_state = float("inf"), -1, None
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for b in range(n_batches):
            idx = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            optim.zero_grad()
            pred = model(d["train_X"][idx], d["train_in_h"][idx], d["train_tg_h"][idx],
                         d["train_in_d"][idx], d["train_tg_d"][idx], d["train_mark"][idx])
            loss = torch.mean(torch.abs(pred - d["train_Y"][idx]))
            if model.anchor is not None:
                loss = loss + model.anchor.reg_loss(LAM_THETA, LAM_W)
            loss.backward()
            optim.step()
        model.eval()
        v_pred = predict_all(model, d["valid_X"], d["valid_in_h"], d["valid_tg_h"],
                             d["valid_in_d"], d["valid_tg_d"], d["valid_mark"])
        val = torch.mean(torch.abs(v_pred - d["valid_Y"])).item()
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
    wall = time.time() - t0

    model.load_state_dict(best_state)
    model.eval()
    t_pred = predict_all(model, d["test_X"], d["test_in_h"], d["test_tg_h"],
                         d["test_in_d"], d["test_tg_d"], d["test_mark"]).cpu().numpy()
    Y_np = d["test_Y"].cpu().numpy()
    err = t_pred - Y_np
    dom = anc["dom2"]
    metrics = {
        "target": target_var, "arm": arm, "fold": fold, "seed": seed, "pred_len": pred_len,
        "mae_norm": float(np.abs(err).mean()),
        "rmse_norm": float(np.sqrt((err ** 2).mean())),
        "mae_maj": float(np.abs(err[:, dom == 0]).mean()),
        "mae_min": float(np.abs(err[:, dom == 1]).mean()),
        "best_epoch": best_epoch, "epochs": epochs, "wall_s": wall, "n_params": n_params,
    }
    if d["train_max"] is not None:
        ek = err * d["train_max"][None, :]
        metrics["mae_kwh"] = float(np.abs(ek).mean())
        metrics["rmse_kwh"] = float(np.sqrt((ek ** 2).mean()))
        metrics["mae_kwh_maj"] = float(np.abs(ek[:, dom == 0]).mean())
        metrics["mae_kwh_min"] = float(np.abs(ek[:, dom == 1]).mean())

    with open(os.path.join(rundir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    val_show = metrics["mae_kwh"] if target_var == "volume" else metrics["mae_norm"]
    print(f"[{target_var}:{run}] ep={best_epoch:2d}/{epochs} mae={val_show:.5f} {wall:.1f}s")


def free_gpus():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    slots = []
    for line in out.strip().splitlines():
        i, free = (int(x) for x in line.split(","))
        n_w = 1 if free >= 9000 else 0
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
    print(f"\n=== CHECKPOINT 2 SUMMARY: {target_var.upper()} ({primary}, 6-fold avg, mean ± std over 3 seeds) ===")
    print(agg.sort_values(["pred_len", "mae_mean"]).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    pairs = [
        ("gcnlstm_adapt_k2", "gcnlstm_mae"),
        ("gcnlstm_adapt_wknd48", "gcnlstm_mae"),
        ("timexer_adapt_k2", "timexer_mae"),
        ("timexer_adapt_wknd48", "timexer_mae"),
        ("gcnlstm_adapt_wknd48", "timexer_mae"),
        ("timexer_adapt_wknd48", "timesnet_mae"),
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
            fa = sub[sub["arm"] == a].groupby("fold")[primary].mean()
            fb = sub[sub["arm"] == b].groupby("fold")[primary].mean()
            fidx = fa.index.intersection(fb.index)
            fva, fvb = fa.loc[fidx].to_numpy(), fb.loc[fidx].to_numpy()
            _, p6 = stats.ttest_rel(fva, fvb)
            try:
                w6 = stats.wilcoxon(fva - fvb).pvalue
            except Exception:
                w6 = np.nan
            _, p18 = stats.ttest_rel(va, vb)
            trows.append({
                "pred_len": p, "A": a, "B": b,
                "mean_A": float(va.mean()), "mean_B": float(vb.mean()),
                "rel_improv_pct": float((vb.mean() - va.mean()) / vb.mean() * 100.0),
                "fold_wins_of_6": int((fva < fvb).sum()),
                "p_fold6_t": float(p6), "p_fold6_wilc": float(w6), "p_18cell_t": float(p18),
            })
    tdf = pd.DataFrame(trows)
    tdf.to_csv(f"{out_dir}/paired_tests.csv", index=False)
    print(f"\n=== CHECKPOINT 2 PAIRED TESTS ({target_var.upper()}, {primary}) ===")
    print(tdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "sweep", "worker", "summary"], required=True)
    ap.add_argument("--target", choices=["occupancy", "volume"], default="occupancy")
    ap.add_argument("--arms", nargs="+", default=list(CKPT2_ARMS))
    ap.add_argument("--arm", default="")
    ap.add_argument("--fold", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pred_len", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.mode == "smoke":
        smoke_test()
    elif args.mode == "worker":
        train_single(args.target, args.arm, args.fold, args.seed, args.pred_len, args.device)
    elif args.mode == "summary":
        summarize(args.target, args.arms)
    elif args.mode == "sweep":
        runs_dir = f"{RES_ROOT}/{args.target}/runs"
        os.makedirs(runs_dir, exist_ok=True)
        jobs = list(itertools.product(args.arms, FOLDS, SEEDS, PRED_LENS))
        pending = [j for j in jobs if not os.path.exists(f"{runs_dir}/{j[0]}_f{j[1]}_s{j[2]}_p{j[3]}/metrics.json")]
        print(f"\n[ckpt2:{args.target}] {len(jobs)} total jobs, {len(pending)} pending")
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
                    cmd = [sys.executable, f"{CODE_S3}/run_stage3_ckpt2.py",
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

