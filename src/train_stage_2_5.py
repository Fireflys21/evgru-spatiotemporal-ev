"""
train_stage_2_5.py — Stage 2.5 single-run driver: train one EVGRU v4 model
(backbone | anchored) on one (fold, seed, pred_len) cell under the UrbanEV
reference protocol, evaluate on the fold's test split, write artifacts.

Protocol fidelity (vs code/main.py + train.py + exp.sh):
  * data:        adapter load_urbanev_fold (exact split_cv + create_rnn_data
                 replicas), occupancy rate space, no extra features
                 (exp.sh runs add_feat='None'), adj_sym.csv (Stage 2.2-2.4
                 continuity; reference itself used adj.csv — 20 asymmetric
                 edges out of 1,495 differ).
  * optimizer:   Adam, default lr (1e-3), weight_decay=1e-5 (main.py:44).
  * batching:    bs=32, shuffled, drop_last=True (utils.py:41).
  * epochs:      20 (exp.sh EPOCH=20), no patience stop; per-epoch full-set
                 validation, best checkpoint kept and restored for test
                 (train.py:34-65 "reference early-stopping").
  * backbone loss: MSE on (B, N) single-step predictions (main.py:46) —
                 exact reference; checkpoint criterion = val MSE.
  * anchored loss: MAE + 1e-3*||sigmoid(theta)-theta_init||^2
                 + 1e-3*||softmax(W)-W_NMF||_F^2 (Stage 2.5 spec — this is
                 the documented deviation forced by the anchor formulation);
                 checkpoint criterion = val MAE (the data term).
  * seeding:     torch.manual_seed(+cuda) as utils.set_seed, plus numpy.
  * device:      cuda (reference main.py:15 pins CPU — speed-only deviation).
Validation-mode quirk (train.py:42 runs validation under net.train()) is
irrelevant here: neither model contains dropout/batch-norm.

Artifacts -> <outdir>/<model>_f{fold}_s{seed}_p{pred_len}/:
  metrics.json   mae_rate, rmse_rate, best_epoch, epochs, wall_s, val curve
  preds.npz      D_hat (n_test, N), Y, target_hours
  anchor.npz     (anchored only) theta/W/H final + init
"""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
import os
import sys
import time as wallclock

import numpy as np
import torch

sys.path.insert(0, _os.path.join(_REPO_ROOT, "src"))

from urbanev_evgru_adapter import load_urbanev_fold
from evgru_v4 import EVGRUv4Backbone, EVGRUv4Anchored

EPOCHS = 20          # exp.sh EPOCH=20
BATCH_SIZE = 32      # parse.py --bs default
WEIGHT_DECAY = 1e-5  # main.py:44
LAM_THETA = 1e-3
LAM_W = 1e-3


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_fold_tensors(fold, pred_len, seq_len, device):
    data = load_urbanev_fold(fold=fold, pred_len=pred_len, seq_len=seq_len,
                             target_var="occupancy", use_weather=False,
                             use_poi=False, adj_variant="symmetric")
    out = {"A": torch.from_numpy(data["A"]).to(device),
           "zones": data["meta"]["zone_cols"]}
    for s in ("train", "valid", "test"):
        X = data[f"{s}_X"]                                  # (n, T, N)
        Y = data[f"{s}_Y"]                                  # (n, N)
        n = len(X)
        hrs = np.asarray(data["time"][s].hour, dtype=np.int64)
        in_h = np.lib.stride_tricks.sliding_window_view(hrs, seq_len)[:n]
        tg_h = hrs[seq_len + pred_len - 1: seq_len + pred_len - 1 + n]
        assert (tg_h == np.asarray(data["target_time"][s].hour)).all()
        out[f"{s}_X"] = torch.from_numpy(
            np.ascontiguousarray(X.transpose(0, 2, 1))).to(device)  # (n, N, T)
        out[f"{s}_Y"] = torch.from_numpy(Y).to(device)
        out[f"{s}_in_h"] = torch.from_numpy(np.ascontiguousarray(in_h)).to(device)
        out[f"{s}_tg_h"] = torch.from_numpy(np.ascontiguousarray(tg_h)).to(device)
    return out


def predict(model, kind, X, in_h, tg_h, bs=512):
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            if kind == "anchored":
                outs.append(model(X[s:s + bs], in_h[s:s + bs], tg_h[s:s + bs]))
            else:
                outs.append(model(X[s:s + bs]))
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["backbone", "anchored"], required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pred_len", type=int, required=True)
    ap.add_argument("--seq_len", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir",
                    default=_os.path.join(_REPO_ROOT, "results") + "/stage_2_5/runs")
    args = ap.parse_args()

    run = f"{args.model}_f{args.fold}_s{args.seed}_p{args.pred_len}"
    rundir = os.path.join(args.outdir, run)
    os.makedirs(rundir, exist_ok=True)
    device = torch.device(args.device)

    set_seed(args.seed)
    d = load_fold_tensors(args.fold, args.pred_len, args.seq_len, device)
    A = d["A"]

    if args.model == "backbone":
        model = EVGRUv4Backbone(seq=args.seq_len, adj_dense=A.cpu(), n_fea=1,
                                node=275, gcn_out=32, gcn_layers=1,
                                gru_hidden_dim=32, gru_layers=1).to(device)
    else:
        model = EVGRUv4Anchored(seq=args.seq_len, adj_dense=A.cpu(), n_fea=1,
                                node=275, gcn_out=32, gcn_layers=1,
                                gru_hidden_dim=32, gru_layers=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optim = torch.optim.Adam(model.parameters(), weight_decay=WEIGHT_DECAY)
    mse = torch.nn.MSELoss()

    n_train = len(d["train_X"])
    n_batches = n_train // BATCH_SIZE                       # drop_last=True
    best_val, best_epoch, best_state = float("inf"), -1, None
    val_curve = []
    t0 = wallclock.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for b in range(n_batches):
            idx = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
            optim.zero_grad()
            if args.model == "anchored":
                loss, _, _, _ = model.loss(d["train_X"][idx],
                                           d["train_in_h"][idx],
                                           d["train_tg_h"][idx],
                                           d["train_Y"][idx],
                                           LAM_THETA, LAM_W)
            else:
                loss = mse(model(d["train_X"][idx]), d["train_Y"][idx])
            loss.backward()
            optim.step()

        model.eval()
        v_pred = predict(model, args.model, d["valid_X"],
                         d.get("valid_in_h"), d.get("valid_tg_h"))
        if args.model == "anchored":
            val = torch.mean(torch.abs(v_pred - d["valid_Y"])).item()
        else:
            val = mse(v_pred, d["valid_Y"]).item()
        val_curve.append(val)
        if val < best_val:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())

    wall = wallclock.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    t_pred = predict(model, args.model, d["test_X"],
                     d.get("test_in_h"), d.get("test_tg_h"))
    err = (t_pred - d["test_Y"]).cpu().numpy()
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))

    np.savez(os.path.join(rundir, "preds.npz"),
             D_hat=t_pred.cpu().numpy(), Y=d["test_Y"].cpu().numpy(),
             target_hours=d["test_tg_h"].cpu().numpy())
    if args.model == "anchored":
        np.savez(os.path.join(rundir, "anchor.npz"),
                 theta_final=model.theta().detach().cpu().numpy(),
                 W_final=model.W().detach().cpu().numpy(),
                 H_final=model.H().detach().cpu().numpy(),
                 theta_init=model.theta_init.cpu().numpy(),
                 W_nmf=model.W_nmf.cpu().numpy(),
                 B_final=model.base().detach().cpu().numpy())
    metrics = {"model": args.model, "fold": args.fold, "seed": args.seed,
               "pred_len": args.pred_len, "mae_rate": mae, "rmse_rate": rmse,
               "best_epoch": best_epoch, "epochs": EPOCHS, "wall_s": wall,
               "n_params": n_params, "n_train": n_train,
               "n_test": len(d["test_X"]), "best_val": best_val,
               "val_curve": val_curve}
    with open(os.path.join(rundir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{run}] params {n_params:,} | best epoch {best_epoch}/{EPOCHS} "
          f"| test MAE {mae:.6f} RMSE {rmse:.6f} | {wall:.0f}s")


if __name__ == "__main__":
    main()

