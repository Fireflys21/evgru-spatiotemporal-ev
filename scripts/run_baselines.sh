#!/usr/bin/env bash
set -euo pipefail
# Adjust paths to match your baselines scripts
bash src/baselines/run_baselines.sh
bash src/baselines_gnn/run_gnn_baselines.sh
for SEED in 42 123 456; do
  for LAM in 0.0 0.001 0.01 0.1 1.0; do
    [ -f "results/horizons/horizons_seed${SEED}_lam${LAM}.json" ] && continue
    python src/eval_multihorizon.py \
      --ckpt results/checkpoints/seed${SEED}_lam${LAM}.pt \
      --horizons 1 6 12 24 --outdir results/horizons/
  done
done
