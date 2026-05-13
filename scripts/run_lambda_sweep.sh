#!/usr/bin/env bash
set -euo pipefail
for SEED in 42 123 456; do
  for LAM in 0.0 0.001 0.01 0.1 1.0; do
    [ -f "results/results_seed${SEED}_lam${LAM}.json" ] && continue
    python src/train_main.py --seed ${SEED} --lam ${LAM} --outdir results/
  done
done
