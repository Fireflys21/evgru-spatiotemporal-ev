#!/usr/bin/env bash
set -euo pipefail
for SEED in 42 123 456; do
  for LAM in 0.0 0.1; do
    [ -f "results/full_seed${SEED}_lam${LAM}.json" ] && continue
    python src/train_main.py --seed ${SEED} --lam ${LAM} \
      --save-theta-vec --save-theta-history \
      --outdir results/ --prefix full
  done
done
