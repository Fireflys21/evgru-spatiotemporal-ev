#!/usr/bin/env bash
set -euo pipefail
mkdir -p results results/horizons results/baselines
bash scripts/run_lambda_sweep.sh
bash scripts/run_full.sh
bash scripts/run_baselines.sh
python figures/make_fig2_lambda_v2.py
python figures/make_fig3_theta_v2.py
python figures/make_fig5_baselines_v2.py
python scripts/build_table2_lambda_sweep.py
echo "Reproduction complete."
