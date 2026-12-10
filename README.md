# EVGRU: Adaptive Periodic-Anchored Spatiotemporal Forecasting of Urban EV Charging Demand

Official code and verified per-fold/per-seed result tables for **"EVGRU: Adaptive Periodic-Anchored Spatiotemporal Forecasting of Urban Electric Vehicle Charging Demand"** (submitted to *IEEE Transactions on Smart Grid*).

## Overview

This repository provides the dual-target evaluation on the **UrbanEV** benchmark (275 Shenzhen traffic zones, 4,344 consecutive hours, 311.65 GWh of measured charging energy):

- **Stage 1 (Anchor Lane):** Strictly per-fold periodic shape identification ($K=2$ NMF archetypes through per-zone 48 h weekday/weekend profiles) coupled with a closed-form, almost-everywhere differentiable **Ridge-MAP window-adaptive level estimator** $\hat{\alpha}_{n,t}$ with learnable per-zone shrinkage $\kappa_n$.
- **Stage 2 (Residual Lane):** Parallel graph-recurrent forecaster (`Conv2d -> {Per-zone GRU || 1-layer GCN || Direct skip} -> Linear`, 93.5k parameters with `Adapt-48`), plus backbone-agnostic transfer to official `GCN-LSTM` and `TimeXer`.

## Repository Structure

```text
evgru-spatiotemporal-ev/
├── src/
│   ├── urbanev_evgru_adapter.py     # Chronological 6-fold splits & symmetric adjacency loader
│   ├── evgru_v3_4_full.py           # Validated NMF/theta inverse-link loaders
│   ├── evgru_v4.py                  # Parallel Conv2d -> {GRU || GCN || skip} backbone
│   ├── train_stage_2_5.py           # Shared training constants, seeding & fold loader
│   └── stage3_models.py             # Per-fold anchors, ToD/DoW, Ridge-MAP module
├── scripts/
│   ├── run_stage3_ckpt1.py          # Closed-form (R=0), static vs. adaptive & ToD/DoW ablations
│   ├── run_stage3_ckpt2.py          # Uniform MAE baseline retraining & backbone transfer
│   ├── verify_stage3_math.py        # 10-seed NMF stability, dual R^2 decomposition & kappa_n audit
│   └── make_paper_figs_v2.py        # Publication figure generator (Figs. 2-5)
├── results/
│   ├── table2_structure_r2.csv           # Rank-K global CV & per-zone centered R^2
│   ├── table3_dual_target_benchmark.csv  # Multi-horizon occupancy & kWh benchmark
│   ├── table4_occupancy_ablation.csv     # Complete ablation, majority/minority & paired tests
│   └── optionB/                          # Complete per-fold/per-seed CSVs, controls & TSG grid diagnostics
│       ├── all_optionB_runs.csv          # All 600 Option B+ GPU run logs & val curves
│       ├── classical_perfold.csv         # Static 48 h, Ridge-MAP, Seasonal Naive 24/168, GBDT
│       ├── tsg_grid_diagnostics_kwh.csv  # WAPE, non-hub, 10-feeder cluster, peak MW, tariff cliff
│       ├── dm_bootstrap_winrates_kwh.csv # Per-zone win rates, Diebold-Mariano & block bootstrap
│       ├── sensitivity_summary.csv       # Sensitivity to kappa_init, lambda, lookback w
│       ├── val_curves_summary.csv        # Epoch-by-epoch validation convergence curves
│       ├── fold_level_shifts.csv         # Per-fold occupancy vs. kWh non-stationary shifts
│       ├── monthly_levels.csv            # Sep 2022 - Feb 2023 citywide MW trajectory
│       ├── norm_exceedance.csv           # Per-fold train-max exceedance audit
│       └── fisher_2x2.csv                # Exact 2x2 held-out peak-hour persistence tables
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Dataset Setup (UrbanEV, CC0 1.0)

1. Download the open **UrbanEV** benchmark (CC0 1.0 public-domain dedication, Li et al., *Scientific Data* 12:523, 2025) from [IntelligentSystemsLab/UrbanEV](https://github.com/IntelligentSystemsLab/UrbanEV) or Dryad.
2. Place `data/`, `code/`, and `code-transformer/` inside this repository root (or export `URBANEV_ROOT=/path/to/urbanev`).

## Headline Results (6-Fold Avg., Standard 12 h Protocol, Uniform MAE Training)

| Model | Params | Occ. 12 h MAE / RMSE | kWh 3 h MAE | kWh 6 h MAE | kWh 12 h MAE / RMSE | 12 h Peak MW | 10-Feeder WAPE |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| EVGRU backbone | 79.8k | 0.0662 / 0.0971 | 83.6 | 95.4 | 90.9 / 354.6 | 15.25 | 25.57% |
| EVGRU + RevIN ($S{\equiv}1$) | 79.8k | 0.0595 / 0.0909 | 76.5 | 87.6 | 82.9 / 332.6 | 18.14 | 20.47% |
| TimeXer (`use_norm=0`) | 8.57M | 0.0645 / 0.0955 | 90.1 | 101.9 | 83.3 / 327.9 | 15.63 | 21.70% |
| TimeXer (`use_norm=1`) | 8.57M | **0.0532** / 0.0871 | 67.5 | 73.6 | 67.7 / 268.7 | 9.71 | 16.30% |
| **EVGRU + Adapt-48** | **93.5k** | 0.0561 / 0.0850 | 57.0 | **63.2** | 61.3 / 228.1 | 6.18 | 13.72% |
| **GCN-LSTM + Adapt-48** | **94.6k** | 0.0557 / **0.0843** | 57.1 | 63.5 | **60.6 / 224.7** | **5.93** | **13.70%** |
| **TimeXer + Adapt-48** | 8.59M | 0.0567 / 0.0858 | **56.7** | 64.1 | 61.8 / 227.6 | 6.10 | 13.97% |

Extended-lookback references (`Seasonal Naive 24 h / 168 h`, `GBDT 168 h lags`, and `EVGRU+Adapt-48 w=24 h`) plus all per-fold/per-seed CSVs are provided under `results/optionB/`.

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
