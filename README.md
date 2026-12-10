# EVGRU: Adaptive Archetype-Anchored Spatiotemporal Forecasting of Urban EV Charging Demand

Official code and verified experimental summaries for **"EVGRU: Adaptive Archetype-Anchored Spatiotemporal Forecasting of Urban Electric Vehicle Charging Demand"** (submitted to *IEEE Transactions on Smart Grid*).

## Overview

This repository provides the strictly leakage-free, dual-target evaluation on the **UrbanEV** benchmark (275 Shenzhen traffic zones, 4,344 consecutive hours, 311.65 GWh of measured charging energy):

- **Stage 1 (Anchor Lane):** Strictly per-fold periodic shape identification ($K=2$ NMF archetypes or per-zone 48 h weekday/weekend profiles) coupled with a closed-form, differentiable **Ridge-MAP window-adaptive level estimator** $\hat{\alpha}_{n,t}$ with learnable per-zone Bayesian shrinkage $\kappa_n$.
- **Stage 2 (Residual Lane):** Parallel graph-recurrent forecaster (`Conv2d -> {Per-zone GRU || 1-layer GCN || Direct skip} -> Linear`, 93.5k parameters with `Adapt-48`), plus backbone-agnostic transfer to official `GCN-LSTM` and `TimeXer`.

## Repository Structure

```text
evgru-spatiotemporal-ev/
├── src/
│   ├── urbanev_evgru_adapter.py   # Chronological 6-fold splits & symmetric adjacency loader
│   ├── evgru_v3_4_full.py         # Validated NMF/theta inverse-link loaders
│   ├── evgru_v4.py                # Parallel Conv2d -> {GRU || GCN || skip} backbone
│   ├── train_stage_2_5.py         # Shared training constants, seeding & fold loader
│   └── stage3_models.py           # Leakage-free per-fold anchors, ToD/DoW, Ridge-MAP module
├── scripts/
│   ├── run_stage3_ckpt1.py        # Closed-form (R=0), static vs. adaptive & ToD/DoW ablations
│   ├── run_stage3_ckpt2.py        # Fair MAE baseline retraining & backbone-agnostic transfer
│   ├── verify_stage3_math.py      # 10-seed NMF stability, dual R^2 decomposition & kappa_n audit
│   └── make_paper_figs_v2.py      # Publication figure generator (Figs. 2-5)
├── results/
│   ├── table2_structure_r2.csv           # Rank-K global CV & per-zone centered R^2
│   ├── table3_dual_target_benchmark.csv  # Fair MAE multi-horizon occupancy & kWh benchmark
│   └── table4_occupancy_ablation.csv     # Complete ablation, majority/minority & paired tests
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Dataset Setup (UrbanEV, CC0 1.0)

1. Download the open **UrbanEV** benchmark (CC0 1.0 public-domain dedication, Li et al., *Scientific Data* 12:523, 2025) from [IntelligentSystemsLab/UrbanEV](https://github.com/IntelligentSystemsLab/UrbanEV) or Dryad.
2. Place `data/`, `code/`, and `code-transformer/` inside this repository root (or export `URBANEV_ROOT=/path/to/urbanev`).

## Reproducing Paper Results

```bash
pip install -r requirements.txt

# 1) Closed-form baselines, static vs. adaptive ablations, and explicit ToD/DoW competitor
python scripts/run_stage3_ckpt1.py --mode sweep --target occupancy
python scripts/run_stage3_ckpt1.py --mode sweep --target volume

# 2) Fair same-loss MAE baseline retraining & backbone-agnostic attachment (LSTM, GCN-LSTM, TimesNet, TimeXer)
python scripts/run_stage3_ckpt2.py --mode sweep --target occupancy
python scripts/run_stage3_ckpt2.py --mode sweep --target volume

# 3) 10-seed NMF random-init stability, dual R^2 decomposition, and learned kappa_n audit
python scripts/verify_stage3_math.py

# 4) Publication figures (Figs. 2-5)
python scripts/make_paper_figs_v2.py
```

## Headline Results (6-Fold Avg., Uniform MAE Training, 1,836 Runs)

| Model | Params | Occ. 12 h MAE / RMSE | Energy (kWh) 3 h MAE | Energy (kWh) 6 h MAE | Energy (kWh) 12 h MAE / RMSE |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Last observation ($R \equiv 0$) | 0 | 0.0998 / 0.1544 | 102.3 | 127.2 | 157.8 / 647.2 |
| Ridge-MAP 48 h ($R \equiv 0$) | 0 | 0.0575 / 0.0866 | 60.3 | 64.2 | 61.4 / 228.6 |
| EVGRU backbone | 79.8k | 0.0662 / 0.0971 | 83.6 | 95.4 | 90.9 / 354.6 |
| EVGRU + ToD/DoW | 89.2k | 0.0613 / 0.0908 | 72.3 | 85.0 | 84.2 / 331.4 |
| TimesNet | 4.76M | 0.0570 / 0.0915 | 77.3 | 84.1 | 77.1 / 307.3 |
| TimeXer | 8.57M | **0.0532** / 0.0871 | 67.5 | 73.6 | 67.7 / 268.7 |
| **EVGRU + Adapt-48** | **93.5k** | 0.0561 / 0.0850 | 57.0 | **63.2** | 61.3 / 228.1 |
| **GCN-LSTM + Adapt-48** | **94.6k** | 0.0557 / **0.0843** | 57.1 | 63.5 | **60.6 / 224.7** |
| **TimeXer + Adapt-48** | 8.59M | 0.0567 / 0.0858 | **56.7** | 64.1 | 61.8 / 227.6 |

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
