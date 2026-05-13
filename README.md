# EVGRU: Spatiotemporal Forecasting of EV Charging Demand

Reference implementation for the paper *"Spatiotemporal Forecasting of Electric Vehicle Charging Demand from Urban Traffic Flows via Graph Neural Networks"* (IEEE Transactions on Smart Grid, 2026).

EVGRU recovers a per-node EV charging penetration parameter from urban traffic flow via a demand-space loss reformulation, a learnable per-node vector $\hat{\theta}$, and a soft-prior regulariser. On the 180-day DiDi Chengdu dataset, EVGRU attains the best one-step accuracy on every metric against seven baselines (HA, Persistence, Linear AR, MLP, RF, STGCN, DCRNN), and identifies a reproducible per-node penetration centred at $\bar{\hat\theta} = 0.219$.

## Quick start
## Data
Uses the DiDi GAIA Open Dataset (Chengdu trajectory data, 2020). Request access at https://outreach.didichuxing.com/research/opendata/.  Not redistributed here.

## Reproducing the paper

| Result | Command |
|---|---|
| Figure 2 (lambda-sensitivity) | `bash scripts/run_lambda_sweep.sh && python figures/make_fig2_lambda_v2.py` |
| Figure 3 (theta distribution) | `bash scripts/run_full.sh && python figures/make_fig3_theta_v2.py` |
| Figure 4 (baselines) | `bash scripts/run_baselines.sh && python figures/make_fig5_baselines_v2.py` |
| Table II | `python scripts/build_table2_lambda_sweep.py` |

All scripts default to seeds {42, 123, 456}. Single-run wall-clock is approximately 66 s on an RTX 4090.

## Citation
```bibtex
@article{williams2026evgru,
  title={Spatiotemporal Forecasting of Electric Vehicle Charging Demand from Urban Traffic Flows via Graph Neural Networks},
  author={Williams, Akinwumi Akinsola and Zhang, Yanru},
  journal={IEEE Transactions on Smart Grid},
  year={2026},
  note={Submitted}
}
```

## License
Apache 2.0 — see `LICENSE`.

## Contact
Akinwumi Akinsola Williams | Intelligame Lab, UESTC
