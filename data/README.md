# Dataset

This work uses the DiDi GAIA Open Dataset (Chengdu trajectory data, 2020). Per DiDi terms of use, the raw dataset is not redistributed.

Apply at https://outreach.didichuxing.com/research/opendata/, then place files under `data/chengdu/` and run `python scripts/preprocess.py`.

Processed shape: N=524 nodes, T=4320 hourly timesteps, Pearson Top-K=10 graph.
