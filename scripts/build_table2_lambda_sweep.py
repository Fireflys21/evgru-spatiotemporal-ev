"""Build Table II from lambda-sweep results."""
import json, numpy as np
from pathlib import Path

RESULTS = Path("results")
SEEDS = [42, 123, 456]
LAMS = ["0.0", "0.001", "0.01", "0.1", "1.0"]
LAM_DISP = ["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"]

def load(lam, seed):
    return json.load(open(RESULTS / f"results_seed{seed}_lam{lam}.json"))

rows = []
for lam, disp in zip(LAMS, LAM_DISP):
    means = [load(lam, s)["theta_mean"] for s in SEEDS]
    stds  = [load(lam, s)["theta_std"]  for s in SEEDS]
    rows.append((disp, np.mean(means), np.mean(stds)))

with open(RESULTS / "table2.tex", "w") as f:
    f.write(r"\begin{table}[t]\centering" "\n")
    f.write(r"\caption{Effect of $\lambda$ on Learned $\hat{\bm{\theta}}$ Statistics}" "\n")
    f.write(r"\label{tab:lambda_sweep}\begin{tabular}{lcc}\toprule" "\n")
    f.write(r"$\lambda$ & $\bar{\hat\theta}$ & $\mathrm{std}(\hat{\bm{\theta}})$ \\\midrule" "\n")
    for d, m, s in rows:
        f.write(f"{d} & {m:.4f} & {s:.4f} \\\\\n")
    f.write(r"\bottomrule\end{tabular}\end{table}" "\n")
print("Wrote results/table2.tex")
