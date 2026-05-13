"""MAE, RMSE, R^2, MAPE matching the paper's evaluation protocol."""
import numpy as np


def mae(y_pred, y_true):
    return float(np.mean(np.abs(y_pred - y_true)))


def rmse(y_pred, y_true):
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def r2(y_pred, y_true):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float("nan") if ss_tot == 0 else float(1 - ss_res / ss_tot)


def mape(y_pred, y_true, eps=0.01):
    mask = np.abs(y_true) > eps
    n_excluded = int((~mask).sum())
    if mask.sum() == 0:
        return float("nan"), n_excluded
    pct = 100.0 * np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask]))
    return float(pct), n_excluded


def evaluate_all(y_pred, y_true):
    mape_val, n_excluded = mape(y_pred, y_true)
    return {"MAE": mae(y_pred, y_true), "RMSE": rmse(y_pred, y_true),
            "R2": r2(y_pred, y_true), "MAPE": mape_val,
            "n_mape_excluded": n_excluded}
