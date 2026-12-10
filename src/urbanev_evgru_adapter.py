"""
urbanev_evgru_adapter.py — Data adapter: UrbanEV (Shenzhen) -> EVGRU v3.3.

Bridges two codebases WITHOUT modifying either:
  * UrbanEV reference code:  /root/projects/urbanev/code/   (utils.py split_cv / create_rnn_data)
  * EVGRU v3.3:              /root/evgru/src/               (evgru_model.EVGRULearnable)

The adapter replicates UrbanEV's expanding-window cross-validation EXACTLY
(utils.py:191-238 `split_cv`, with main.py:9 ratios 0.8/0.1/0.1) and UrbanEV's
window construction EXACTLY (utils.py:160-166 `create_rnn_data`), then emits
tensors in EVGRU's dtype/shape convention (float32; X:(B,T,N), Y:(B,N);
adjacency normalised D^-1/2 A D^-1/2 as in utils_evgru.normalise_adj).

Fidelity notes (verified against the reference sources, not inferred):
  * split_cv:    fold_time = (# timestamps whose month is in the first `fold`
                 unique months, in order of appearance: Sep22..Feb23);
                 train = [0 : int(0.8*fold_time)),
                 valid = [train_end : int(train_end + 0.1*fold_time)),
                 test  = [valid_end : fold_time).  Splits are contiguous,
                 windows are built INSIDE each split (no cross-boundary
                 context — unlike EVGRU's own loaders, which prepend
                 LOOKBACK rows of context to val/test; see INTEGRATION.md).
  * create_rnn_data: for i in range(L - seq_len - pred_len):
                 X[i] = data[i : i+seq_len], Y[i] = data[i+seq_len+pred_len-1].
                 NOTE the reference loop yields L - seq_len - pred_len samples,
                 one FEWER than the standard L - seq_len - pred_len + 1: the
                 last constructible window is dropped. Replicated verbatim.
  * Occupancy normalisation: raw occupied-charger count / per-zone
                 charge_count (utils.py:77-80; charge_count summed from
                 inf.csv grouped by TAZID). Deterministic — no leakage.
  * duration/volume targets: StandardScaler fit on the TRAIN slice only
                 (mirrors split_cv's behaviour for feat != 'occ').
  * Weather:     weather_central.csv ONLY (Futian/central station, the one
                 the reference pipeline itself loads at utils.py:87 — the
                 airport file is the secondary station near Bao'an; we follow
                 the reference code and treat central as primary).
                 6 columns (T, P0, P, U, nRAIN, Td), MinMax-scaled with the
                 scaler FIT ON THE TRAINING ROWS OF THE CURRENT FOLD ONLY,
                 then transform applied to the full series (no leakage:
                 valid/test rows never influence the fit).
  * Adjacency:   defaults to data/adj_sym.csv (A v A^T of the original;
                 1,495 edges incl. 275 self-loops, exactly symmetric).
                 adj_variant='original' loads data/adj.csv (20 asymmetric
                 edges) for ablation against the published matrix.
  * POI:         poi.csv has NO zone identifier (only primary_types, lon,
                 lat). Zones' polygon geometry is not shipped, so each POI is
                 assigned to the zone with the NEAREST STATION-CENTROID
                 (mean station lon/lat per TAZID from inf.csv) — an
                 approximation, flagged in INTEGRATION.md open questions.
                 Result: per-zone counts for the 3 categories
                 (business_residential, food_beverage, lifestyle), max-scaled
                 to [0,1] per category. POI is STATIC: broadcasting it to
                 (T, N, 3) adds spatial discrimination only, no temporal
                 signal.

Feature layout of X when extra features are enabled:
    channel 0                : target variable (occupancy rate by default)
    channels 1..6            : weather (T, P0, P, U, nRAIN, Td), if use_weather
    last 3 channels          : POI (business_residential, food_beverage,
                               lifestyle), if use_poi
With use_weather=False and use_poi=False, X stays 3-D (B, T, N) — the shape
EVGRU v3.3's forward_traffic consumes natively.
"""
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _os.environ.get("URBANEV_ROOT", str(_Path(__file__).resolve().parents[1]))

import os
import numpy as np
import pandas as pd

URBANEV_DATA = _os.path.join(_REPO_ROOT, "data")

TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1   # main.py:9
TOTAL_FOLD = 6                                        # parse.py:12

WEATHER_COLS = ["T", "P0", "P", "U", "nRAIN", "Td"]   # weather_header.txt order
POI_CATEGORIES = {                                    # poi.csv 'primary_types'
    "business and residential": "business_residential",
    "food and beverage services": "food_beverage",
    "lifestyle services": "lifestyle",
}


class MinMaxScalerNP:
    """Minimal min-max scaler (fit on train only), invertible, numpy-only."""

    def __init__(self):
        self.min_ = None
        self.range_ = None

    def fit(self, x: np.ndarray):
        self.min_ = x.min(axis=0)
        self.range_ = x.max(axis=0) - self.min_
        self.range_[self.range_ == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.min_) / self.range_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.range_ + self.min_


class StandardScalerNP:
    """Minimal standard scaler (fit on train only), invertible, numpy-only."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x: np.ndarray):
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std_ + self.mean_


class ChargeCountScaler:
    """Per-zone occupancy normalisation (utils.py:77-80): rate = count / charge_count.

    Deterministic (uses static infrastructure counts), hence leakage-free by
    construction. Invertible for evaluation in raw occupied-charger counts.
    """

    def __init__(self, charge_count: np.ndarray):
        self.charge_count = charge_count.astype(np.float32)  # (N,)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x / self.charge_count

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.charge_count


class TrainMaxScaler:
    """Per-zone scale-only normalisation: x_norm = x / train_max (Stage 2.7).

    train_max[n] = max over the CURRENT FOLD'S TRAINING ROWS ONLY of zone n's
    raw series (e.g. hourly kWh). Valid/test rows never influence the fit.

    Why not min-max: min-max subtracts each zone's training minimum, which is
    nonzero for 87-171 zones (fold-dependent) of the energy target. That
    shifts the daily profile by a per-zone constant and changes the diurnal
    shape that the archetype (NMF) analysis decomposes. Dividing by the
    train-max instead
      * preserves zero (0 kWh -> 0) and non-negativity, and
      * preserves the diurnal SHAPE exactly (a pure per-zone rescaling, so
        ratios between hours, and hence archetype structure, are unchanged).
    Training values lie in [0, 1]; valid/test values MAY EXCEED 1 when a zone
    exceeds its training peak. They are deliberately NOT clipped.

    Inversion to physical units: x = x_norm * train_max (exact).
    A zone whose training max is 0 would be undefined; such zones raise.
    """

    def __init__(self):
        self.train_max = None

    def fit(self, x: np.ndarray):
        self.train_max = x.max(axis=0).astype(np.float32)   # (N,)
        bad = np.flatnonzero(self.train_max <= 0)
        if bad.size:
            raise ValueError(f"TrainMaxScaler: {bad.size} zone(s) have "
                             f"train_max <= 0 (cols {bad[:10].tolist()}...)")
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return x / self.train_max

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.train_max


def split_cv_boundaries(time: pd.DatetimeIndex, fold: int,
                        total_fold: int = TOTAL_FOLD):
    """Exact replica of utils.py:196-205 (split_cv boundary computation)."""
    month_list = list(time.month.unique())          # order of appearance
    assert total_fold == len(month_list), \
        f"total_fold={total_fold} != #unique months={len(month_list)}"
    fold_time = int(time.month.isin(month_list[0:fold]).sum())   # utils.py:199
    train_end = int(fold_time * TRAIN_RATIO)                     # utils.py:201
    valid_end = int(train_end + fold_time * VAL_RATIO)           # utils.py:203
    test_end = fold_time                                         # utils.py:205
    return train_end, valid_end, test_end


def create_rnn_windows(data: np.ndarray, seq_len: int, pred_len: int):
    """Exact replica of utils.py:160-166 (create_rnn_data), incl. the
    reference's off-by-one: range(L - seq_len - pred_len) drops the last
    constructible window, yielding L - seq_len - pred_len samples."""
    x, y = [], []
    for i in range(len(data) - seq_len - pred_len):              # utils.py:163
        x.append(data[i:i + seq_len])                            # utils.py:164
        y.append(data[i + seq_len + pred_len - 1])               # utils.py:165
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)


def normalise_adj(adj: np.ndarray) -> np.ndarray:
    """Replica of utils_evgru.normalise_adj (EVGRU v3.3): D^-1/2 A D^-1/2
    with zero-degree guard. Replicated here so the adapter stays standalone."""
    deg = adj.sum(1)
    d_inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    d_inv_sqrt[nz] = deg[nz] ** -0.5
    D = np.diag(d_inv_sqrt)
    return (D @ adj @ D).astype(np.float32)


def _load_zone_charge_counts(zone_cols) -> pd.Series:
    """charge_count per TAZID, summed over stations (inf.csv), aligned to the
    occupancy column order."""
    inf = pd.read_csv(f"{URBANEV_DATA}/inf.csv", header=0)
    cc = inf.groupby("TAZID")["charge_count"].sum()
    cc.index = cc.index.astype(str)
    cc = cc.reindex(zone_cols)
    assert not cc.isna().any(), "TAZID mismatch between occupancy.csv and inf.csv"
    return cc


def _aggregate_poi(zone_cols) -> np.ndarray:
    """Per-zone POI counts (N, 3) by nearest station-centroid assignment,
    max-scaled to [0,1] per category. See module docstring for the caveat."""
    inf = pd.read_csv(f"{URBANEV_DATA}/inf.csv", header=0)
    cent = inf.groupby("TAZID")[["longitude", "latitude"]].mean()
    cent.index = cent.index.astype(str)
    cent = cent.reindex(zone_cols)                       # (N, 2), zone order
    cxy = cent.to_numpy(dtype=np.float64)

    poi = pd.read_csv(f"{URBANEV_DATA}/poi.csv", header=0)
    pxy = poi[["longitude", "latitude"]].to_numpy(dtype=np.float64)
    cat_codes = poi["primary_types"].map(
        {k: i for i, k in enumerate(POI_CATEGORIES)}).to_numpy()

    N = len(zone_cols)
    counts = np.zeros((N, len(POI_CATEGORIES)), dtype=np.float64)
    chunk = 100_000
    for s in range(0, len(pxy), chunk):
        e = min(s + chunk, len(pxy))
        # squared euclidean in degree space — fine for nearest-of within a city
        d2 = ((pxy[s:e, None, :] - cxy[None, :, :]) ** 2).sum(-1)   # (c, N)
        nearest = d2.argmin(axis=1)
        for ci in range(len(POI_CATEGORIES)):
            np.add.at(counts[:, ci], nearest[cat_codes[s:e] == ci], 1)

    counts /= counts.max(axis=0, keepdims=True)          # max-scale per category
    return counts.astype(np.float32)                     # (N, 3)


def load_urbanev_fold(fold: int,
                      pred_len: int,
                      seq_len: int = 12,
                      target_var: str = "occupancy",
                      use_weather: bool = True,
                      use_poi: bool = False,
                      adj_variant: str = "symmetric",
                      norm: str = None) -> dict:
    """Load one UrbanEV expanding-window CV fold in EVGRU's tensor convention.

    Args:
        fold:        1..6, as swept by UrbanEV's exp.sh (Sep / Sep-Oct / ... / Sep-Feb).
        pred_len:    direct forecast horizon in hours (UrbanEV sweeps 3/6/9/12).
                     Y is the SINGLE timestep at t + seq_len + pred_len - 1
                     (UrbanEV's direct convention — NOT EVGRU's recursive rollout).
        seq_len:     input window length (both codebases default to 12).
        target_var:  'occupancy' (rate = count / charge_count), or
                     'duration' / 'volume' (StandardScaler fit on train only).
        use_weather: append the 6 weather_central.csv channels (min-max,
                     train-fit). Makes X 4-D — EVGRU v3.3 cannot consume this
                     natively (its GCN input width is hard-coded to 1).
        use_poi:     append 3 static per-zone POI channels (see docstring).
        adj_variant: 'symmetric' (adj_sym.csv, default) or 'original' (adj.csv).
        norm:        None (default) keeps the original target normalisation
                     above, unchanged. 'train_max' (duration/volume only;
                     added Stage 2.7) uses TrainMaxScaler: x / per-zone max
                     over this fold's training rows; invert with
                     scalers['target'].inverse_transform (pred * train_max).

    Returns dict with:
        train_X/valid_X/test_X : float32 (n, seq_len, N) or (n, seq_len, N, F)
        train_Y/valid_Y/test_Y : float32 (n, N) — target variable only
        A        : raw adjacency (N, N) float32
        A_norm   : D^-1/2 A D^-1/2 (EVGRU's normalise_adj convention)
        scalers  : {'target': ..., 'weather': ... or None}
        time     : {'train','valid','test'}: pd.DatetimeIndex of each slice
        target_time : same keys: DatetimeIndex of each split's Y timestamps
        meta     : zone order, boundaries, settings
    """
    assert 1 <= fold <= TOTAL_FOLD, f"fold must be 1..{TOTAL_FOLD}, got {fold}"
    assert adj_variant in ("symmetric", "original"), adj_variant
    assert target_var in ("occupancy", "duration", "volume"), target_var
    assert norm in (None, "train_max"), norm
    assert not (norm == "train_max" and target_var == "occupancy"), \
        "norm='train_max' is for duration/volume; occupancy uses charge_count"

    # ---- target series ------------------------------------------------------
    target_file = {"occupancy": "occupancy.csv", "duration": "duration.csv",
                   "volume": "volume.csv"}[target_var]
    df = pd.read_csv(f"{URBANEV_DATA}/{target_file}", header=0, index_col=0)
    time = pd.to_datetime(df.index)
    zone_cols = list(df.columns)
    N = len(zone_cols)
    raw = df.to_numpy(dtype=np.float32)                  # (T, N)

    # ---- split boundaries (exact split_cv replica) ---------------------------
    train_end, valid_end, test_end = split_cv_boundaries(time, fold)

    # ---- target normalisation (train-only where the scaler is data-driven) ---
    if target_var == "occupancy":
        cc = _load_zone_charge_counts(zone_cols)
        target_scaler = ChargeCountScaler(cc.to_numpy())
        sig = target_scaler.transform(raw)               # deterministic
    elif norm == "train_max":                            # Stage 2.7, opt-in
        target_scaler = TrainMaxScaler().fit(raw[:train_end])
        sig = target_scaler.transform(raw).astype(np.float32)
    else:
        target_scaler = StandardScalerNP().fit(raw[:train_end])
        sig = target_scaler.transform(raw).astype(np.float32)

    # ---- optional feature channels -------------------------------------------
    feats = [sig[:, :, None]]                            # (T, N, 1), channel 0
    weather_scaler = None
    if use_weather:
        w = pd.read_csv(f"{URBANEV_DATA}/weather_central.csv",
                        header=0, index_col="time")
        w = w.to_numpy(dtype=np.float32)                 # (T, 6)
        assert w.shape[0] == raw.shape[0], "weather/target length mismatch"
        weather_scaler = MinMaxScalerNP().fit(w[:train_end])   # train rows only
        w = weather_scaler.transform(w).astype(np.float32)
        feats.append(np.repeat(w[:, None, :], N, axis=1))      # (T, N, 6)
    if use_poi:
        poi = _aggregate_poi(zone_cols)                  # (N, 3) static
        feats.append(np.broadcast_to(poi[None, :, :],
                                     (raw.shape[0], N, 3)).copy())

    multivariate = len(feats) > 1
    X_full = np.concatenate(feats, axis=2) if multivariate else sig  # (T,N,F) | (T,N)

    # ---- per-split windowing (exact create_rnn_data replica, no cross-split
    #      context — matches UrbanEV; differs from EVGRU's own loaders) --------
    out = {"scalers": {"target": target_scaler, "weather": weather_scaler}}
    slices = {"train": slice(0, train_end),
              "valid": slice(train_end, valid_end),
              "test": slice(valid_end, test_end)}
    out["time"], out["target_time"] = {}, {}
    for name, sl in slices.items():
        X, _ = create_rnn_windows(X_full[sl], seq_len, pred_len)
        _, Y = create_rnn_windows(sig[sl], seq_len, pred_len)   # Y = target only
        out[f"{name}_X"], out[f"{name}_Y"] = X, Y
        t = time[sl]
        out["time"][name] = t
        out["target_time"][name] = t[seq_len + pred_len - 1:
                                     seq_len + pred_len - 1 + len(Y)]

    # ---- adjacency ------------------------------------------------------------
    adj_file = "adj_sym.csv" if adj_variant == "symmetric" else "adj.csv"
    A = pd.read_csv(f"{URBANEV_DATA}/{adj_file}", header=0).to_numpy(np.float32)
    assert A.shape == (N, N), f"adjacency shape {A.shape} != ({N},{N})"
    out["A"] = A
    out["A_norm"] = normalise_adj(A)

    out["meta"] = {
        "fold": fold, "seq_len": seq_len, "pred_len": pred_len,
        "target_var": target_var, "adj_variant": adj_variant, "norm": norm,
        "use_weather": use_weather, "use_poi": use_poi,
        "n_zones": N, "zone_cols": zone_cols,
        "boundaries": {"train_end": train_end, "valid_end": valid_end,
                       "test_end": test_end},
        "feature_dim": X_full.shape[2] if multivariate else 1,
        "windowing_note": ("n_samples per split = L - seq_len - pred_len "
                           "(reference create_rnn_data drops the final window)"),
    }
    return out

