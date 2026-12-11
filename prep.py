"""Shared feature preparation for model.py and model_selection.py.

Reads features.csv (from features.py) and returns the frame plus two feature sets per stream:
  BASE - per-snapshot features only
  FULL - BASE plus causal history features (used by the final models)
"""
import numpy as np, pandas as pd

BASE_SNAPS = 30  # first 5 minutes (30 snapshots of 10 s) of each run = per-run baseline, causal
HIST_FEATS = ["logrms", "kurt", "band6", "band7", "logpeak"]


TEMP_MAX = 200.0  # deg C; above every reading of the 11 runs with working sensors (max 164.6)


def load(path="features.csv", temp_max=TEMP_MAX):
    d = pd.read_csv(path)
    d["life"] = (d.snap + 1) / d.n_snap

    # Temperature: readings above temp_max are sensor glitches -> missing, hold the last valid value.
    # temp_max=None keeps every raw reading (used only for the sensitivity check in revision.py).
    d["T_raw"] = d.T_temp
    if temp_max is not None:
        d.loc[d.T_temp > temp_max, "T_temp"] = np.nan
    d["T_temp"] = d.groupby("bearing").T_temp.transform(lambda s: s.ffill().bfill())

    # Vibration: standardize each feature against the first 5 minutes of the same run.
    vib_cols = {ax: [c for c in d.columns if c.startswith(ax + "_") and c not in ("T_temp", "T_raw")] for ax in "HV"}
    for ax, cols in vib_cols.items():
        for c in cols:
            g = d.groupby("bearing")[c]
            mu = g.transform(lambda s: s.iloc[:BASE_SNAPS].mean())
            sd = g.transform(lambda s: s.iloc[:BASE_SNAPS].std() + 1e-6)
            d["z" + c] = (d[c] - mu) / sd

    # Temperature features (all causal).
    gT = d.groupby("bearing").T_temp
    d["zT_abs"] = d.T_temp
    d["zT_slope"] = (d.T_temp - gT.shift(30)).fillna(0)                                    # change over last 5 min
    d["zT_dev"] = d.T_temp - gT.transform(lambda s: s.rolling(60, min_periods=1).median())  # vs last 10 min

    # History features: rolling 10-min mean and its running maximum.
    for ax in "HV":
        for f in HIST_FEATS:
            c = f"z{ax}_{f}"
            d[c + "_r60"] = d.groupby("bearing")[c].transform(lambda s: s.rolling(60, min_periods=1).mean())
            d[c + "_cm"] = d.groupby("bearing")[c + "_r60"].cummax()
    d["zT_cm"] = d.groupby("bearing").T_temp.cummax()
    d["zT_r60slope"] = d.zT_slope.groupby(d.bearing).transform(lambda s: s.rolling(60, min_periods=1).mean())

    hist = [f"{f}_{s}" for f in HIST_FEATS for s in ["r60", "cm"]]
    BASE = {"vibH": ["z" + c for c in vib_cols["H"]],
            "vibV": ["z" + c for c in vib_cols["V"]],
            "temp": ["zT_abs", "zT_slope", "zT_dev"]}
    FULL = {"vibH": BASE["vibH"] + ["zH_" + h for h in hist],
            "vibV": BASE["vibV"] + ["zV_" + h for h in hist],
            "temp": BASE["temp"] + ["zT_cm", "zT_r60slope"]}
    return d, BASE, FULL


def labels_binary(d):
    """End-of-life warning: 1 = last 10% of the bearing's life."""
    return (d.life >= 0.9).astype(int)


def labels_three_stage(d):
    """Healthy (<70% of life), Degrading (70-90%), Critical (>=90%)."""
    return pd.Series(np.select([d.life < 0.7, d.life < 0.9], [0, 1], 2), index=d.index)
