"""Trust metrics shared by metrics.py and revision.py (Section IV of the paper).

For each stream s and snapshot t, with W_t the window of the k most recent snapshots:
  I_s(t)      = sample variance of the end-of-life probability yhat_s over W_t        (instability)
  pbar_s(t)   = mean confidence p_max,s over W_t
  Drift_s(t)  = pbar_s(t) - pbar_s(t-1)                                                 (confidence drift)
  D^w_ij(t)   = (1/k) sum_{tau in W_t} w_ij(tau) * 1[c_i(tau) != c_j(tau)],
                w_ij = (p_max,i + p_max,j) / 2                                         (weighted disagreement)
Each of I, |Drift|, D^w is mapped to [0, 1] with ranges (1st and 99th percentiles) that are
fixed in advance from calibration logs, then
  TDI_s(t) = alpha * I~_s(t) + beta * |Drift~_s(t)| + gamma * mean_{(i,j) in P_s} D~^w_ij(t).
"""
import itertools
import numpy as np, pandas as pd

MODS = ["vibH", "vibV", "temp"]
STREAMS = MODS + ["fused"]
PAIRS = list(itertools.combinations(MODS, 2))
WEIGHTS = (0.4, 0.35, 0.25)
EVAL_START = 30   # snapshots (5 min). Vibration features are standardized against the first 30 snapshots of
                  # each run, so predictions inside that baseline period see up to five minutes ahead. Monitoring,
                  # and every evaluation, starts after it.


def monitored(log):
    """Drop each run's baseline period, before any window is formed."""
    return log[log.snap >= EVAL_START]


def raw_metrics(g, k):
    """Windowed raw metrics for one bearing's time-ordered log g."""
    out = pd.DataFrame(index=g.index)
    for s in STREAMS:
        p1 = g[f"p1_{s}"]
        out[f"inst_{s}"] = p1.rolling(k).var()
        yW = p1.rolling(k).mean()
        out[f"dy_{s}"] = (yW - yW.shift(1)).abs()                 # summand of cumulative instability
        pbar = g[f"conf_{s}"].rolling(k).mean()
        out[f"drift_{s}"] = pbar - pbar.shift(1)
    for i, j in PAIRS:
        dis = (g[f"pred_{i}"] != g[f"pred_{j}"]).astype(float)
        w = (g[f"conf_{i}"] + g[f"conf_{j}"]) / 2
        out[f"D_{i}_{j}"] = dis.rolling(k).mean()                 # unweighted, for reporting
        out[f"Dw_{i}_{j}"] = (w * dis).rolling(k).mean()
    return out


def windowed(log, k):
    """Raw metrics for every bearing in a prediction log; drops the first k snapshots of each run."""
    m = log.join(pd.concat([raw_metrics(g, k) for _, g in log.groupby("bearing")]))
    return m.dropna(subset=[f"drift_{s}" for s in STREAMS])


def ranges_from(m):
    """1st and 99th percentiles of each component, pooled over runs and streams of a calibration log."""
    vals = {"inst": m[[f"inst_{s}" for s in STREAMS]].values.ravel(),
            "drift": np.abs(m[[f"drift_{s}" for s in STREAMS]].values.ravel()),
            "Dw": m[[f"Dw_{i}_{j}" for i, j in PAIRS]].values.ravel()}
    return {c: (float(np.nanpercentile(v, 1)), float(np.nanpercentile(v, 99))) for c, v in vals.items()}


def add_tdi(m, rngs, weights=WEIGHTS):
    a, b, c = weights
    nz = lambda x, comp: np.clip((x - rngs[comp][0]) / (rngs[comp][1] - rngs[comp][0] + 1e-12), 0, 1)
    for s in STREAMS:
        P = [p for p in PAIRS if s in p] if s != "fused" else PAIRS
        m[f"nI_{s}"] = nz(m[f"inst_{s}"], "inst")
        m[f"nD_{s}"] = nz(m[f"drift_{s}"].abs(), "drift")
        m[f"nW_{s}"] = np.mean([nz(m[f"Dw_{i}_{j}"], "Dw") for i, j in P], axis=0)
        m[f"TDI_{s}"] = a * m[f"nI_{s}"] + b * m[f"nD_{s}"] + c * m[f"nW_{s}"]
    return m
