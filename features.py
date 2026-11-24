"""Feature extraction for PRONOSTIA (FEMTO-ST) run-to-failure bearings.

One row per vibration snapshot (2560 samples at 25.6 kHz, recorded every 10 s).
Streams: horizontal vibration (H), vertical vibration (V), bearing temperature (T).
"""
import glob, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import kurtosis, skew

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "features.csv"
BEARINGS = {
    "Learning_set": ["Bearing1_1", "Bearing1_2", "Bearing2_1", "Bearing3_1"],
    "Full_Test_Set": ["Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7",
                      "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7", "Bearing3_3"],
}
FS = 25600
EDGES = np.array([0, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12800])  # Hz bands


def read(path):
    with open(path) as f:
        first = f.readline()
    sep = ";" if ";" in first else ","
    return pd.read_csv(path, sep=sep, header=None).to_numpy(dtype=float)


def clock_seconds(h, m, s, us):
    return h * 3600 + m * 60 + s + us * 1e-6


def axis_feats(x):
    x = x - x.mean()
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    bands = [np.log10(spec[(freqs >= lo) & (freqs < hi)].sum() + 1e-12)
             for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    return [np.log10(rms + 1e-12), peak / (rms + 1e-12), kurtosis(x), skew(x),
            np.log10(peak + 1e-12)] + bands


AX_NAMES = ["logrms", "crest", "kurt", "skew", "logpeak"] + [f"band{i}" for i in range(len(EDGES) - 1)]


def one_snapshot(path):
    a = read(path)
    t = clock_seconds(*a[0, :4])
    return [t] + axis_feats(a[:, 4]) + axis_feats(a[:, 5])


def unwrap_day(t):
    t = np.asarray(t, dtype=float).copy()
    jumps = np.where(np.diff(t) < -43200)[0]
    for j in jumps:
        t[j + 1:] += 86400
    return t


def process(split, name):
    d = os.path.join(ROOT, split, name)
    acc = sorted(glob.glob(os.path.join(d, "acc_*.csv")))
    tmp = sorted(glob.glob(os.path.join(d, "temp_*.csv")))
    rows = [one_snapshot(p) for p in acc]
    df = pd.DataFrame(rows, columns=["clock"] + [f"H_{n}" for n in AX_NAMES] + [f"V_{n}" for n in AX_NAMES])
    df["t"] = unwrap_day(df.clock)
    df["t"] -= df.t.iloc[0]
    # temperature: 10 Hz records, one file per minute
    T = np.vstack([read(p) for p in tmp])
    tt = unwrap_day(clock_seconds(T[:, 0], T[:, 1], T[:, 2], T[:, 3] * 1e5 if T[:, 3].max() < 10 else T[:, 3]))
    t0 = unwrap_day(df.clock)[0]
    tt = tt - t0
    # temperature value seen at (or just before) each vibration snapshot, causal
    idx = np.searchsorted(tt, df.t.values, side="right") - 1
    valid = idx >= 0
    temp = np.full(len(df), np.nan)
    temp[valid] = T[idx[valid], 4]
    df["T_temp"] = temp
    df["T_temp"] = df["T_temp"].bfill().ffill()
    df["bearing"] = name
    df["split"] = "train" if split == "Learning_set" else "test"
    df["cond"] = int(name[7])
    df["snap"] = np.arange(len(df))
    df["n_snap"] = len(df)
    return df


if __name__ == "__main__":
    jobs = [(s, b) for s, bs in BEARINGS.items() for b in bs]
    with Pool(min(len(jobs), os.cpu_count() or 4)) as pool:
        dfs = pool.starmap(process, jobs)
    out = pd.concat(dfs, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(out.groupby("bearing").agg(n=("snap", "size"), hours=("t", lambda x: x.max() / 3600),
                                     tmin=("T_temp", "min"), tmax=("T_temp", "max")).round(2))
