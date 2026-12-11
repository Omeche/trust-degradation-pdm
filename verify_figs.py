"""Independent re-implementation of every plotted value, written without reusing metrics.py.
Plain numpy loops over each bearing, straight from the paper's equations; normalization ranges from the
training bearings' out-of-fold logs (calib_predictions.csv). Compares against figdata.json."""
import json, csv
import numpy as np
from collections import defaultdict

rows = list(csv.DictReader(open("predictions.csv")))
rows = [r for r in rows if r["split"] == "test" and int(r["snap"]) >= 30]   # after the 5-min baseline period
MODS = ["vibH", "vibV", "temp"]; ST = MODS + ["fused"]
PAIRS = [("vibH", "vibV"), ("vibH", "temp"), ("vibV", "temp")]
A, B, G = 0.4, 0.35, 0.25

def by_bearing(rs):
    out = defaultdict(list)
    for r in rs: out[r["bearing"]].append(r)
    for b in out: out[b].sort(key=lambda r: int(r["snap"]))
    return out
bear = by_bearing(rows)
cal_bear = by_bearing([r for r in csv.DictReader(open("calib_predictions.csv")) if int(r["snap"]) >= 30])   # training bearings, out-of-fold


def per_bearing(rs, k):
    n = len(rs)
    f = lambda key: np.array([float(r[key]) for r in rs])
    out = {"life": f("life"), "y": f("y"), "t": f("t")}
    if "T_raw" in rs[0]: out["T_raw"] = f("T_raw")
    for s in ST:
        p1, cf = f(f"p1_{s}"), f(f"conf_{s}")
        inst = np.full(n, np.nan); pbar = np.full(n, np.nan)
        for t in range(k - 1, n):
            w = p1[t - k + 1:t + 1]; inst[t] = np.var(w, ddof=1)
            pbar[t] = cf[t - k + 1:t + 1].mean()
        drift = np.full(n, np.nan); drift[1:] = pbar[1:] - pbar[:-1]
        out[f"inst_{s}"], out[f"drift_{s}"], out[f"conf_{s}"] = inst, drift, cf
        out[f"pred_{s}"] = f(f"pred_{s}")
    for i, j in PAIRS:
        dis = (out[f"pred_{i}"] != out[f"pred_{j}"]).astype(float)
        w = (out[f"conf_{i}"] + out[f"conf_{j}"]) / 2
        D = np.full(n, np.nan); Dw = np.full(n, np.nan)
        for t in range(k - 1, n):
            D[t] = dis[t - k + 1:t + 1].mean(); Dw[t] = (w * dis)[t - k + 1:t + 1].mean()
        out[f"D_{i}_{j}"], out[f"Dw_{i}_{j}"] = D, Dw
    keep = ~np.isnan(out["drift_vibH"])          # rows where every metric is defined (t >= k)
    return {key: v[keep] for key, v in out.items()}


def build(k):
    data = {b: per_bearing(rs, k) for b, rs in bear.items()}
    cal = {b: per_bearing(rs, k) for b, rs in cal_bear.items()}       # normalization ranges come from these only
    allv = lambda keys, absval=False: np.concatenate([np.abs(cal[b][key]) if absval else cal[b][key] for b in cal for key in keys])
    rng = {"I": np.percentile(allv([f"inst_{s}" for s in ST]), [1, 99]),
           "D": np.percentile(allv([f"drift_{s}" for s in ST], True), [1, 99]),
           "W": np.percentile(allv([f"Dw_{i}_{j}" for i, j in PAIRS]), [1, 99])}
    nz = lambda x, c: np.clip((x - rng[c][0]) / (rng[c][1] - rng[c][0] + 1e-12), 0, 1)
    for b, d in data.items():
        for s in ST:
            P = PAIRS if s == "fused" else [p for p in PAIRS if s in p]
            d[f"nI_{s}"] = nz(d[f"inst_{s}"], "I"); d[f"nD_{s}"] = nz(np.abs(d[f"drift_{s}"]), "D")
            d[f"nW_{s}"] = np.mean([nz(d[f"Dw_{i}_{j}"], "W") for i, j in P], axis=0)
            d[f"TDI_{s}"] = A * d[f"nI_{s}"] + B * d[f"nD_{s}"] + G * d[f"nW_{s}"]
    return data


def by_decile(data, key):
    life = np.concatenate([d["life"] for d in data.values()]); v = np.concatenate([d[key] for d in data.values()])
    bins = np.minimum((life * 10).astype(int), 9)
    return [v[bins == q].mean() for q in range(10)]


FD = json.load(open("figdata.json"))
LAB = {"vibH": "Vibration (H)", "vibV": "Vibration (V)", "temp": "Temperature", "fused": "Fused"}
PL = {("vibH", "vibV"): "Vib.(H)–Vib.(V)", ("vibH", "temp"): "Vib.(H)–Temp.", ("vibV", "temp"): "Vib.(V)–Temp."}
D5 = build(5)
worst = {}
def cmp(name, mine, theirs):
    e = float(np.max(np.abs(np.array(mine, float) - np.array(theirs, float))))
    worst[name] = e

for s in ST:
    cmp(f"conf/{s}", by_decile(D5, f"conf_{s}"), FD["conf"][LAB[s]])
    cmp(f"instab/{s}", by_decile(D5, f"inst_{s}"), FD["instab"][LAB[s]])
    cmp(f"tdi/{s}", by_decile(D5, f"TDI_{s}"), FD["tdi"][LAB[s]])
for p in PAIRS:
    cmp(f"disag/{p}", by_decile(D5, f"D_{p[0]}_{p[1]}"), FD["disag"][PL[p]])
bmean = lambda data, key: np.mean([d[key].mean() for d in data.values()])
for comp, c, w in [("alpha_I", "nI", A), ("beta_D", "nD", B), ("gamma_W", "nW", G)]:
    cmp(f"stack/{comp}", [w * bmean(D5, f"{c}_{s}") for s in ST], FD["stack"][comp])
for kk_i, kk in enumerate([3, 5, 10, 20, 30]):
    Dk = D5 if kk == 5 else build(kk)
    for s in ST:
        worst.setdefault(f"sens/{s}", 0.0)
        worst[f"sens/{s}"] = max(worst[f"sens/{s}"], abs(bmean(Dk, f"TDI_{s}") - FD["sens"][s][kk_i]))
# case study (Bearing2_6), causal 60-snapshot mean with min_periods=1
c = D5["Bearing2_6"]
roll = lambda x: np.array([x[max(0, t - 59):t + 1].mean() for t in range(len(x))])
cmp("case/hours", c["t"] / 3600, FD["case"]["hours"])
cmp("case/temp_raw", c["T_raw"], FD["case"]["temp_raw"])
for i, j in PAIRS: cmp(f"case/D_{i}_{j}", roll(c[f"D_{i}_{j}"]), FD["case"][f"D_{i}_{j}"])
cmp("case/TDI_fused", roll(c["TDI_fused"]), FD["case"]["TDI_fused"])
cmp("case/acc_fused", roll((c["pred_fused"] == c["y"]).astype(float)), FD["case"]["acc_fused"])
cmp("case/eol_h", [c["t"][c["y"] == 1].min() / 3600], [FD["case"]["eol_h"]])

bad = {k: v for k, v in worst.items() if v > 1e-9}
print(f"checked {len(worst)} plotted series; max abs difference {max(worst.values()):.2e}")
print("MISMATCHES:", bad if bad else "none")
