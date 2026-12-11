"""Independent re-check of results_revision.json and the reliability diagram.

Written without importing trust.py, metrics.py or revision.py. It recomputes from predictions.csv and
calib_predictions.csv, with plain loops over each bearing, the windowed metrics, the frozen normalization,
ECE and Brier, the ablation (Table III), all 231 weightings, the Holm and Benjamini-Hochberg corrections,
the bearing-level bootstrap intervals (with its own random draws, so these are compared with a tolerance),
the temperature-threshold check (retraining the models through prep.load), the baseline-period comparison,
and the plotted values of the reliability diagram. Prints every mismatch.
"""
import csv, json
from collections import defaultdict
import numpy as np
from scipy import stats
import pymannkendall as mk

K, START, SMOOTH = 5, 30, 60
MODS = ["vibH", "vibV", "temp"]; ST = MODS + ["fused"]
PAIRS = [("vibH", "vibV"), ("vibH", "temp"), ("vibV", "temp")]
FAILED = {"Bearing2_5", "Bearing2_6", "Bearing2_7"}
OUT = json.load(open("results_revision.json")); RES = json.load(open("results.json"))
problems, checked = [], [0]


def check(name, mine, theirs, tol=1e-6):
    checked[0] += 1
    if abs(float(mine) - float(theirs)) > tol:
        problems.append(f"{name}: recomputed {mine:.6g}, saved {theirs:.6g}")


def load(path, split=None, start=START):
    rows = [r for r in csv.DictReader(open(path)) if (split is None or r["split"] == split) and int(r["snap"]) >= start]
    runs = defaultdict(list)
    for r in rows: runs[r["bearing"]].append(r)
    return {b: sorted(v, key=lambda r: int(r["snap"])) for b, v in runs.items()}


def windowed(rs):
    """Metrics for one run; keeps snapshots where every metric is defined (index >= K)."""
    f = lambda key: np.array([float(r[key]) for r in rs])
    n = len(rs); o = {"y": f("y"), "life": f("life"), "t": f("t")}
    for s in ST:
        p1, cf = f(f"p1_{s}"), f(f"conf_{s}")
        o[f"pred_{s}"], o[f"conf_{s}"], o[f"p1_{s}"] = f(f"pred_{s}"), cf, p1
        inst, pbar = np.full(n, np.nan), np.full(n, np.nan)
        for t in range(K - 1, n):
            inst[t] = np.var(p1[t - K + 1:t + 1], ddof=1); pbar[t] = cf[t - K + 1:t + 1].mean()
        dr = np.full(n, np.nan); dr[1:] = pbar[1:] - pbar[:-1]
        o[f"I_{s}"], o[f"A_{s}"] = inst, np.abs(dr)
    for i, j in PAIRS:
        dis = (o[f"pred_{i}"] != o[f"pred_{j}"]).astype(float); w = (o[f"conf_{i}"] + o[f"conf_{j}"]) / 2
        Dw = np.full(n, np.nan)
        for t in range(K - 1, n): Dw[t] = (w * dis)[t - K + 1:t + 1].mean()
        o[f"W_{i}_{j}"] = Dw
    keep = np.arange(n) >= K
    return {k: v[keep] for k, v in o.items()}


def ranges(cal):
    pool = lambda keys: np.concatenate([d[k] for d in cal.values() for k in keys])
    return {"I": np.percentile(pool([f"I_{s}" for s in ST]), [1, 99]), "A": np.percentile(pool([f"A_{s}" for s in ST]), [1, 99]),
            "W": np.percentile(pool([f"W_{i}_{j}" for i, j in PAIRS]), [1, 99])}


def components(data, rg):
    nz = lambda x, c: np.clip((x - rg[c][0]) / (rg[c][1] - rg[c][0] + 1e-12), 0, 1)
    for d in data.values():
        d["nI"], d["nA"] = nz(d["I_fused"], "I"), nz(d["A_fused"], "A")
        d["nW"] = np.mean([nz(d[f"W_{i}_{j}"], "W") for i, j in PAIRS], axis=0)


def auroc(y, s):
    r = stats.rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(data, score):
    """score(d) -> per-snapshot array for one run. Returns AUROC, last/first tenth, separation."""
    ys, sm, life, allv, runmean = [], [], [], [], {}
    for b, d in data.items():
        v = score(d); runmean[b] = v.mean()
        c = np.cumsum(v); roll = np.array([(c[t] - (c[t - SMOOTH] if t >= SMOOTH else 0)) / min(t + 1, SMOOTH) for t in range(len(v))])
        ys.append(d["y"]); sm.append(roll); life.append(d["life"]); allv.append(v)
    ys, sm, life, allv = map(np.concatenate, (ys, sm, life, allv))
    tenth = np.minimum((life * 10).astype(int), 9)
    f = [runmean[b] for b in runmean if b in FAILED]; h = [runmean[b] for b in runmean if b not in FAILED]
    return auroc(ys, sm), allv[tenth == 9].mean() / allv[tenth == 0].mean(), min(f) / max(h)


test = {b: windowed(rs) for b, rs in load("predictions.csv", "test").items()}
cal = {b: windowed(rs) for b, rs in load("calib_predictions.csv").items()}
RG = ranges(cal)
for c, key in [("I", "inst"), ("A", "drift"), ("W", "Dw")]:
    for q in range(2): check(f"range {key}[{q}]", RG[c][q], OUT["norm_ranges"][key][q])
components(test, RG)

# ---- ECE and Brier (all monitored test snapshots, not only windowed ones)
raw = [r for rs in load("predictions.csv", "test").values() for r in rs]
y = np.array([float(r["y"]) for r in raw])
for s in ST:
    conf = np.array([float(r[f"conf_{s}"]) for r in raw]); pred = np.array([float(r[f"pred_{s}"]) for r in raw])
    p1 = np.array([float(r[f"p1_{s}"]) for r in raw]); ok = (pred == y).astype(float)
    edges = np.linspace(0.5, 1, 16); e = 0.0
    for b in range(15):
        sel = (conf >= edges[b]) & ((conf < edges[b + 1]) if b < 14 else (conf <= 1.0))
        if sel.any(): e += sel.mean() * abs(ok[sel].mean() - conf[sel].mean())
    check(f"ECE {s}", e, OUT["calibration"][s]["ece"]); check(f"Brier {s}", np.mean((p1 - y) ** 2), OUT["calibration"][s]["brier"])
    # reliability diagram values: ten bins on [0.5, 1], bins with >= 30 snapshots
    fd = json.load(open("reliability_figdata.json"))[s]; e10 = np.linspace(0.5, 1, 11); xs, accs = [], []
    for b in range(10):
        sel = (conf >= e10[b]) & ((conf < e10[b + 1]) if b < 9 else (conf <= 1.0))
        if sel.sum() >= 30: xs.append(conf[sel].mean()); accs.append(ok[sel].mean())
    for q, (a, b2) in enumerate(zip(xs + accs, fd["conf"] + fd["acc"])): check(f"reliability {s}[{q}]", a, b2)
    checked[0] += 1
    if len(xs) != len(fd["conf"]): problems.append(f"reliability {s}: {len(xs)} bins recomputed, {len(fd['conf'])} plotted")

# ---- ablation (Table III)
W0 = (0.4, 0.35, 0.25)
abl = {"Instability only": lambda d: d["nI"], "Drift only": lambda d: d["nA"], "Disagreement only": lambda d: d["nW"],
       "Full TDI": lambda d: W0[0] * d["nI"] + W0[1] * d["nA"] + W0[2] * d["nW"],
       "1 - fused confidence": lambda d: 1 - d["conf_fused"], "Fused EOL probability": lambda d: d["p1_fused"]}
for name, fn in abl.items():
    a, r, sep = evaluate(test, fn); sv = OUT["ablation"][name]
    check(f"{name} AUROC", a, sv["eol_auroc"]); check(f"{name} ratio", r, sv["first_last_ratio"]); check(f"{name} sep", sep, sv["failed_over_healthy_max"])

# ---- all 231 weightings
grid = {tuple(g["w"]): g for g in OUT["weight_sensitivity"]["grid"]}
checked[0] += 1
if len(grid) != 231: problems.append(f"weight grid holds {len(grid)} weightings, not 231")
seps10 = []
for ia in range(21):
    for ib in range(21 - ia):
        a, b = ia / 20, ib / 20; c = round(1 - a - b, 2)
        r = evaluate(test, lambda d: a * d["nI"] + b * d["nA"] + c * d["nW"])
        g = grid.get((round(a, 2), round(b, 2), c))
        if g is None: problems.append(f"weighting {(a, b, c)} missing from the saved grid"); continue
        for q, key in enumerate(["eol_auroc", "first_last_ratio", "failed_over_healthy_max"]): check(f"w={a, b, c} {key}", r[q], g[key])
        if c >= 0.10 - 1e-9: seps10.append(r[2])
g10 = OUT["weight_sensitivity"]["gamma_at_least_0.10"]
check("gamma>=0.10 count", len(seps10), g10["n"]); check("gamma>=0.10 min separation", min(seps10), g10["min_separation"])

# ---- Holm over the five early-late comparisons, recomputed from the raw logs
def early_late(fn):
    e, l = [], []
    for rs in load("predictions.csv", "test").values():
        life = np.array([float(r["life"]) for r in rs]); v = np.array([fn(r) for r in rs])
        e.append(v[life < 0.5].mean()); l.append(v[life >= 0.5].mean())
    e, l = np.array(e), np.array(l)
    p_t, p_w, sh = stats.ttest_rel(e, l).pvalue, stats.wilcoxon(e, l).pvalue, stats.shapiro(e - l).pvalue
    return p_w if sh < 0.05 else p_t
ps = {f"conf_{s}": early_late(lambda r, s=s: float(r[f"conf_{s}"])) for s in ST}
ps["disagreement"] = early_late(lambda r: np.mean([r[f"pred_{i}"] != r[f"pred_{j}"] for i, j in PAIRS]))
names = sorted(ps, key=ps.get); m = len(names); run = 0
for rank, nme in enumerate(names):
    run = max(run, min(1, (m - rank) * ps[nme])); check(f"Holm {nme}", run, OUT["holm_early_late"][nme]["p_holm"])

# ---- Benjamini-Hochberg over the 36 Mann-Kendall tests, recomputed with pymannkendall
pvals, signs = [], []
for s in ST:
    for b, rs in sorted(load("predictions.csv", "test").items()):
        c = defaultdict(list)
        for r in rs: c[int(r["snap"]) // 6].append(float(r[f"conf_{s}"]))
        res = mk.hamed_rao_modification_test(np.array([np.mean(c[q]) for q in sorted(c)]))
        pvals.append(res.p); signs.append((s, res.s))
order = np.argsort(pvals); n = len(pvals); q = np.empty(n); prev = 1.0
for r in range(n - 1, -1, -1): prev = min(prev, pvals[order[r]] * n / (r + 1)); q[order[r]] = prev
for s in ST:
    cnt = sum(1 for (st, S), qq in zip(signs, q) if st == s and qq < 0.05 and S < 0)
    check(f"BH decreasing {s}", cnt, OUT["mann_kendall_bh_over_36_tests"][s]["decreasing_bh"], tol=0)

# ---- bearing-level bootstrap CIs (own random draws, so compared with a tolerance)
rng = np.random.default_rng(12345); per = load("predictions.csv", "test"); bears = sorted(per)
def stat(pick, s, kind):
    yy = np.concatenate([[float(r["y"]) for r in per[b]] for b in pick]); pp = np.concatenate([[float(r[f"pred_{s}"]) for r in per[b]] for b in pick])
    if kind == "acc": return np.mean(pp == yy)
    tpr = np.mean(pp[yy == 1] == 1) if (yy == 1).any() else 0.0; return (tpr + np.mean(pp[yy == 0] == 0)) / 2
draws = [rng.choice(bears, len(bears), replace=True) for _ in range(2000)]
for s in ST:
    for kind in ["acc", "bal"]:
        v = [stat(p, s, kind) for p in draws]
        for qq, pc in enumerate([2.5, 97.5]): check(f"bootstrap CI {s} {kind}[{qq}]", np.percentile(v, pc), OUT["bearing_bootstrap_ci"][s][kind][qq], tol=0.02)

# ---- temperature-threshold check: retrain through prep.load, recompute the case-study quantities
from sklearn.ensemble import HistGradientBoostingClassifier
from prep import load as prep_load, labels_binary
for t in [165.0, 200.0, 300.0, None]:
    dd, _, FEATS = prep_load(temp_max=t); dd["y"] = labels_binary(dd)
    tr, ts = dd[dd.split == "train"], dd[(dd.split == "test") & (dd.snap >= START)]
    P = {}
    for s in MODS:
        mdl = HistGradientBoostingClassifier(max_depth=4, max_iter=150, class_weight="balanced", random_state=0)
        P[s] = mdl.fit(tr[FEATS[s]], tr.y).predict_proba(ts[FEATS[s]])
    P["fused"] = np.mean([P[s] for s in MODS], axis=0)
    saved = OUT["threshold_sensitivity"]["none" if t is None else str(int(t))]
    for b in ["Bearing2_6", "Bearing2_7"]:
        sel = (ts.bearing == b).values; yb = ts.y.values[sel]; h = ts.t.values[sel] / 3600
        pt, pf = P["temp"][sel].argmax(1), P["fused"][sel].argmax(1); after = (h >= 0.5) & (yb == 0)
        check(f"threshold {t} {b} temp acc after fault", np.mean(pt[after] == yb[after]), saved[b]["temp_acc_after_fault"])
        check(f"threshold {t} {b} temp conf after fault", P["temp"][sel].max(1)[after].mean(), saved[b]["temp_conf_after_fault"])
        check(f"threshold {t} {b} fused acc after fault", np.mean(pf[after] == yb[after]), saved[b]["fused_acc_after_fault"])
        dis = (P["vibH"][sel].argmax(1) != pt).astype(float)
        # windowed disagreement over the K most recent snapshots, kept from index K on (as in Section IV),
        # then its ten-minute mean over those rows; the flag is the first time that mean exceeds 10%
        Dk = np.array([dis[i - K + 1:i + 1].mean() for i in range(K, len(dis))])
        rk = np.array([Dk[max(0, i - SMOOTH + 1):i + 1].mean() for i in range(len(Dk))])
        check(f"threshold {t} {b} flag time", h[K:][np.argmax(rk > 0.1)], saved[b]["flag_h"])

# ---- baseline-period comparison
bp = OUT["baseline_period"]
check("baseline snapshots inside", sum(1 for rs in load("predictions.csv", "test", start=0).values() for r in rs if int(r["snap"]) < START), bp["n_snapshots_inside"], tol=0)
full = {b: windowed(rs) for b, rs in load("predictions.csv", "test", start=0).items()}
components(full, ranges({b: windowed(rs) for b, rs in load("calib_predictions.csv", start=0).items()}))
for label, data in [("after_baseline", test), ("including_baseline", full)]:
    a, r, _ = evaluate(data, abl["Full TDI"])
    check(f"baseline {label} AUROC", a, bp[label]["tdi_eol_auroc"]); check(f"baseline {label} ratio", r, bp[label]["tdi_first_last_ratio"])

print(f"checked {checked[0]} values from results_revision.json and reliability_figdata.json")
print("MISMATCHES:", "none" if not problems else "")
for p in problems: print("  " + p)
