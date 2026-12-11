"""Additional analyses: calibration, TDI component ablation, weight sensitivity, temperature-threshold
sensitivity, multiple-comparison correction, and bearing-level confidence intervals.

Inputs: predictions.csv (model.py), calib_predictions.csv (calib.py), results.json (metrics.py).
Writes results_revision.json. Every TDI here uses the frozen
normalization ranges from the training bearings' out-of-fold logs.
"""
import json, itertools
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from trust import MODS, STREAMS, PAIRS, WEIGHTS, windowed, ranges_from, add_tdi, monitored, EVAL_START
from prep import load, labels_binary

K = 5
FAILED = ["Bearing2_5", "Bearing2_6", "Bearing2_7"]   # runs with a failed stream (Section V-D)
d = pd.read_csv("predictions.csv"); te_all = d[d.split == "test"].copy()
te = monitored(te_all).copy()          # evaluation starts after each run's five-minute baseline period
RANGES = ranges_from(windowed(monitored(pd.read_csv("calib_predictions.csv")), K))
M = add_tdi(windowed(te, K), RANGES)
M["lifebin"] = np.minimum((M.life * 10).astype(int), 9)
OUT = {"norm_ranges": RANGES}
smooth = lambda m, col: m.groupby("bearing")[col].transform(lambda s: s.rolling(60, min_periods=1).mean())  # causal 10-min mean

# ---------------------------------------------------------------- 1. calibration (ECE, Brier, reliability)
def ece(conf, correct, bins=15):
    edges = np.linspace(0.5, 1.0, bins + 1); e = 0.0
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    for b in range(bins):
        sel = idx == b
        if sel.any():
            e += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(e)

cal = {}
for s in STREAMS:
    conf = te[f"conf_{s}"].values; correct = (te[f"pred_{s}"] == te.y).values.astype(float)
    cal[s] = {"ece": ece(conf, correct), "brier": float(np.mean((te[f"p1_{s}"] - te.y) ** 2)),
              "accuracy": float(correct.mean()), "mean_conf": float(conf.mean())}
# reference: Brier of a constant prediction at the training end-of-life rate
p_tr = labels_binary(load()[0].query("split == 'train'")).mean()
cal["constant_baseline_brier"] = float(np.mean((p_tr - te.y) ** 2))
OUT["calibration"] = cal

# reliability-diagram data (the figure itself is drawn by fig_reliability.py)
edges = np.linspace(0.5, 1.0, 11); rel = {}
for s in STREAMS:
    conf = te[f"conf_{s}"].values; correct = (te[f"pred_{s}"] == te.y).values
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
    sel = [idx == b for b in range(10)]
    rel[s] = {"conf": [float(conf[m].mean()) for m in sel if m.sum() >= 30],
              "acc": [float(correct[m].mean()) for m in sel if m.sum() >= 30],
              "share": [float(m.mean()) for m in sel if m.sum() >= 30]}
    top = conf >= 0.95
    rel[s]["top_bin"] = {"share": float(top.mean()), "acc": float(correct[top].mean()), "mean_conf": float(conf[top].mean())}
OUT["reliability"] = rel

# ---------------------------------------------------------------- 2. ablation: what does each component add?
M["s_inst"] = M.nI_fused; M["s_drift"] = M.nD_fused; M["s_dis"] = M.nW_fused; M["s_tdi"] = M.TDI_fused
M["s_conf"] = 1 - M.conf_fused                  # label-free baseline: low fused confidence
M["s_p1"] = M.p1_fused                          # reference: the classifier's own end-of-life probability
SCORES = {"s_inst": "Instability only", "s_drift": "Drift only", "s_dis": "Disagreement only",
          "s_tdi": "Full TDI", "s_conf": "1 - fused confidence", "s_p1": "Fused EOL probability"}

def evaluate(m, col):
    sm = smooth(m, col)
    runs = m.groupby("bearing")[col].mean()
    f, o = runs[FAILED], runs.drop(FAILED)
    first, last = m[m.lifebin == 0][col].mean(), m[m.lifebin == 9][col].mean()
    return {"eol_auroc": float(roc_auc_score(m.y, sm)),
            "first_last_ratio": float(last / first) if first > 0 else float("inf"),
            "failed_min": float(f.min()), "healthy_max": float(o.max()),
            "failed_over_healthy_max": float(f.min() / o.max()) if o.max() > 0 else float("inf"),
            "failed_mean_over_healthy_mean": float(f.mean() / o.mean()) if o.mean() > 0 else float("inf")}
OUT["ablation"] = {SCORES[c]: evaluate(M, c) for c in SCORES}
OUT["spearman_tdi_vs_conf"] = float(stats.spearmanr(M.TDI_fused, M.conf_fused).statistic)

# ---------------------------------------------------------------- 3. weight sensitivity (simplex grid, step 0.05)
grid = []
for a in np.arange(0, 1.0001, 0.05):
    for b in np.arange(0, 1.0001 - a, 0.05):
        c = 1 - a - b
        if c < -1e-9:
            continue
        m = add_tdi(M.copy(), RANGES, (a, b, max(c, 0.0)))
        r = evaluate(m, "TDI_fused"); r["w"] = [round(a, 2), round(b, 2), round(max(c, 0), 2)]
        grid.append(r)
g = pd.DataFrame(grid)
with_dis = g[g.w.apply(lambda w: w[2] >= 0.05)]
OUT["weight_sensitivity"] = {
    "n_weightings": int(len(g)),
    "all": {k: [float(g[k].min()), float(g[k].max())] for k in ["eol_auroc", "first_last_ratio", "failed_over_healthy_max"]},
    "gamma_at_least_0.05": {"n": int(len(with_dis)), **{k: [float(with_dis[k].min()), float(with_dis[k].max())]
                            for k in ["eol_auroc", "first_last_ratio", "failed_over_healthy_max"]}},
    "gamma_at_least_0.10": {"n": int((g.w.apply(lambda w: w[2] >= 0.10 - 1e-9)).sum()),
                            "min_separation": float(g[g.w.apply(lambda w: w[2] >= 0.10 - 1e-9)].failed_over_healthy_max.min()),
                            "all_separate": bool((g[g.w.apply(lambda w: w[2] >= 0.10 - 1e-9)].failed_over_healthy_max > 1).all())},
    "share_separating_failed_runs": float((g.failed_over_healthy_max > 1).mean()),
    "grid": g.to_dict(orient="records"),
    "share_rising_to_eol": float((g.first_last_ratio > 1).mean()),
    "a_priori": evaluate(M, "TDI_fused")}

# ---------------------------------------------------------------- 4. temperature-threshold sensitivity
thr = {}
for t in [165.0, 200.0, 300.0, None]:
    dd, _, FEATS = load(temp_max=t); dd["y"] = labels_binary(dd)
    tr, ts = dd[dd.split == "train"], monitored(dd[dd.split == "test"]).copy()
    probs = {}
    for s in MODS:
        mdl = HistGradientBoostingClassifier(max_depth=4, max_iter=150, class_weight="balanced", random_state=0)
        probs[s] = mdl.fit(tr[FEATS[s]], tr.y).predict_proba(ts[FEATS[s]])
    probs["fused"] = np.mean([probs[s] for s in MODS], axis=0)
    for s, p in probs.items():
        ts[f"pred_{s}"] = p.argmax(1); ts[f"conf_{s}"] = p.max(1); ts[f"p1_{s}"] = p[:, 1]
    mm = add_tdi(windowed(ts, K), RANGES)
    row = {}
    for b in ["Bearing2_6", "Bearing2_7"]:
        gb = mm[mm.bearing == b]; h = gb.t / 3600; post = gb[(h >= 0.5) & (gb.y == 0)]
        row[b] = {"temp_acc_after_fault": float(np.mean(post.pred_temp == post.y)),
                  "temp_conf_after_fault": float(post.conf_temp.mean()),
                  "fused_acc_after_fault": float(np.mean(post.pred_fused == post.y)),
                  "dis_vibH_temp": float(np.mean(gb.pred_vibH != gb.pred_temp)),
                  "fused_TDI_mean": float(gb.TDI_fused.mean()),
                  "flag_h": float(gb.t[gb.D_vibH_temp.rolling(60, min_periods=1).mean() > 0.1].min() / 3600),
                  "eol_start_h": float(gb.t[gb.y == 1].min() / 3600)}
    row["other_bearings_TDI_mean"] = float(mm[~mm.bearing.isin(FAILED)].groupby("bearing").TDI_fused.mean().mean())
    row["temp_bal_acc_all"] = float(balanced_accuracy_score(ts.y, ts.pred_temp))
    thr["none" if t is None else str(int(t))] = row
OUT["threshold_sensitivity"] = thr

# ---------------------------------------------------------------- 5. multiple comparisons and bearing-level CIs
R = json.load(open("results.json"))
fam = {f"conf_{s}": R["early_late_conf"][s] for s in STREAMS}
fam["disagreement"] = R["early_late_disagreement"]
def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(run, 1.0)
    return adj
# the test reported for each comparison: Wilcoxon where normality was rejected, else t
ps = [v["p_w"] if v["shapiro_p"] < 0.05 else v["p_t"] for v in fam.values()]
OUT["holm_early_late"] = {k: {"p": float(p), "p_holm": float(a), "p_t": v["p_t"], "p_w": v["p_w"]}
                          for (k, v), p, a in zip(fam.items(), ps, holm(np.array(ps)))}
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.empty(n); prev = 1.0
    for r in range(n - 1, -1, -1):
        prev = min(prev, p[o[r]] * n / (r + 1)); q[o[r]] = prev
    return q
mkc = {}
allp = [r["p"] for s in STREAMS for r in R["mann_kendall"][s]]
q_all = bh(allp); pos = 0
for s in STREAMS:
    rows = R["mann_kendall"][s]; n = len(rows)
    q = q_all[pos:pos + n]; pos += n
    mkc[s] = {"decreasing_raw": sum(r["trend"] == "decreasing" for r in rows),
              "decreasing_bh": int(sum((qq < 0.05) and (r["S"] < 0) for r, qq in zip(rows, q)))}
OUT["mann_kendall_bh_over_36_tests"] = mkc

rng = np.random.default_rng(0)
bears = te.bearing.unique()
def cluster_ci(fn, B=2000):
    vals = []
    for _ in range(B):
        pick = rng.choice(bears, len(bears), replace=True)
        vals.append(fn(pd.concat([te[te.bearing == b] for b in pick])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
OUT["bearing_bootstrap_ci"] = {s: {"acc": cluster_ci(lambda x, s=s: np.mean(x[f"pred_{s}"] == x.y)),
                                   "bal": cluster_ci(lambda x, s=s: balanced_accuracy_score(x.y, x[f"pred_{s}"]))}
                               for s in STREAMS}
# ---------------------------------------------------------------- 6. the five-minute baseline period
# Features are standardized against the first 30 snapshots of each run, so predictions inside that period
# see up to five minutes ahead. All results above exclude it. For comparison, evaluate with it included,
# normalization ranges then also taken from the full calibration logs.
def headline(t, rngs):
    m = add_tdi(windowed(t, K), rngs); m["lifebin"] = np.minimum((m.life * 10).astype(int), 9)
    out = {f"acc_{s}": float(np.mean(t[f"pred_{s}"] == t.y)) for s in STREAMS}
    out["tdi_first_last_ratio"] = float(m[m.lifebin == 9].TDI_fused.mean() / m[m.lifebin == 0].TDI_fused.mean())
    out["tdi_eol_auroc"] = float(roc_auc_score(m.y, smooth(m, "TDI_fused")))
    return out
rngs_all = ranges_from(windowed(pd.read_csv("calib_predictions.csv"), K))
OUT["baseline_period"] = {"n_snapshots_inside": int((te_all.snap < EVAL_START).sum()), "share_inside": float((te_all.snap < EVAL_START).mean()),
                          "after_baseline": headline(te, RANGES), "including_baseline": headline(te_all, rngs_all)}
b = OUT["baseline_period"]
b["max_acc_change_points"] = float(max(abs(b["after_baseline"][f"acc_{s}"] - b["including_baseline"][f"acc_{s}"]) for s in STREAMS) * 100)
b["auroc_change"] = float(abs(b["after_baseline"]["tdi_eol_auroc"] - b["including_baseline"]["tdi_eol_auroc"]))

json.dump(OUT, open("results_revision.json", "w"), indent=1, default=float)
print(json.dumps({k: OUT[k] for k in ["calibration", "ablation", "spearman_tdi_vs_conf", "weight_sensitivity",
                                      "threshold_sensitivity", "holm_early_late", "mann_kendall_bh_over_36_tests",
                                      "bearing_bootstrap_ci", "baseline_period"]}, indent=1, default=float))
