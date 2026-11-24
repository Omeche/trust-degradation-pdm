"""Trust metrics (Eqs. 1-9 of the paper), statistics, and all figures.

Input: predictions.csv from model.py (one row per 10-s vibration snapshot).
Streams: vibH, vibV, temp (per-modality) and fused (mean of the three probability vectors).
Every number reported in the paper is written to results.json by this script.
"""
import json, itertools
import numpy as np, pandas as pd
import pymannkendall as mk
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("predictions.csv")
te = d[d.split == "test"].copy()
MODS = ["vibH", "vibV", "temp"]
STREAMS = MODS + ["fused"]
PAIRS = list(itertools.combinations(MODS, 2))
ALPHA, BETA, GAMMA = 0.4, 0.35, 0.25
K = 5
rng = np.random.default_rng(0)
R = {}


def raw_metrics(g, k):
    """Per-window raw metrics for one bearing. Window W_t = last k snapshots (Eq. 1)."""
    out = pd.DataFrame(index=g.index)
    for s in STREAMS:
        p1 = g[f"p1_{s}"]
        out[f"inst_{s}"] = p1.rolling(k).var()                       # Eq. 2 (per window)
        yW = p1.rolling(k).mean()
        out[f"dy_{s}"] = (yW - yW.shift(1)).abs()                    # Eq. 3 summand
        pbar = g[f"conf_{s}"].rolling(k).mean()
        out[f"drift_{s}"] = pbar - pbar.shift(1)                      # Eq. 4
    for i, j in PAIRS:
        dis = (g[f"pred_{i}"] != g[f"pred_{j}"]).astype(float)
        w = (g[f"conf_{i}"] + g[f"conf_{j}"]) / 2                    # w_ij = mean confidence of the pair
        out[f"D_{i}_{j}"] = dis.rolling(k).mean()                    # windowed Eq. 6
        out[f"Dw_{i}_{j}"] = (w * dis).rolling(k).mean()             # windowed Eq. 7
    return out


def add_tdi(df, ref=None):
    """Eq. 8 (robust min-max, 1st-99th percentile over all test runs and streams, clipped) and Eq. 9."""
    comp = {"inst": [f"inst_{s}" for s in STREAMS], "drift": [f"drift_{s}" for s in STREAMS],
            "Dw": [f"Dw_{i}_{j}" for i, j in PAIRS]}
    vals = {"inst": df[comp["inst"]].values.ravel(), "drift": np.abs(df[comp["drift"]].values.ravel()),
            "Dw": df[comp["Dw"]].values.ravel()}
    rngs = ref or {c: (np.nanpercentile(v, 1), np.nanpercentile(v, 99)) for c, v in vals.items()}
    nz = lambda x, c: np.clip((x - rngs[c][0]) / (rngs[c][1] - rngs[c][0] + 1e-12), 0, 1)
    for s in STREAMS:
        P = [p for p in PAIRS if s in p] if s != "fused" else PAIRS
        df[f"nI_{s}"] = nz(df[f"inst_{s}"], "inst")
        df[f"nD_{s}"] = nz(df[f"drift_{s}"].abs(), "drift")
        df[f"nW_{s}"] = np.mean([nz(df[f"Dw_{i}_{j}"], "Dw") for i, j in P], axis=0)
        df[f"TDI_{s}"] = ALPHA * df[f"nI_{s}"] + BETA * df[f"nD_{s}"] + GAMMA * df[f"nW_{s}"]
    return df, rngs


def compute(k):
    m = pd.concat([raw_metrics(g, k) for _, g in te.groupby("bearing")])
    m = te.join(m)
    m = m.dropna(subset=[f"drift_{s}" for s in STREAMS])
    m, rngs = add_tdi(m)
    return m


M = compute(K)

# ---------------- accuracy, with moving-block bootstrap CIs (blocks of 60 snapshots = 10 min, within bearing)
def block_boot(df, fn, B=1000, L=60):
    groups = [g for _, g in df.groupby("bearing")]
    stats_ = []
    for _ in range(B):
        parts = []
        for g in groups:
            n = len(g); nb = int(np.ceil(n / L))
            starts = rng.integers(0, max(n - L, 1), nb)
            idx = np.concatenate([np.arange(s0, min(s0 + L, n)) for s0 in starts])[:n]
            parts.append(g.iloc[idx])
        stats_.append(fn(pd.concat(parts)))
    return np.percentile(stats_, [2.5, 97.5])


R["n_test_snapshots"] = int(len(te)); R["n_train_snapshots"] = int((d.split == "train").sum())
R["test_hours_total"] = float(te.groupby("bearing").t.max().sum() / 3600)
R["test_hours_range"] = [float(te.groupby("bearing").t.max().min() / 3600), float(te.groupby("bearing").t.max().max() / 3600)]
R["majority_baseline_acc"] = float(1 - te.y.mean())
R["eol_fraction"] = float(te.y.mean())
R["acc"] = {}
for s in STREAMS:
    acc = lambda df, s=s: np.mean(df[f"pred_{s}"] == df.y)
    bal = lambda df, s=s: balanced_accuracy_score(df.y, df[f"pred_{s}"])
    R["acc"][s] = {"acc": float(acc(te)), "acc_ci": block_boot(te, acc).tolist(),
                   "bal": float(bal(te)), "bal_ci": block_boot(te, bal, B=500).tolist(),
                   "mean_conf": float(te[f"conf_{s}"].mean()),
                   "mean_conf_wrong": float(te.loc[te[f"pred_{s}"] != te.y, f"conf_{s}"].mean()),
                   "recall_eol": float(np.mean(te.loc[te.y == 1, f"pred_{s}"] == 1)),
                   "per_bearing_acc": te.groupby("bearing").apply(acc).round(3).to_dict()}

# ---------------- Table II: per-stream trust metrics (averaged over test bearings)
tab = {}
for s in STREAMS:
    per = M.groupby("bearing").apply(lambda g: pd.Series({
        "inst": g[f"inst_{s}"].mean(),
        "cuminst_h": g[f"dy_{s}"].sum() / (g.t.max() / 3600),
        "drift_mean": g[f"drift_{s}"].mean(),
        "cumdrift_h": g[f"drift_{s}"].abs().sum() / (g.t.max() / 3600),
        "Dw": g[f"nW_{s}"].mean(),
        "TDI": g[f"TDI_{s}"].mean()}))
    tab[s] = per.mean().to_dict()
R["table2"] = tab

# component contributions (weighted) for the stacked bars
bmean = lambda df, c: float(df.groupby("bearing")[c].mean().mean())   # every TDI summary = mean over test bearings
R["tdi_components"] = {s: {"alpha_I": ALPHA * bmean(M, f"nI_{s}"), "beta_D": BETA * bmean(M, f"nD_{s}"),
                           "gamma_W": GAMMA * bmean(M, f"nW_{s}"), "TDI": bmean(M, f"TDI_{s}")}
                       for s in STREAMS}

# ---------------- disagreement early vs late life, overall
M["lifebin"] = np.minimum((M.life * 10).astype(int), 9)
dis = {f"{i}-{j}": M.groupby("lifebin")[f"D_{i}_{j}"].mean().round(4).tolist() for i, j in PAIRS}
R["disagreement_by_decile"] = dis
R["disagreement_first_last_decile"] = {p: [v[0], v[-1]] for p, v in dis.items()}
R["disagreement_overall"] = {f"{i}-{j}": float(te.pipe(lambda x: np.mean(x[f'pred_{i}'] != x[f'pred_{j}']))) for i, j in PAIRS}

# ---------------- Mann-Kendall (Hamed-Rao modified, autocorrelation-corrected) on per-minute mean confidence
mkres = {}
for s in STREAMS:
    rows = []
    for b, g in te.groupby("bearing"):
        c = g[f"conf_{s}"].groupby(g.snap // 6).mean().values
        r = mk.hamed_rao_modification_test(c)
        rows.append({"bearing": b, "T": len(c), "S": float(r.s), "p": float(r.p), "trend": r.trend})
    mkres[s] = rows
R["mann_kendall"] = mkres
R["mann_kendall_summary"] = {s: {"decreasing": sum(r["trend"] == "decreasing" for r in v),
                                 "increasing": sum(r["trend"] == "increasing" for r in v),
                                 "none": sum(r["trend"] == "no trend" for r in v)} for s, v in mkres.items()}

# ---------------- early (first half of life) vs late (second half), paired across bearings
def early_late(col):
    e = te[te.life < 0.5].groupby("bearing")[col].mean(); l = te[te.life >= 0.5].groupby("bearing")[col].mean()
    diff = (e - l).values
    t, p = stats.ttest_rel(e.values, l.values)
    w = stats.wilcoxon(e.values, l.values)
    return {"early": float(e.mean()), "late": float(l.mean()), "dbar": float(diff.mean()), "sd": float(diff.std(ddof=1)),
            "n": int(len(diff)), "t": float(t), "p_t": float(p), "W": float(w.statistic), "p_w": float(w.pvalue),
            "dz": float(diff.mean() / diff.std(ddof=1)),
            "shapiro_p": float(stats.shapiro(diff).pvalue)}
R["early_late_conf"] = {s: early_late(f"conf_{s}") for s in STREAMS}
for i, j in PAIRS:
    te[f"dis_{i}_{j}"] = (te[f"pred_{i}"] != te[f"pred_{j}"]).astype(float)
te["dis_mean"] = te[[f"dis_{i}_{j}" for i, j in PAIRS]].mean(1)
R["early_late_disagreement"] = early_late("dis_mean")

# ---------------- does the TDI carry label-free information about end of life?
M["TDIs_fused"] = M.groupby("bearing").TDI_fused.transform(lambda s: s.rolling(60, min_periods=1).mean())
M["nWs_fused"] = M.groupby("bearing").nW_fused.transform(lambda s: s.rolling(60, min_periods=1).mean())
R["auroc_eol"] = {"fused_p1": float(roc_auc_score(M.y, M.p1_fused)),
                  "TDI_fused_10min": float(roc_auc_score(M.y, M.TDIs_fused)),
                  "Dw_fused_10min": float(roc_auc_score(M.y, M.nWs_fused))}
R["tdi_first_last_decile"] = {s: [float(M[M.lifebin == 0][f"TDI_{s}"].mean()), float(M[M.lifebin == 9][f"TDI_{s}"].mean())] for s in STREAMS}
R["conf_first_last_decile"] = {s: [float(M[M.lifebin == 0][f"conf_{s}"].mean()), float(M[M.lifebin == 9][f"conf_{s}"].mean())] for s in STREAMS}

# ---------------- window-length sensitivity
sens = {}
for k in [3, 5, 10, 20, 30]:
    mk_ = compute(k)
    sens[k] = {s: bmean(mk_, f"TDI_{s}") for s in STREAMS}
R["window_sensitivity"] = sens

# ---------------- case studies: faulty temperature sensor (2_6, 2_7) and vertical-vibration failure (2_5)
cs = {}
for b in ["Bearing2_5", "Bearing2_6", "Bearing2_7"]:
    g = M[M.bearing == b]; o = M[~M.bearing.isin(["Bearing2_5", "Bearing2_6", "Bearing2_7"])]
    # TDI of other bearings below = mean over those 6 bearings
    cs[b] = {"hours": float(g.t.max() / 3600),
             "acc": {s: float(np.mean(te[te.bearing == b][f"pred_{s}"] == te[te.bearing == b].y)) for s in STREAMS},
             "temp_glitch_rows": int((te[te.bearing == b].T_raw > 200).sum()),
             "dis": {f"{i}-{j}": float(np.mean(te[te.bearing == b][f"pred_{i}"] != te[te.bearing == b][f"pred_{j}"])) for i, j in PAIRS},
             "TDI": {s: float(g[f"TDI_{s}"].mean()) for s in STREAMS},
             "conf": {s: float(g[f"conf_{s}"].mean()) for s in STREAMS}}
    cs[b]["other_bearings_TDI"] = {s: bmean(o, f"TDI_{s}") for s in STREAMS}
    cs[b]["other_bearings_dis"] = {f"{i}-{j}": float(np.mean(o[f"D_{i}_{j}"])) for i, j in PAIRS}
g = M[M.bearing == "Bearing2_6"]; h = g.t / 3600; post = g[(h >= 0.5) & (g.y == 0)]; pre = g[h < 0.2]
cs["Bearing2_6"]["timeline"] = {
    "first_glitch_h": float(g.t[g.T_raw > 200].min() / 3600), "eol_start_h": float(g.t[g.y == 1].min() / 3600),
    "dis10min_over_0p1_h": float(g.t[g.D_vibH_temp.rolling(60, min_periods=1).mean() > 0.1].min() / 3600),
    "pre_TDI": float(pre.TDI_fused.mean()), "post_TDI": float(post.TDI_fused.mean()),
    "pre_dis": float(pre.D_vibH_temp.mean()), "post_dis": float(post.D_vibH_temp.mean()),
    "pre_conf_fused": float(pre.conf_fused.mean()), "post_conf_fused": float(post.conf_fused.mean()),
    "post_temp_acc": float(np.mean(post.pred_temp == post.y)), "post_temp_conf": float(post.conf_temp.mean()),
    "post_fused_acc": float(np.mean(post.pred_fused == post.y))}
R["case_studies"] = cs
R["k"] = K; R["weights"] = [ALPHA, BETA, GAMMA]
json.dump(R, open("results.json", "w"), indent=1, default=float)

# ================= FIGURES =================
COL = {"vibH": "#2a78d6", "vibV": "#eb6834", "temp": "#1baf7a", "fused": "#333333"}
LS = {"vibH": "-", "vibV": "--", "temp": "-.", "fused": ":"}
LAB = {"vibH": "Vibration (H)", "vibV": "Vibration (V)", "temp": "Temperature", "fused": "Fused"}
plt.rcParams.update({"axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e4e0", "grid.linewidth": 0.5, "axes.edgecolor": "#888",
                     "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.4})
W, H = 3.4, 1.9
xb = (np.arange(10) + 0.5) / 10


FIGDATA = {}
def top_legend(ax, ncol=2):
    # legend sits above the axes, never on the data
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=ncol, borderaxespad=0, handlelength=2.6, columnspacing=1.2)

def lifeplot(fname, ylab, series, legend_loc=None):
    fig, ax = plt.subplots(figsize=(W, H + 0.35))
    FIGDATA[fname] = {}
    for key, (vals, lab, c, ls) in series.items():
        ax.plot(xb * 100, vals, color=c, ls=ls, label=lab, marker="o", ms=2.5)
        FIGDATA[fname][lab] = [float(v) for v in vals]
    ax.set_xlabel("Bearing life elapsed (%)"); ax.set_ylabel(ylab); ax.set_xlim(0, 100)
    ax.axvspan(90, 100, color="#ddd", alpha=0.5, lw=0)
    top_legend(ax)
    fig.tight_layout(pad=0.3); fig.savefig(f"figs/{fname}.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)


import os; os.makedirs("figs", exist_ok=True)
by = lambda col: M.groupby("lifebin")[col].mean().values
lifeplot("instab", "Temporal instability", {s: (by(f"inst_{s}"), LAB[s], COL[s], LS[s]) for s in STREAMS}, "upper left")
lifeplot("conf", "Mean confidence", {s: (by(f"conf_{s}"), LAB[s], COL[s], LS[s]) for s in STREAMS}, "lower left")
PC = {("vibH", "vibV"): ("#2a78d6", "-"), ("vibH", "temp"): ("#eb6834", "--"), ("vibV", "temp"): ("#1baf7a", "-.")}
PL = {("vibH", "vibV"): "Vib.(H)–Vib.(V)", ("vibH", "temp"): "Vib.(H)–Temp.", ("vibV", "temp"): "Vib.(V)–Temp."}
lifeplot("disag", "Disagreement rate", {p: (by(f"D_{p[0]}_{p[1]}"), PL[p], *PC[p]) for p in PAIRS}, "upper left")
lifeplot("tdi", "TDI", {s: (by(f"TDI_{s}"), LAB[s], COL[s], LS[s]) for s in STREAMS}, "upper left")

# stacked components
fig, ax = plt.subplots(figsize=(W, H + 0.25))
bot = np.zeros(4)
for comp, lab, c in [("alpha_I", r"Instability ($\alpha\tilde I$)", "#2a78d6"), ("beta_D", r"Drift ($\beta\tilde D$)", "#eb6834"),
                     ("gamma_W", r"Disagreement ($\gamma\tilde W$)", "#1baf7a")]:
    v = np.array([R["tdi_components"][s][comp] for s in STREAMS])
    ax.bar(range(4), v, bottom=bot, color=c, width=0.55, label=lab, edgecolor="white", linewidth=1)
    bot += v
ax.set_xticks(range(4)); ax.set_xticklabels(["Vib. (H)", "Vib. (V)", "Temp.", "Fused"]); ax.set_ylabel("Mean TDI contribution")
ax.grid(axis="x", visible=False); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, borderaxespad=0, fontsize=6.5, handlelength=1.5, columnspacing=0.9)
ax.set_ylim(0, bot.max() * 1.1)
FIGDATA["stack"] = {comp: [R["tdi_components"][s][comp] for s in STREAMS] for comp in ["alpha_I", "beta_D", "gamma_W"]}
fig.tight_layout(pad=0.3); fig.savefig("figs/stack.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# window sensitivity
fig, ax = plt.subplots(figsize=(W, H + 0.35))
ks = sorted(sens)
for s in STREAMS:
    ax.plot(ks, [sens[k][s] for k in ks], color=COL[s], ls=LS[s], marker="o", ms=3, label=LAB[s])
ax.set_xlabel(r"Window length $k$ (snapshots, 10 s each)"); ax.set_ylabel("Mean TDI"); top_legend(ax)
FIGDATA["sens"] = {s: [sens[k][s] for k in ks] for s in STREAMS}
fig.tight_layout(pad=0.3); fig.savefig("figs/sens.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# case study: Bearing2_6 time series
b = "Bearing2_6"; g = M[M.bearing == b].copy(); hrs = g.t / 3600
fig, axs = plt.subplots(3, 1, figsize=(W, 3.7), sharex=True)
axs[0].plot(hrs, g.T_raw.clip(upper=400), color="#1baf7a", lw=0.8)
axs[0].set_ylabel("Temp. (°C)\nraw, clipped at 400", fontsize=7)
roll = lambda c: g[c].rolling(60, min_periods=1).mean()
for (i, j) in PAIRS:
    axs[1].plot(hrs, roll(f"D_{i}_{j}"), color=PC[(i, j)][0], ls=PC[(i, j)][1], label=PL[(i, j)])
axs[1].set_ylabel("Disagreement\n(10-min mean)", fontsize=7); axs[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6, borderaxespad=0, handlelength=2.2, columnspacing=0.8)
axs[2].plot(hrs, roll("TDI_fused"), color="#333", label="Fused TDI")
axs[2].plot(hrs, (g.pred_fused == g.y).rolling(60, min_periods=1).mean(), color="#2a78d6", ls="--", label="Fused accuracy")
axs[2].set_ylabel("10-min mean", fontsize=7); axs[2].set_xlabel("Time (hours)"); axs[2].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6, borderaxespad=0)
FIGDATA["case"] = {"hours": hrs.tolist(), "temp_raw": g.T_raw.tolist(), **{f"D_{i}_{j}": roll(f"D_{i}_{j}").tolist() for i, j in PAIRS},
                   "TDI_fused": roll("TDI_fused").tolist(), "acc_fused": (g.pred_fused == g.y).rolling(60, min_periods=1).mean().tolist(), "eol_h": float(g.t[g.y == 1].min() / 3600)}
eol = g.t[g.y == 1].min() / 3600
for a in axs: a.axvspan(eol, hrs.max(), color="#ddd", alpha=0.5, lw=0)
fig.tight_layout(pad=0.3, h_pad=0.9); fig.savefig("figs/case.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)
json.dump(FIGDATA, open("figdata.json", "w"))
print(json.dumps({k: R[k] for k in ["majority_baseline_acc", "auroc_eol", "mann_kendall_summary", "tdi_first_last_decile",
                                    "conf_first_last_decile", "disagreement_first_last_decile", "window_sensitivity"]}, indent=1))
print(json.dumps(R["early_late_conf"], indent=1)); print(json.dumps(R["early_late_disagreement"], indent=1))
print(json.dumps(R["table2"], indent=1)); print(json.dumps(R["tdi_components"], indent=1))
print(json.dumps({s: {k: v for k, v in R["acc"][s].items() if k != "per_bearing_acc"} for s in STREAMS}, indent=1))
print(json.dumps(R["case_studies"], indent=1))
