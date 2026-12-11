"""Reliability diagram (Fig. 2 of the paper) from predictions.csv: writes figs/reliability.pdf and the plotted values to
reliability_figdata.json.

Confidence is binned into ten equal-width bins on [0.5, 1]; each marker's area is proportional to
the share of that stream's test snapshots in the bin, so the crowded high-confidence bins dominate
and sparse bins recede. Markers are not joined: neighbouring bins can hold very different numbers of snapshots. Bins with fewer than 30 snapshots are left out.
"""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STREAMS = ["vibH", "vibV", "temp", "fused"]
COL = {"vibH": "#5b3a9e", "vibV": "#c22d5c", "temp": "#1baf7a", "fused": "#333333"}
MK = {"vibH": "o", "vibV": "s", "temp": "^", "fused": "D"}
LAB = {"vibH": "Vibration (H)", "vibV": "Vibration (V)", "temp": "Temperature", "fused": "Fused"}
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e0",
                     "grid.linewidth": 0.5, "axes.edgecolor": "#888", "legend.frameon": False, "legend.fontsize": 7})

te = pd.read_csv("predictions.csv").query("split == 'test' and snap >= 30")   # after the 5-min baseline period
edges = np.linspace(0.5, 1.0, 11)
PLOTTED = {}
fig, ax = plt.subplots(figsize=(3.4, 2.25))
ax.plot([0.5, 1], [0.5, 1], color="#999", lw=0.8, ls=(0, (1, 2)), zorder=1, label="Perfect calibration")
for s in STREAMS:
    conf = te[f"conf_{s}"].to_numpy(); correct = (te[f"pred_{s}"] == te.y).to_numpy()
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
    xs, ys, share = [], [], []
    for b in range(10):
        sel = idx == b
        if sel.sum() >= 30:
            xs.append(conf[sel].mean()); ys.append(correct[sel].mean()); share.append(sel.mean())
    PLOTTED[s] = {"conf": xs, "acc": ys, "share": share}
    ax.scatter(xs, ys, s=6 + 110 * np.array(share), color=COL[s], marker=MK[s], edgecolor="white",
               linewidth=0.4, zorder=3, label=LAB[s])
ax.set_xlabel("Mean confidence in bin"); ax.set_ylabel("Accuracy in bin")
ax.set_xlim(0.48, 1.02); ax.set_ylim(0, 1.04)
leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, borderaxespad=0, handletextpad=0.3,
                columnspacing=1.0, markerscale=1.0)
for h in leg.legend_handles:
    if hasattr(h, "set_sizes"):
        h.set_sizes([22])
fig.tight_layout(pad=0.3)
fig.savefig("figs/reliability.pdf", bbox_inches="tight", pad_inches=0.03)
json.dump(PLOTTED, open("reliability_figdata.json", "w"), default=float)
