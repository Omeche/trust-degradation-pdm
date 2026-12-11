"""Calibration logs for the TDI normalization, from the training bearings only.

Each of the four training bearings is predicted by per-stream models trained on the other three
(same model configuration as model.py), so the logs are out-of-fold, as a deployed monitor's
calibration runs would be. No test bearing is used. Writes calib_predictions.csv.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from prep import load, labels_binary
from trust import MODS

d, BASE, STREAMS = load()
d["y"] = labels_binary(d)
tr = d[d.split == "train"].copy()
out = []
for b in sorted(tr.bearing.unique()):
    fit, ev = tr[tr.bearing != b], tr[tr.bearing == b].copy()
    probs = {}
    for s in MODS:
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=150, class_weight="balanced", random_state=0)
        probs[s] = m.fit(fit[STREAMS[s]], fit.y).predict_proba(ev[STREAMS[s]])
    probs["fused"] = np.mean([probs[s] for s in MODS], axis=0)
    for s, p in probs.items():
        ev[f"pred_{s}"] = p.argmax(1); ev[f"conf_{s}"] = p.max(1); ev[f"p0_{s}"] = p[:, 0]; ev[f"p1_{s}"] = p[:, 1]
    out.append(ev)
keep = ["bearing", "split", "snap", "t", "life", "y"] + [c for c in out[0].columns if c.startswith(("pred_", "conf_", "p0_", "p1_"))]
pd.concat(out)[keep].to_csv("calib_predictions.csv", index=False)
print("wrote calib_predictions.csv:", sum(len(o) for o in out), "snapshots from", len(out), "training bearings")
