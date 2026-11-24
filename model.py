"""Per-stream end-of-life classifiers and late fusion on PRONOSTIA.

Task: label 1 = last 10% of the bearing's life, 0 otherwise.
Train: the 4 Learning_set bearings. Test: the 9 held-out Full_Test_Set bearings.
Model family and features were chosen by leave-one-bearing-out CV on the
training bearings only (see model_selection.py).
Writes predictions.csv (one row per 10-s snapshot).
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from prep import load, labels_binary

d, BASE, STREAMS = load()
d["y"] = labels_binary(d)
tr = d[d.split == "train"]

probs = {}
for s, cols in STREAMS.items():
    m = HistGradientBoostingClassifier(max_depth=4, max_iter=150, class_weight="balanced", random_state=0).fit(tr[cols], tr.y)
    probs[s] = m.predict_proba(d[cols])
    nodes = sum(len(pr.nodes) for est in m._predictors for pr in est)
    print(f"{s}: {len(cols)} features, {nodes} tree nodes")

probs["fused"] = np.mean([probs[s] for s in STREAMS], axis=0)   # late fusion: mean of probability vectors
for s, p in probs.items():
    d[f"pred_{s}"] = p.argmax(1)
    d[f"conf_{s}"] = p.max(1)
    for k in range(2):
        d[f"p{k}_{s}"] = p[:, k]

keep = ["bearing", "split", "cond", "snap", "n_snap", "t", "life", "y", "T_raw", "T_temp", "zH_logrms", "zV_logrms"] + \
       [c for c in d.columns if c.startswith(("pred_", "conf_", "p0_", "p1_"))]
d[keep].to_csv("predictions.csv", index=False)

te = d[d.split == "test"]
print("\nTest set:")
for s in probs:
    p = te[f"pred_{s}"]
    print(f"  {s:6s} acc {np.mean(p == te.y):.3f}  bal {balanced_accuracy_score(te.y, p):.3f}  "
          f"F1 {f1_score(te.y, p):.3f}  mean conf {te[f'conf_{s}'].mean():.3f}")
print("  majority baseline acc", round(1 - te.y.mean(), 3))
