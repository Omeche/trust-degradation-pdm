"""Model selection by leave-one-bearing-out cross-validation on the 4 TRAINING bearings only.
The held-out test bearings are never used here.

Reproduces the two findings reported in Section III-B of the paper:
  1. A three-stage health labeling (Healthy / Degrading / Critical by life fraction) is not
     learnable from four runs: balanced accuracy 0.34-0.51 (chance = 0.33) for every candidate.
  2. The binary end-of-life task is learnable from vibration with history features.
     Gradient-boosted trees give the best balanced accuracy for both vibration streams and are
     used for all three streams for consistency (for temperature, a random forest scores
     marginally higher: 0.539 vs 0.533).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from prep import load, labels_binary, labels_three_stage

CANDS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
    "rf50":   lambda: RandomForestClassifier(50, max_depth=6, class_weight="balanced", random_state=0, n_jobs=2),
    "hgb":    lambda: HistGradientBoostingClassifier(max_depth=4, max_iter=150, class_weight="balanced", random_state=0),
    "mlp":    lambda: make_pipeline(StandardScaler(), MLPClassifier((16,), alpha=1e-2, max_iter=800, random_state=0)),
}
d, BASE, FULL = load()
tr = d[d.split == "train"].copy()


def lobo(y, streams, models):
    for s, cols in streams.items():
        for name in models:
            accs, bals = [], []
            for b in tr.bearing.unique():
                a, v = tr.bearing != b, tr.bearing == b
                p = CANDS[name]().fit(tr.loc[a, cols], y[a]).predict(tr.loc[v, cols])
                accs.append(np.mean(p == y[v])); bals.append(balanced_accuracy_score(y[v], p))
            print(f"  {s:5s} {name:7s} acc {np.mean(accs):.3f}  balanced {np.mean(bals):.3f}")


print("Three-stage labels, per-snapshot features:")
lobo(labels_three_stage(tr), BASE, ["logreg", "rf50", "hgb", "mlp"])
print("Three-stage labels, with history features:")
lobo(labels_three_stage(tr), FULL, ["logreg", "rf50", "hgb"])
print("Binary end-of-life labels, with history features:")
lobo(labels_binary(tr), FULL, ["logreg", "rf50", "hgb"])
