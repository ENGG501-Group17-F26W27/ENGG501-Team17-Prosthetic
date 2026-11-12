# SVM vs RF vs LDA generated test on first trial
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prosthetic.config import EMG_ORDER
from prosthetic.delsys_csv import emg_matrix, load_trigno_csv
from prosthetic.features import (N_FEATURES, channel_scale, preprocess, sliding_windows,
                                 window_features)
from prosthetic.labeling import read_labels

WIN_MS, STEP_MS = 150, 25
GUARD_S = 0.15
RELABEL = {}
FINGER_GROUPS = {"pinch_index": "pinch_index_middle", "pinch_middle": "pinch_index_middle",
                 "pinch_ring": "pinch_ring_pinky", "pinch_pinky": "pinch_ring_pinky"}

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("labels")
ap.add_argument("--group-fingers", action="store_true")
args = ap.parse_args()

rec = load_trigno_csv(args.csv)
X, fs = emg_matrix(rec, EMG_ORDER)
X = preprocess(X, fs)
Xn = X / channel_scale(X)

bursts = [(s, e, RELABEL.get(l, l)) for s, e, l in read_labels(args.labels)]
if args.group_fingers:
    bursts = [(s, e, FINGER_GROUPS.get(l, l)) for s, e, l in bursts]
if any(l == "?" for *_, l in bursts):
    print("Dropping bursts labelled '?' (fix the label CSV first for a real result).")
    bursts = [b for b in bursts if b[2] != "?"]

total = len(X) / fs
segs, prev = list(bursts), 0.0
for s, e, _ in bursts + [(total + GUARD_S, total + GUARD_S, "")]:
    g0, g1 = (prev + GUARD_S if prev else 0.0), min(s - GUARD_S, total)
    if g1 - g0 > WIN_MS / 1000:
        segs.append((g0, g1, "rest"))
    prev = e
segs.sort()

names = sorted({l for *_, l in segs}); lab = np.full(len(X), -1); grp = np.full(len(X), -1)
for g, (s, e, l) in enumerate(segs):
    lab[int(s * fs): int(e * fs)] = names.index(l)
    grp[int(s * fs): int(e * fs)] = g

w, starts, win = sliding_windows(Xn, fs, WIN_MS, STEP_MS)
ok = (grp[starts] >= 0) & (grp[starts] == grp[starts + win - 1])
F, y, groups = window_features(w[ok]), np.array(names)[lab[starts[ok]]], grp[starts[ok]]
print(f"{ok.sum()} windows | {len(set(groups))} segments | classes: {pd.Series(y).value_counts().to_dict()}")

models = {
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced")),
    "RF": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0),
    "LDA": LinearDiscriminantAnalysis(),
}
best, best_pred = None, None
for name, m in models.items():
    pred = cross_val_predict(m, F, y, groups=groups, cv=LeaveOneGroupOut())
    ba = balanced_accuracy_score(y, pred)
    print(f"{name}: accuracy {accuracy_score(y, pred):.3f} | balanced accuracy {ba:.3f}")
    if best is None or ba > best[1]:
        best, best_pred = (name, ba), pred
print(f"\nConfusion matrix for {best[0]} (rows = true, cols = predicted):")
print(pd.crosstab(pd.Series(y, name="true"), pd.Series(best_pred, name="pred")).to_string())

rf = models["RF"].fit(F, y)
imp = rf.feature_importances_.reshape(N_FEATURES, -1).sum(0)
print("\nRF importance per sensor:", {f"sensor {s}": round(float(v), 3) for s, v in zip(EMG_ORDER, imp)})

n_ch = len(EMG_ORDER)
heat = pd.DataFrame(F[:, :n_ch], columns=[f"S{s}" for s in EMG_ORDER]).groupby(y).mean()
fig, ax = plt.subplots(figsize=(7, 0.45 * len(heat) + 1.5))
ax.imshow(heat.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(n_ch), heat.columns); ax.set_yticks(range(len(heat)), heat.index)
for i in range(len(heat)):
    for j in range(n_ch):
        ax.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
ax.set_title("Mean MAV per class and sensor (normalised)")
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig("figures/class_by_sensor_mav.png", dpi=130)
plt.show()