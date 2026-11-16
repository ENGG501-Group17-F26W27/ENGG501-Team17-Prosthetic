# Which EMG channels / sensors matter? Backward elimination scored on cross-trial accuracy
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prosthetic.dataset import feature_columns, trial_windows

ap = argparse.ArgumentParser()
ap.add_argument("--no-merge-wrist", action="store_true", help="keep left/down and right/up apart")
ap.add_argument("--no-show", action="store_true")
args = ap.parse_args()
if args.no_show:
    matplotlib.use("Agg")

A = trial_windows("Trial_2", merge_wrist=not args.no_merge_wrist)
B = trial_windows("Trial_3", 1000, merge_wrist=not args.no_merge_wrist)
names = A[3]
n_ch = len(names)
shared = sorted(set(A[1]) & set(B[1]))
A = (A[0][np.isin(A[1], shared)], A[1][np.isin(A[1], shared)])
B = (B[0][np.isin(B[1], shared)], B[1][np.isin(B[1], shared)])
print(f"{n_ch} channels, {len(shared)} shared classes: {shared}")


def score(channels, model=LinearDiscriminantAnalysis):
    """Mean balanced accuracy of Trial_2 -> Trial_3 and Trial_3 -> Trial_2."""
    cols = feature_columns(channels, n_ch)
    out = []
    for (Ftr, ytr), (Fte, yte) in ((A, B), (B, A)):
        m = model().fit(Ftr[:, cols], ytr)
        out.append(balanced_accuracy_score(yte, m.predict(Fte[:, cols])))
    return float(np.mean(out))


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced"))


def backward(units):
    """Drop, one at a time, the unit whose removal hurts accuracy least. units: {name: [channels]}."""
    left = dict(units)
    path = [(list(left), score(sum(left.values(), [])))]
    while len(left) > 1:
        trials = {u: score(sum((c for k, c in left.items() if k != u), [])) for u in left}
        drop = max(trials, key=trials.get)
        del left[drop]
        path.append((list(left), trials[drop]))
        print(f"  drop {drop:<10} -> {len(left):>2} left, accuracy {trials[drop]:.3f}")
    return path


def single(units):
    return {u: score(c) for u, c in units.items()}


ch_units = {n.replace(":EMG ", ":"): [i] for i, n in enumerate(names)}
sensors = {}
for i, n in enumerate(names):
    sensors.setdefault(f"sensor {n.split(':')[0]}", []).append(i)

print(f"\nall channels: LDA {score(list(range(n_ch))):.3f} | SVM {score(list(range(n_ch)), svm):.3f}")
print("\nEach channel on its own (LDA):")
for u, v in sorted(single(ch_units).items(), key=lambda kv: -kv[1]):
    print(f"  {u:<6} {v:.3f}")
print("\nEach sensor on its own (LDA):")
for u, v in sorted(single(sensors).items(), key=lambda kv: -kv[1]):
    print(f"  {u:<10} {v:.3f}")

print("\nBackward elimination by channel (LDA):")
ch_path = backward(ch_units)
print("\nBackward elimination by sensor (LDA):")
s_path = backward(sensors)
print("\nSVM check on the sensor subsets:")
for kept, _ in s_path:
    print(f"  {len(kept)} sensors {', '.join(k.split()[1] for k in kept):<20} "
          f"SVM {score(sum((sensors[k] for k in kept), []), svm):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, path, title in ((ax[0], ch_path, "channels"), (ax[1], s_path, "sensors")):
    k = [len(p[0]) for p in path]
    a.plot(k, [p[1] for p in path], "o-")
    a.set_xlabel(f"{title} kept"); a.set_ylabel("cross-trial balanced accuracy (LDA)")
    a.set_ylim(0, 1); a.grid(alpha=0.3); a.invert_xaxis()
    for (kept, acc), prev in zip(path[1:], path):
        gone = (set(prev[0]) - set(kept)).pop()
        a.annotate(gone.replace("sensor ", "S"), (len(kept), acc), textcoords="offset points",
                   xytext=(0, -14), ha="center", fontsize=7)
    a.set_title(f"Dropping {title} one at a time (label = the one dropped)")
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig("figures/channel_ranking.png", dpi=120)
if not args.no_show:
    plt.show()
