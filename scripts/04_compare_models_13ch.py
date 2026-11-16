# SVM vs RF vs LDA on the 13-channel trials (Trial_2, Trial_3), within each trial and pooled
import argparse
from pathlib import Path

import matplotlib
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

from prosthetic.dataset import trial_windows

ap = argparse.ArgumentParser()
ap.add_argument("trials", nargs="*", default=["Trial_2", "Trial_3"])
ap.add_argument("--keep-posture", action="store_true", help="keep rest_perpendicular / rest_pronated apart")
ap.add_argument("--merge-wrist", action="store_true", help="merge left with down and right with up")
ap.add_argument("--cross-trial", action="store_true",
                help="also train on each trial and test on each other trial (shared classes only)")
ap.add_argument("--no-show", action="store_true")
args = ap.parse_args()
if args.no_show:
    matplotlib.use("Agg")


def models():
    return {
        "LDA": LinearDiscriminantAnalysis(),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced")),
        "RF": RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0),
    }


def evaluate(title, F, y, groups):
    print(f"\n=== {title}: {len(y)} windows, {len(set(groups))} segments, {len(set(y))} classes")
    print("   ", pd.Series(y).value_counts().to_dict())
    best = None
    for name, m in models().items():
        # Leave-one-segment-out: every window of a repetition is predicted by a model that never saw it
        pred = cross_val_predict(m, F, y, groups=groups, cv=LeaveOneGroupOut(), n_jobs=-1)
        ba = balanced_accuracy_score(y, pred)
        print(f"  {name}: accuracy {accuracy_score(y, pred):.3f} | balanced accuracy {ba:.3f}")
        if best is None or ba > best[1]:
            best = (name, ba, pred)
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(best[2], name="pred"))
    print(f"  confusion matrix for {best[0]} (rows = true, cols = predicted):")
    print("  " + cm.to_string().replace("\n", "\n  "))
    return best, cm


data, offset = {}, 0
for stem in args.trials:
    F, y, g, names = trial_windows(stem, offset, args.keep_posture, args.merge_wrist)
    offset = g.max() + 1
    data[stem] = (F, y, g)

results = {}
for stem, (F, y, g) in data.items():
    results[stem] = evaluate(stem, F, y, g)
if len(data) > 1:
    F = np.vstack([d[0] for d in data.values()])
    y = np.concatenate([d[1] for d in data.values()])
    g = np.concatenate([d[2] for d in data.values()])
    results["pooled"] = evaluate(" + ".join(data) + " pooled", F, y, g)

if args.cross_trial and len(data) > 1:
    for tr, (Ftr, ytr, _) in data.items():
        for te, (Fte, yte, _) in data.items():
            if tr == te:
                continue
            shared = sorted(set(ytr) & set(yte))
            mtr, mte = np.isin(ytr, shared), np.isin(yte, shared)
            print(f"\n=== train {tr} -> test {te}: {len(shared)} shared classes, "
                  f"{mtr.sum()} train / {mte.sum()} test windows")
            best = None
            for name, m in models().items():
                pred = m.fit(Ftr[mtr], ytr[mtr]).predict(Fte[mte])
                ba = balanced_accuracy_score(yte[mte], pred)
                print(f"  {name}: accuracy {accuracy_score(yte[mte], pred):.3f} | balanced accuracy {ba:.3f}")
                if best is None or ba > best[1]:
                    best = (name, ba, pred)
            cm = pd.crosstab(pd.Series(yte[mte], name="true"), pd.Series(best[2], name="pred"))
            print(f"  confusion matrix for {best[0]}:")
            print("  " + cm.to_string().replace("\n", "\n  "))
            results[f"{tr}_to_{te}"] = (best, cm)

Path("figures").mkdir(exist_ok=True)
for key, ((name, ba, _), cm) in results.items():
    norm = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(0.6 * len(cm.columns) + 3, 0.5 * len(cm) + 2))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm)), cm.index)
    for i in range(len(cm)):
        for j in range(len(cm.columns)):
            ax.text(j, i, f"{norm.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="w" if norm.values[i, j] > 0.5 else "k")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{key}: {name}, balanced accuracy {ba:.2f}")
    fig.tight_layout(); fig.savefig(f"figures/confusion_{key}.png", dpi=120)
if not args.no_show:
    plt.show()
