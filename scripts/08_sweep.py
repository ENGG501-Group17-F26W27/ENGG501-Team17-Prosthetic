# Quick sweep: window length, feature sets, models. Scored on cross-trial balanced accuracy
# (train Trial_2 -> test Trial_3 and the reverse, averaged), shared classes, wrist merged.
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prosthetic.dataset import trial_windows
from prosthetic.features import (adaptive_td_features, ar_features, log_mav_features, rms_features,
                                 tdpsd_features, window_features)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["features", "models", "smoothing", "all"], default="all")
args = ap.parse_args()


def noise_level(Xn, fs=963):
    env = np.sqrt(uniform_filter1d(Xn ** 2, int(fs * 0.1), axis=0))
    return np.percentile(env, 10, axis=0)


FEATURES = {
    "TD (current)": lambda w, Xn: window_features(w),
    "TD adaptive thr": lambda w, Xn: adaptive_td_features(w, noise_level(Xn)),
    "TD + RMS": lambda w, Xn: np.hstack([window_features(w), rms_features(w)]),
    "TD + AR4": lambda w, Xn: np.hstack([window_features(w), ar_features(w)]),
    "TD + AR4 + RMS": lambda w, Xn: np.hstack([window_features(w), ar_features(w), rms_features(w)]),
    "TD + logMAV": lambda w, Xn: np.hstack([window_features(w), log_mav_features(w)]),
    "TD-PSD": lambda w, Xn: tdpsd_features(w),
    "TD + TD-PSD": lambda w, Xn: np.hstack([window_features(w), tdpsd_features(w)]),
    "TD adaptive + TD-PSD": lambda w, Xn: np.hstack([adaptive_td_features(w, noise_level(Xn)),
                                                     tdpsd_features(w)]),
}


def load(win_ms, feat):
    out = []
    for i, t in enumerate(["Trial_2", "Trial_3"]):
        F, y, _, _ = trial_windows(t, 1000 * i, merge_wrist=True, win_ms=win_ms, feature_fn=FEATURES[feat])
        out.append((F, y))
    shared = sorted(set(out[0][1]) & set(out[1][1]))
    return [(F[np.isin(y, shared)], y[np.isin(y, shared)]) for F, y in out]


def cross(model_fn, data):
    s = []
    for (Ftr, ytr), (Fte, yte) in ((data[0], data[1]), (data[1], data[0])):
        s.append(balanced_accuracy_score(yte, model_fn().fit(Ftr, ytr).predict(Fte)))
    return float(np.mean(s)), s


lda = lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
svm = lambda C=10, g="scale": make_pipeline(StandardScaler(), SVC(C=C, gamma=g, class_weight="balanced"))

if args.part in ("features", "all"):
    rows = []
    for win in (100, 150, 200, 250):
        for feat in FEATURES:
            data = load(win, feat)
            rows.append({"window_ms": win, "features": feat, "n_feat": data[0][0].shape[1],
                         "LDA": cross(lda, data)[0], "SVM": cross(svm, data)[0]})
            print(f"  {win} ms  {feat:<16} LDA {rows[-1]['LDA']:.3f}  SVM {rows[-1]['SVM']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("figures/sweep_features.csv", index=False)
    print("\nSVM, rows = features, cols = window (ms):")
    print(df.pivot(index="features", columns="window_ms", values="SVM").round(3).to_string())
    print("\nLDA (shrinkage), rows = features, cols = window (ms):")
    print(df.pivot(index="features", columns="window_ms", values="LDA").round(3).to_string())

if args.part in ("models", "all"):
    import os
    win = int(os.environ.get("SWEEP_WIN", 150)); feat = os.environ.get("SWEEP_FEAT", "TD (current)")
    data = load(win, feat)
    print(f"\nModels on {feat}, {win} ms windows:")
    models = {
        "LDA (plain)": lambda: LinearDiscriminantAnalysis(),
        "LDA (shrinkage)": lda,
        "kNN k=5": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "kNN k=15": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
        "RF": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
        "MLP (64,32)": lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3,
                                                                          max_iter=600, random_state=0)),
    }
    for C in (1, 10, 100):
        for g in ("scale", 0.003, 0.03):
            models[f"SVM C={C} gamma={g}"] = (lambda C=C, g=g: svm(C, g))
    rows = []
    for name, fn in models.items():
        t0 = time.perf_counter()
        m, (a, b) = cross(fn, data)
        rows.append((name, m, a, b, time.perf_counter() - t0))
        print(f"  {name:<26} {m:.3f}  (2->3 {a:.3f}, 3->2 {b:.3f})  {rows[-1][4]:.1f}s", flush=True)

if args.part in ("smoothing", "all"):
    # Live replay with the default live model: how vote length and confidence rejection
    # trade accuracy, false movements and reaction time.
    from prosthetic.dataset import DROP, REST, WRIST
    from prosthetic.delsys_csv import emg_all, load_trigno_csv
    from prosthetic.labeling import read_labels
    from prosthetic.realtime import GestureClassifier, train

    def replay(clf, test):
        X, fs, _ = emg_all(load_trigno_csv(f"data/raw/{test}.csv"))
        segs = [(s, e, {**REST, **WRIST}.get(l, l)) for s, e, l in read_labels(f"data/labels/{test}_labels.csv")
                if l not in DROP and {**REST, **WRIST}.get(l, l) in clf.classes]
        t, out = [], []
        for i in range(0, len(X), clf.step):
            p = clf.push(X[i:i + clf.step])
            if p:
                t.append((i + clf.step) / fs); out.append(p.gesture)
        t, out = np.array(t), np.array(out)
        truth = np.full(len(t), "", dtype=object)
        for s, e, l in segs:
            truth[(t - clf.win / fs >= s) & (t <= e)] = l
        m = truth != ""
        ba = balanced_accuracy_score(truth[m].astype(str), out[m])
        rest_m = truth == "rest"
        false_move = float(np.mean(out[rest_m] != "rest"))      # hand moves while user is resting
        delays = []
        for s, e, l in segs:
            if l != "rest":
                hit = np.flatnonzero((t >= s) & (t <= e + 0.5) & (out == l))
                delays.append(t[hit[0]] - s if len(hit) else np.nan)
        return ba, false_move, np.isfinite(delays).mean(), np.nanmedian(delays) * 1000

    rows = []
    for tr, te in (("Trial_2", "Trial_3"), ("Trial_3", "Trial_2")):
        base = train([tr], "svm")
        for vote in (1, 4, 8, 12):
            for rej in (0.0, 0.5, 0.6, 0.7, 0.8):
                clf = GestureClassifier(base.model, base.channel_names, base.scale, base.fs,
                                        win_ms=base.win * 1000 / base.fs, vote=vote,
                                        features=base.features, reject_below=rej)
                ba, fm, rec, rt = replay(clf, te)
                rows.append({"direction": f"{tr[-1]}->{te[-1]}", "vote": vote, "reject_below": rej,
                             "bal_acc": ba, "false_move_in_rest": fm, "moves_recognised": rec,
                             "reaction_ms": rt})
    df = pd.DataFrame(rows).groupby(["vote", "reject_below"]).mean(numeric_only=True).round(3)
    df.to_csv("figures/sweep_smoothing.csv")
    print("\nLive replay, averaged over both directions:")
    print(df.to_string())
