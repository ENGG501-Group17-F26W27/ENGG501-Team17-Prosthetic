# Replay a recorded trial through the live classifier, chunk by chunk, as if it were streaming
import argparse
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from prosthetic.dataset import DROP, REST, WRIST
from prosthetic.delsys_csv import emg_all, load_trigno_csv
from prosthetic.labeling import read_labels
from prosthetic.realtime import MODELS, GestureClassifier, train

ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", default=["Trial_2"])
ap.add_argument("--test", default="Trial_3")
ap.add_argument("--model", choices=sorted(MODELS), default="svm")
ap.add_argument("--load", help="use a saved model instead of training one")
ap.add_argument("--features", default="td_tdpsd")
ap.add_argument("--win-ms", type=float, default=200)
ap.add_argument("--vote", type=int, default=4, help="majority vote over this many predictions")
ap.add_argument("--reject-below", type=float, default=0.0, help="confidence below this counts as rest")
ap.add_argument("--chunk-ms", type=float, default=25, help="how much EMG arrives per push")
ap.add_argument("--no-show", action="store_true")
args = ap.parse_args()
if args.no_show:
    matplotlib.use("Agg")

clf = GestureClassifier.load(args.load) if args.load else train(
    args.train, args.model, features=args.features, win_ms=args.win_ms,
    vote=args.vote, reject_below=args.reject_below)
merge_wrist = any(c.endswith("_or_down") for c in clf.classes)

X, fs, names = emg_all(load_trigno_csv(f"data/raw/{args.test}.csv"))
assert names == clf.channel_names, "channel order differs from training"
relabel = {**REST, **(WRIST if merge_wrist else {})}
segs = [(s, e, relabel.get(l, l)) for s, e, l in read_labels(f"data/labels/{args.test}_labels.csv")
        if l not in DROP]

chunk = max(1, int(round(fs * args.chunk_ms / 1000)))
t_out, raw, smooth, conf, cost = [], [], [], [], []
for i in range(0, len(X), chunk):
    t0 = time.perf_counter()
    p = clf.push(X[i:i + chunk])
    cost.append(time.perf_counter() - t0)
    if p:
        t_out.append((i + chunk) / fs); raw.append(p.raw); smooth.append(p.gesture); conf.append(p.confidence)
t_out = np.array(t_out)

win_s = clf.win / fs
known = set(clf.classes)
skipped = sorted({l for *_, l in segs} - known)
segs = [sg for sg in segs if sg[2] in known]     # classes the model was never trained on can't be scored
# Score only predictions whose whole window lies inside one labelled segment
truth = np.full(len(t_out), "", dtype=object)
for s, e, l in segs:
    truth[(t_out - win_s >= s) & (t_out <= e)] = l
m = truth != ""
truth = truth.astype(str)
ba_raw = balanced_accuracy_score(truth[m], np.array(raw)[m])
ba_s = balanced_accuracy_score(truth[m], np.array(smooth)[m])
# Reaction time: from movement onset until the smoothed output first shows the right gesture
delays = []
for s, e, l in segs:
    if l == "rest":
        continue
    hit = np.flatnonzero((t_out >= s) & (t_out <= e + 0.5) & (np.array(smooth) == l))
    delays.append(t_out[hit[0]] - s if len(hit) else np.nan)
delays = np.array(delays)
flips = lambda seq: int(np.sum(np.array(seq[1:]) != np.array(seq[:-1])))
print(f"train {'+'.join(args.train) if not args.load else args.load} -> replay {args.test} "
      f"({args.model if not args.load else 'loaded'}, {len(t_out)} predictions)")
if skipped:
    print(f"not scored (not in the model's classes): {', '.join(skipped)}")
print(f"balanced accuracy (windows fully inside a movement or rest): raw {ba_raw:.3f} | "
      f"smoothed (vote of {clf.vote}) {ba_s:.3f}")
print(f"movements recognised: {np.isfinite(delays).sum()}/{len(delays)}, median reaction time "
      f"{np.nanmedian(delays) * 1000:.0f} ms after onset")
print(f"output changes over the whole recording: raw {flips(raw)} | smoothed {flips(smooth)}")
print(f"time per push ({args.chunk_ms:.0f} ms of EMG): median {np.median(cost) * 1000:.2f} ms, "
      f"max {np.max(cost) * 1000:.2f} ms")

classes = sorted(set(clf.classes))
yi = lambda seq: [classes.index(c) for c in seq]
fig, ax = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
for s, e, l in segs:
    ax[0].plot([s, e], [classes.index(l)] * 2, color="k", lw=6, alpha=0.25, solid_capstyle="butt")
ax[0].plot(t_out, yi(raw), ".", ms=2, color="tab:gray", label="raw")
ax[0].plot(t_out, yi(smooth), "-", lw=1, color="tab:blue", label="smoothed")
ax[0].set_yticks(range(len(classes)), classes); ax[0].legend(loc="upper right")
ax[0].set_title(f"Live replay of {args.test}: grey bars = true label, blue = classifier output")
ax[1].plot(t_out, conf, lw=0.6); ax[1].set_ylabel("confidence"); ax[1].set_xlabel("time (s)")
for a in ax:
    a.grid(alpha=0.3)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig(f"figures/live_replay_{args.test}.png", dpi=120)
if not args.no_show:
    plt.show()
