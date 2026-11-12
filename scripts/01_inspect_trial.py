# Plot Trigno CSV export and detect bursts
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np 

from prosthetic.config import EMG_ORDER
from prosthetic.delsys_csv import emg_matrix, load_trigno_csv
from prosthetic.features import preprocess
from prosthetic.labeling import (PROTOCOL_TRIAL1, activity_level, detect_bursts,
                                 label_by_order, write_labels)

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--thr", type=float, default=0.25, help="burst threshold on the 0..1 activity level")
ap.add_argument("--min-len", type=float, default=0.10)
ap.add_argument("--min-gap", type=float, default=0.10)
args = ap.parse_args()

rec = load_trigno_csv(args.csv)
X, fs = emg_matrix(rec, EMG_ORDER)
X = preprocess(X, fs)
act = activity_level(X, fs)
bursts = detect_bursts(act, fs, args.thr, args.min_len, args.min_gap)
segs = label_by_order(bursts, PROTOCOL_TRIAL1)

print(f"rate {fs:.1f} Hz | {len(X)/fs:.1f} s | detected {len(bursts)} bursts, protocol expects {len(PROTOCOL_TRIAL1)}")
if len(bursts) != len(PROTOCOL_TRIAL1):
    print("Count mismatch -> labels written as '?'. Adjust --thr / --min-gap, or edit the label CSV by hand.")

# Supination/Pronation through gyro
rot = [i for i, s in enumerate(segs) if s[2] in ("pronate", "supinate")]
print("\nGyro speed (deg/s) during pronate/supinate vs other bursts:")
for sid, sig in rec.sensors.items():
    if "GYRO X" not in sig:
        continue
    t = sig["GYRO X"].t
    speed = np.sqrt(sum(sig[f"GYRO {a}"].x[: len(t)] ** 2 for a in "XYZ"))
    def mean_in(idx):
        m = np.zeros(len(t), bool)
        for i in idx:
            m |= (t >= segs[i][0]) & (t <= segs[i][1])
        return speed[m].mean() if m.any() else float("nan")
    a, b = mean_in(rot), mean_in([i for i in range(len(segs)) if i not in rot])
    print(f"  sensor {sid:>2}: rotation {a:7.1f} | other {b:7.1f} | ratio {a / b:4.2f}")

out = Path("data/labels") / (Path(args.csv).stem + "_labels.csv")
out.parent.mkdir(parents=True, exist_ok=True)
write_labels(out, segs)
print(f"\nwrote {out}")

fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
t = np.arange(len(X)) / fs
for c, sid in enumerate(EMG_ORDER):
    ax[0].plot(t, np.abs(X[:, c]) + c * 0.6, lw=0.5, label=f"sensor {sid}")
ax[0].set_ylabel("|EMG| mV (offset per sensor)"); ax[0].legend(loc="upper right", ncol=5)
for sid, sig in rec.sensors.items():
    if "GYRO X" in sig:
        tt = sig["GYRO X"].t
        ax[1].plot(tt, np.sqrt(sum(sig[f"GYRO {a}"].x[: len(tt)] ** 2 for a in "XYZ")), lw=0.7, label=f"sensor {sid}")
ax[1].set_ylabel("gyro speed (deg/s)"); ax[1].legend(loc="upper right", ncol=5)
ax[2].plot(t, act, lw=0.7); ax[2].axhline(args.thr, color="r", ls="--"); ax[2].set_ylabel("activity level")
for i, (s, e, lab) in enumerate(segs):
    for a in ax:
        a.axvspan(s, e, color="tab:orange", alpha=0.2)
    ax[2].text((s + e) / 2, 1.35, str(i + 1), ha="center", fontsize=8)
ax[2].set_xlabel("time (s)")
from matplotlib.ticker import MultipleLocator
ax[2].xaxis.set_major_locator(MultipleLocator(1))
ax[2].xaxis.set_minor_locator(MultipleLocator(0.1))
for a in ax:
    a.grid(True, which="both", alpha=0.3)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig(f"figures/{Path(args.csv).stem}_bursts.png", dpi=130)
plt.show()