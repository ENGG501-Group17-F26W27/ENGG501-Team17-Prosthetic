# Label Trial_2 / Trial_3 (2026-11-12 setup, 13 EMG channels) by protocol blocks
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

from prosthetic.delsys_csv import emg_all, load_trigno_csv
from prosthetic.features import preprocess
from prosthetic.labeling import (BLOCKS_TRIAL2, BLOCKS_TRIAL3, activity_level, detect_bursts,
                                 find_single_rotation, label_by_blocks, label_rests,
                                 rotation_blocks, write_labels)

PROTOCOLS = {"full": BLOCKS_TRIAL2, "short": BLOCKS_TRIAL3}   # full = Trial_2 list, short = TEST #2
DEFAULT_PROTOCOL = {"Trial_2": "full", "Trial_3": "short"}

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--thr", type=float, default=0.25, help="burst threshold on the 0..1 activity level")
ap.add_argument("--min-len", type=float, default=0.10)
ap.add_argument("--min-gap", type=float, default=0.15)
ap.add_argument("--min-rest", type=float, default=2.0, help="gap (s) that separates protocol blocks")
ap.add_argument("--protocol", choices=sorted(PROTOCOLS),
                help="which gesture list was recorded (needed for new recordings)")
ap.add_argument("--no-show", action="store_true")
args = ap.parse_args()
if args.no_show:
    matplotlib.use("Agg")

stem = Path(args.csv).stem
protocol = args.protocol or DEFAULT_PROTOCOL.get(stem)
if protocol is None:
    raise SystemExit("New recording: say which list was done, e.g. --protocol short")
rec = load_trigno_csv(args.csv)
X, fs, names = emg_all(rec)
X = preprocess(X, fs)
act = activity_level(X, fs)
bursts = detect_bursts(act, fs, args.thr, args.min_len, args.min_gap)
segs, report = label_by_blocks(bursts, PROTOCOLS[protocol], args.min_rest, X=X, fs=fs)

# Rotation (pronate / supinate) blocks come from the gyro, after the last EMG block
rot = [r for r in rotation_blocks(rec) if r[1] - r[0] > 0.3]
emg_end = max((e for _, e, _ in segs), default=0)
for s, e in rot:
    if s > emg_end:
        segs.append((s, e, "supinate/pronate"))
        report.append(f"{'supinate/pronate (gyro)':<28} {s:6.1f}-{e:6.1f} s")

# The single "pronate and rest" sits between the left/right and down/up wrist blocks
lr_end = max((e for _, e, l in segs if l in ("wrist_left", "wrist_right", "wrist_left/wrist_right")), default=None)
du_start = min((s for s, _, l in segs if l in ("wrist_down", "wrist_up", "wrist_down/wrist_up")), default=None)
pron = find_single_rotation(rec, lr_end, du_start) if lr_end and du_start else None
if pron:
    segs.append((*pron, "pronate"))
    report.append(f"{'pronate (gyro)':<28} {pron[0]:6.1f}-{pron[1]:6.1f} s")
else:
    report.append("pronate: not found between the wrist blocks")

rests = label_rests(segs, len(X) / fs, pronated_from_s=pron[1] if pron else None)
segs += rests
report.append(f"{'rest':<28} {len(rests)} periods, {sum(e - s for s, e, _ in rests):.1f} s in total "
              f"({sum(l == 'rest_pronated' for *_, l in rests)} pronated)")

print(f"{stem}: {len(X)/fs:.1f} s, {X.shape[1]} EMG channels at {fs:.1f} Hz, {len(bursts)} bursts")
print("\n".join(report))

out = Path("data/labels") / f"{stem}_labels.csv"
out.parent.mkdir(parents=True, exist_ok=True)
write_labels(out, sorted(segs))
print(f"wrote {out}")

fig, ax = plt.subplots(3, 1, figsize=(18, 10), sharex=True)
t = np.arange(len(X)) / fs
env = np.sqrt(uniform_filter1d(X ** 2, int(fs * 0.1), axis=0))
for c in range(X.shape[1]):
    ax[0].plot(t, env[:, c] / np.percentile(env[:, c], 95) + c, lw=0.5)
ax[0].set_yticks(range(len(names)), names, fontsize=7)
ax[0].set_ylabel("EMG envelope (per channel)")
for sid, sig in rec.sensors.items():
    if "GYRO X" in sig:
        tt = sig["GYRO X"].t
        ax[1].plot(tt, np.sqrt(sum(sig[f"GYRO {a}"].x[: len(tt)] ** 2 for a in "XYZ")), lw=0.6, label=str(sid))
ax[1].set_ylabel("gyro speed (deg/s)"); ax[1].legend(loc="upper left", ncol=7, fontsize=7)
ax[2].plot(t, act, lw=0.7); ax[2].axhline(args.thr, color="r", ls="--")
ax[2].set_ylabel("activity level"); ax[2].set_xlabel("time (s)")
for s, e, lab in segs:
    for a in ax:
        a.axvspan(s, e, color="tab:green" if lab.startswith("rest") else "tab:orange", alpha=0.2)
    ax[2].text((s + e) / 2, 1.3, lab.replace("wrist_", "").replace("_", " "), ha="center", fontsize=6, rotation=60)
for a in ax:
    a.grid(True, alpha=0.3)
Path("figures").mkdir(exist_ok=True)
fig.tight_layout(); fig.savefig(f"figures/{stem}_blocks.png", dpi=110)
if not args.no_show:
    plt.show()
