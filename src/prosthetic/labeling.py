# Generated labels for first test, change when actual tests are being used
import csv

import numpy as np
from scipy.ndimage import uniform_filter1d


def _alternate(a, b, n):
    return [a if i % 2 == 0 else b for i in range(n)]

PROTOCOL_TRIAL1 = (
    ["pinch_index"] * 4 + ["pinch_middle"] * 4 + ["pinch_ring"] * 4 + ["pinch_pinky"] * 4
    + _alternate("wrist_left", "wrist_right", 6)
    + _alternate("wrist_up", "wrist_down", 6)
    + _alternate("pronate", "supinate", 6)
)


def activity_level(X, fs, win_ms=100):
    """One 0..~1 'how active is the arm' value per sample, averaged over channels."""
    n = max(1, int(fs * win_ms / 1000))
    env = np.sqrt(uniform_filter1d(X ** 2, size=n, axis=0))  # Moving RMS per channel
    lo, hi = np.percentile(env, 10, axis=0), np.percentile(env, 95, axis=0)
    return np.clip((env - lo) / np.maximum(hi - lo, 1e-12), 0, 1.5).mean(axis=1)


def detect_bursts(act, fs, thr=0.25, min_len_s=0.10, min_gap_s=0.10):
    edges = np.diff((act > thr).astype(int), prepend=0, append=0)
    merged = []
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if merged and (s - merged[-1][1]) / fs < min_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s / fs, e / fs) for s, e in merged if (e - s) / fs >= min_len_s]


def label_by_order(bursts, protocol):
    ok = len(bursts) == len(protocol)
    return [(s, e, protocol[i] if ok else "?") for i, (s, e) in enumerate(bursts)]


def write_labels(path, segments):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["start_s", "end_s", "label"])
        w.writerows([[f"{s:.3f}", f"{e:.3f}", lab] for s, e, lab in segments])


def read_labels(path):
    with open(path, newline="") as f:
        return [(float(r["start_s"]), float(r["end_s"]), r["label"]) for r in csv.DictReader(f)]