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

# Trial_2 / Trial_3 protocols (recorded 2026-11-12), as blocks of (label(s), repetitions).
# Each block is separated by a ~4 s rest. Alternating blocks list both labels in the
# order they were cued. Pronate / supinate barely show in EMG, so they are found from the gyro.
BLOCKS_TRIAL2 = [
    (("pinch_tripod",), 6),          # index / middle / thumb pinch
    (("ring_pinky_to_palm",), 6),
    (("grasp",), 6),
    (("fist",), 6),
    (("wrist_left", "wrist_right"), 12),
    # pronate once and rest 4 s (gyro only)
    (("wrist_down", "wrist_up"), 12),
    # supinate / pronate 12 times (gyro only)
]
BLOCKS_TRIAL3 = BLOCKS_TRIAL2[2:]   # TEST #2 skips the two finger blocks


def detect_blocks(bursts, min_rest_s=2.0):
    """Group bursts into blocks wherever the gap between bursts exceeds min_rest_s."""
    blocks = []
    for s, e in bursts:
        if blocks and s - blocks[-1][-1][1] < min_rest_s:
            blocks[-1].append((s, e))
        else:
            blocks.append([(s, e)])
    return blocks


def label_by_blocks(bursts, block_protocol, min_rest_s=2.0, min_block_bursts=2):
    """Label bursts block by block.

    Blocks with fewer than min_block_bursts bursts are dropped as stray movements.
    If a block's burst count matches the protocol, each burst gets its own label
    (alternating where the block has two). Otherwise the whole block is one segment
    labelled with the joined block name, e.g. "wrist_left/wrist_right", so it can still
    be used as a coarse class. Returns (segments, report) with report lines per block.
    """
    blocks = [b for b in detect_blocks(bursts, min_rest_s) if len(b) >= min_block_bursts]
    segs, report = [], []
    if len(blocks) != len(block_protocol):
        report.append(f"found {len(blocks)} blocks, protocol expects {len(block_protocol)}")
        return [(s, e, "?") for b in blocks for s, e in b], report
    for b, (labels, reps) in zip(blocks, block_protocol):
        name = "/".join(labels)
        if len(b) == reps:
            segs += [(s, e, labels[i % len(labels)]) for i, (s, e) in enumerate(b)]
            report.append(f"{name:<28} {b[0][0]:6.1f}-{b[-1][1]:6.1f} s  {len(b)}/{reps} bursts, labelled each")
        else:
            segs.append((b[0][0], b[-1][1], name))
            report.append(f"{name:<28} {b[0][0]:6.1f}-{b[-1][1]:6.1f} s  {len(b)}/{reps} bursts, labelled as one block")
    return segs, report


def rotation_blocks(rec, speed_thr=100.0, min_gap_s=2.0):
    """Find stretches of fast forearm rotation from the median gyro speed across sensors."""
    speeds, t0 = [], None
    for sig in rec.sensors.values():
        if "GYRO X" not in sig:
            continue
        t = sig["GYRO X"].t
        t0 = t if t0 is None or len(t) < len(t0) else t0
        speeds.append(np.sqrt(sum(sig[f"GYRO {a}"].x[: len(t)] ** 2 for a in "XYZ")))
    n = len(t0)
    sp = np.median(np.vstack([s[:n] for s in speeds]), axis=0)
    fast = t0[sp > speed_thr]
    if len(fast) == 0:
        return []
    out = [[fast[0], fast[0]]]
    for x in fast[1:]:
        if x - out[-1][1] < min_gap_s:
            out[-1][1] = x
        else:
            out.append([x, x])
    return [(float(s), float(e)) for s, e in out]
