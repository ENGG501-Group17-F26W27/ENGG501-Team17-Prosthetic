# Generated labels for first test, change when actual tests are being used
import csv

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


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


def split_alternating(X, fs, start_s, end_s, labels, min_sep_s=0.35, smooth_s=0.15):
    """Split a back-and-forth block (e.g. wrist left/right) into single movements.

    The two directions use opposite muscle groups, so inside the block the main
    principal component of the channel envelopes swings positive for one direction
    and negative for the other. Each swing becomes one movement. The direction that
    fires first is given labels[0]; every later movement is labelled by its sign
    (its muscle group), not just by alternation, so one missed movement does not
    shift the rest. Returns (segments, channel_weights).
    """
    i0, i1 = max(0, int(start_s * fs)), min(len(X), int(end_s * fs))
    env = np.sqrt(uniform_filter1d(X[i0:i1] ** 2, max(1, int(fs * 0.1)), axis=0))
    env = env / np.maximum(np.percentile(env, 95, axis=0), 1e-12)
    env = env - env.mean(axis=0)
    w = np.linalg.svd(env, full_matrices=False)[2][0]
    score = uniform_filter1d(env @ w, max(1, int(fs * smooth_s)))
    prom = 0.25 * np.percentile(np.abs(score), 99)
    dist = max(1, int(fs * min_sep_s))
    peaks = sorted([(p, 1) for p in find_peaks(score, prominence=prom, distance=dist)[0]]
                   + [(p, -1) for p in find_peaks(-score, prominence=prom, distance=dist)[0]])
    if not peaks:
        return [], w
    first_sign = peaks[0][1]
    segs = []
    for p, sign in peaks:
        lim = 0.3 * abs(score[p])
        a = p
        while a > 0 and sign * score[a - 1] > lim:
            a -= 1
        b = p
        while b < len(score) - 1 and sign * score[b + 1] > lim:
            b += 1
        lab = labels[0] if sign == first_sign else labels[1]
        segs.append(((i0 + a) / fs, (i0 + b) / fs, lab))
    return segs, w


def label_by_blocks(bursts, block_protocol, min_rest_s=2.0, min_block_bursts=2, X=None, fs=None):
    """Label bursts block by block.

    Blocks with fewer than min_block_bursts bursts are dropped as stray movements.
    If a block's burst count matches the protocol, each burst gets its own label
    (alternating where the block has two). Otherwise the whole block is one segment
    labelled with the joined block name, e.g. "wrist_left/wrist_right". If X and fs are
    given, two-direction blocks are instead split with split_alternating. Returns (segments, report) with report lines per block.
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
        elif X is not None and len(labels) == 2:
            split, _ = split_alternating(X, fs, b[0][0] - 0.3, b[-1][1] + 0.3, labels)
            segs += split
            report.append(f"{name:<28} {b[0][0]:6.1f}-{b[-1][1]:6.1f} s  {len(b)}/{reps} bursts, "
                          f"split by muscle group into {len(split)}/{reps} movements")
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


def find_single_rotation(rec, after_s, before_s, speed_thr=40.0):
    """The one-off "pronate and rest" movement: the longest stretch of fast gyro
    rotation between two blocks (after_s..before_s). Returns (start, end) or None."""
    cands = [(s, e) for s, e in rotation_blocks(rec, speed_thr, min_gap_s=0.3)
             if after_s < s and e < before_s]
    return max(cands, key=lambda r: r[1] - r[0]) if cands else None


def label_rests(segs, duration_s, pronated_from_s=None, guard_s=0.3, min_len_s=1.5, start_s=0.5):
    """Label the quiet gaps between movements as rest.

    Only gaps of at least min_len_s (after trimming guard_s off both ends) count, so the
    short pauses between repetitions inside a block are left unlabelled. Rests before
    pronated_from_s are "rest_perpendicular", rests after it are "rest_pronated".
    """
    edges = [(start_s - guard_s, start_s - guard_s)] + sorted((s, e) for s, e, _ in segs) \
        + [(duration_s, duration_s)]
    rests = []
    for (_, e0), (s1, _) in zip(edges, edges[1:]):
        a, b = e0 + guard_s, s1 - guard_s
        if b - a < min_len_s:
            continue
        pronated = pronated_from_s is not None and a >= pronated_from_s
        rests.append((a, b, "rest_pronated" if pronated else "rest_perpendicular"))
    return rests
