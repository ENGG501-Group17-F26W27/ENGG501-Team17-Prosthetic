# Windowed features + labels for the 13-channel trials (Trial_2, Trial_3)
import numpy as np

from .delsys_csv import emg_all, load_trigno_csv
from .features import channel_scale, preprocess, sliding_windows, window_features
from .labeling import read_labels

WIN_MS, STEP_MS = 150, 25
# Gyro-only movements: their EMG looks like rest, so they are left out by default
DROP = {"supinate/pronate", "pronate"}
REST = {"rest_perpendicular": "rest", "rest_pronated": "rest"}
# Left/right (hand perpendicular) and down/up (hand pronated) are the same wrist flexion and
# extension in two forearm postures, and they use the same muscle groups.
WRIST = {"wrist_left": "wrist_left_or_down", "wrist_down": "wrist_left_or_down",
         "wrist_right": "wrist_right_or_up", "wrist_up": "wrist_right_or_up"}


def trial_windows(stem, group_offset=0, keep_posture=False, merge_wrist=False,
                  win_ms=WIN_MS, step_ms=STEP_MS, return_scale=False, feature_fn=None):
    """Load data/raw/<stem>.csv and data/labels/<stem>_labels.csv.

    Returns (F, y, groups, names): one feature row per window that lies fully inside a
    labelled segment, its label, its segment id (offset by group_offset), and channel names.
    Feature columns are [MAV, WL, ZC, SSC] blocks, each with one column per channel.
    With return_scale=True, the per-channel gain used for normalisation is returned too.
    feature_fn(windows, Xn) can replace the default Hudgins features.
    """
    rec = load_trigno_csv(f"data/raw/{stem}.csv")
    X, fs, names = emg_all(rec)
    X = preprocess(X, fs)
    scale = channel_scale(X)
    Xn = X / scale                  # per-trial gain normalisation
    relabel = {**({} if keep_posture else REST), **(WRIST if merge_wrist else {})}
    segs = [(s, e, relabel.get(l, l))
            for s, e, l in read_labels(f"data/labels/{stem}_labels.csv") if l not in DROP]
    lab = np.full(len(X), "", dtype=object); grp = np.full(len(X), -1)
    for g, (s, e, l) in enumerate(segs):
        lab[int(s * fs): int(e * fs)] = l
        grp[int(s * fs): int(e * fs)] = group_offset + g
    w, starts, win = sliding_windows(Xn, fs, win_ms, step_ms)
    ok = (grp[starts] >= 0) & (grp[starts] == grp[starts + win - 1])  # window inside one segment
    feats = window_features(w[ok]) if feature_fn is None else feature_fn(w[ok], Xn)
    out = (feats, lab[starts[ok]].astype(str), grp[starts[ok]], names)
    return out + (scale,) if return_scale else out


def feature_columns(channels, n_channels, n_features=4):
    """Column indices of window_features output that belong to the given channel indices."""
    return [f * n_channels + c for f in range(n_features) for c in channels]
