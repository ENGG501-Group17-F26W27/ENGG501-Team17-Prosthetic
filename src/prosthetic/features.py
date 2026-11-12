import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from .config import MAINS_HZ

N_FEATURES = 4


def preprocess(X, fs):
    sos_bp = butter(4, [20, 450], btype="bandpass", fs=fs, output="sos")  # 20-450 Hz
    b, a = iirnotch(MAINS_HZ, Q=30, fs=fs)
    return sosfilt(tf2sos(b, a), sosfilt(sos_bp, X, axis=0), axis=0)


def channel_scale(X):
    # Per-channel gain, 95th percentile of |x|
    return np.percentile(np.abs(X), 95, axis=0)


def sliding_windows(X, fs, win_ms, step_ms):
    win, step = int(round(fs * win_ms / 1000)), int(round(fs * step_ms / 1000))
    w = sliding_window_view(X, win, axis=0)[::step]  # (n_windows, n_channels, win)
    starts = np.arange(0, len(X) - win + 1, step)
    return w, starts, win


def window_features(w, thr=0.03):
    d = np.diff(w, axis=-1)
    mav = np.abs(w).mean(-1)
    wl = np.abs(d).sum(-1)
    zc = ((w[..., :-1] * w[..., 1:] < 0) & (np.abs(d) > thr)).sum(-1)
    ssc = ((d[..., :-1] * d[..., 1:] < 0)
           & ((np.abs(d[..., :-1]) > thr) | (np.abs(d[..., 1:]) > thr))).sum(-1)
    return np.concatenate([mav, wl, zc, ssc], axis=1).astype(float)