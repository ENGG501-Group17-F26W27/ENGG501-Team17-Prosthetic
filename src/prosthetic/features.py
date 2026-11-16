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

# ---- Extra feature sets (tested in scripts/08_sweep.py) ----
# Each takes windows w shaped (n_windows, n_channels, win) and returns (n_windows, k * n_channels),
# laid out as k blocks of one column per channel, like window_features.

def rms_features(w):
    return np.sqrt((w ** 2).mean(-1))


def log_mav_features(w):
    return np.log(np.abs(w).mean(-1) + 1e-6)


def ar_features(w, order=4):
    """Autoregressive coefficients per channel (Yule-Walker), a classic add-on to Hudgins TD."""
    x = w - w.mean(-1, keepdims=True)
    n = x.shape[-1]
    r = np.stack([(x[..., : n - k] * x[..., k:]).sum(-1) for k in range(order + 1)], -1)
    r[..., 0] += 1e-9
    # Solve the Toeplitz system for every window and channel at once
    R = np.empty(r.shape[:-1] + (order, order))
    for i in range(order):
        for j in range(order):
            R[..., i, j] = r[..., abs(i - j)]
    a = np.linalg.solve(R, r[..., 1:, None])[..., 0]
    return np.concatenate([a[..., k] for k in range(order)], axis=1)


def adaptive_td_features(w, noise, k=3.0):
    """Hudgins TD with ZC/SSC thresholds set per channel at k x that channel's noise level.

    noise: (n_channels,) rest-period standard deviation of the normalised signal.
    """
    thr = (k * np.asarray(noise))[None, :, None]
    d = np.diff(w, axis=-1)
    mav = np.abs(w).mean(-1)
    wl = np.abs(d).sum(-1)
    zc = ((w[..., :-1] * w[..., 1:] < 0) & (np.abs(d) > thr)).sum(-1)
    ssc = ((d[..., :-1] * d[..., 1:] < 0)
           & ((np.abs(d[..., :-1]) > thr[..., :1]) | (np.abs(d[..., 1:]) > thr[..., :1]))).sum(-1)
    return np.concatenate([mav, wl, zc, ssc], axis=1).astype(float)


def tdpsd_features(w):
    """TD-PSD-style features (Khushaba et al.): spectral moments from the time domain, made
    robust to signal power by log scaling. Designed to cope with limb-position changes."""
    def moments(x):
        d1 = np.diff(x, axis=-1)
        d2 = np.diff(d1, axis=-1)
        m0 = np.sqrt((x ** 2).sum(-1))
        m2 = np.sqrt((d1 ** 2).sum(-1))
        m4 = np.sqrt((d2 ** 2).sum(-1))
        return m0, m2, m4, d1, d2

    def feats(x):
        m0, m2, m4, d1, d2 = moments(x)
        p = 0.1
        m0, m2, m4 = m0 ** p / p, m2 ** p / p, m4 ** p / p
        f1 = np.log(m0)
        f2 = np.log(np.abs(m0 - m2) + 1e-9)
        f3 = np.log(np.abs(m0 - m4) + 1e-9)
        f4 = np.log(m0 / (np.sqrt(np.abs((m0 - m2) * (m0 - m4))) + 1e-9) + 1e-9)   # sparseness
        f5 = m2 / (np.sqrt(m0 * m4) + 1e-9)                                        # irregularity
        f6 = np.log(np.abs(d1).sum(-1) / (np.abs(d2).sum(-1) + 1e-9) + 1e-9)       # WL ratio
        return np.stack([f1, f2, f3, f4, f5, f6], -1)

    a = feats(w)
    b = feats(np.log(w ** 2 + 1e-9))     # same features on the log-power signal
    f = -2 * a * b / (a ** 2 + b ** 2 + 1e-9)    # orientation between the two feature sets
    return np.concatenate([f[..., k] for k in range(f.shape[-1])], axis=1)
