# Streaming gesture classifier: feed raw EMG chunks in, get a smoothed gesture out
from collections import Counter, deque
from dataclasses import dataclass

import joblib
import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import MAINS_HZ
from .dataset import STEP_MS, trial_windows
from .features import tdpsd_features, window_features

# Defaults chosen by scripts/08_sweep.py (2026-11-16): TD + TD-PSD features on 200 ms windows,
# SVM with a smoother kernel (gamma 0.003) and LDA with shrinkage. See the sweep for numbers.
FEATURE_SETS = {
    "td": lambda w: window_features(w),
    "td_tdpsd": lambda w: np.hstack([window_features(w), tdpsd_features(w)]),
}
DEFAULT_FEATURES, DEFAULT_WIN_MS = "td_tdpsd", 200

MODELS = {
    "svm": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma=0.003,
                                                       class_weight="balanced", probability=True)),
    "lda": lambda: make_pipeline(StandardScaler(),
                                 LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "rf": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0),
}


@dataclass
class Prediction:
    gesture: str        # smoothed output (majority vote over the last few windows)
    raw: str            # this window's own prediction
    confidence: float   # model probability of `raw`, 0..1


def train(trials, model="svm", merge_wrist=True, keep_posture=False,
          features=DEFAULT_FEATURES, win_ms=DEFAULT_WIN_MS, **kwargs):
    """Train on recorded trials and return a ready-to-use GestureClassifier.
    Extra kwargs (vote, reject_below) are passed to GestureClassifier."""
    fn = FEATURE_SETS[features]
    parts = [trial_windows(t, 1000 * i, keep_posture, merge_wrist, win_ms=win_ms, return_scale=True,
                           feature_fn=lambda w, Xn: fn(w))
             for i, t in enumerate(trials)]
    names = parts[0][3]
    if any(p[3] != names for p in parts):
        raise ValueError("trials have different EMG channels")
    F = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    scale = np.mean([p[4] for p in parts], axis=0)
    clf = MODELS[model]().fit(F, y)
    return GestureClassifier(clf, names, scale, fs=962.963, win_ms=win_ms, features=features, **kwargs)


class GestureClassifier:
    """Classify a live EMG stream.

    Feed raw EMG (mV) in any chunk size with push(); each call returns the latest
    Prediction once at least one full window has arrived, else None. Input must be
    (n_samples, n_channels) in the same channel order as `channel_names`, at `fs` Hz
    (the Quattro rate; resample the Avanti channels to it upstream, as emg_all does).

    A new prediction is made every step_ms. The smoothed `gesture` is the majority of the
    last `vote` raw predictions, which stops the output flickering between classes.
    If reject_below > 0, any window whose confidence is below it counts as `reject_as`
    ("rest" by default), so the hand does nothing when the model is unsure.
    """

    def __init__(self, model, channel_names, scale, fs, win_ms=DEFAULT_WIN_MS, step_ms=STEP_MS, vote=4,
                 features=DEFAULT_FEATURES, reject_below=0.0, reject_as="rest"):
        self.model, self.channel_names, self.scale, self.fs = model, list(channel_names), np.asarray(scale), fs
        self.features, self.reject_below, self.reject_as = features, reject_below, reject_as
        self.win = int(round(fs * win_ms / 1000))
        self.step = int(round(fs * step_ms / 1000))
        self.vote = vote
        self.reset()

    @property
    def classes(self):
        return [str(c) for c in self.model.classes_]

    def reset(self):
        """Clear filter state and history, e.g. between sessions."""
        n_ch = len(self.channel_names)
        sos_bp = butter(4, [20, 450], btype="bandpass", fs=self.fs, output="sos")
        b, a = iirnotch(MAINS_HZ, Q=30, fs=self.fs)
        self._sos = [sos_bp, tf2sos(b, a)]
        self._zi = [np.zeros((s.shape[0], 2, n_ch)) for s in self._sos]
        self._buf = np.zeros((0, n_ch))
        self._since = 0
        self._votes = deque(maxlen=self.vote)
        self.last = None

    def calibrate(self, X_raw):
        """Reset the per-channel gain from a fresh recording (raw EMG with some contractions)."""
        Xf = sosfilt(self._sos[1], sosfilt(self._sos[0], X_raw, axis=0), axis=0)
        self.scale = np.percentile(np.abs(Xf), 95, axis=0)

    def push(self, X_raw):
        X_raw = np.atleast_2d(np.asarray(X_raw, float))
        if X_raw.shape[1] != len(self.channel_names):
            raise ValueError(f"expected {len(self.channel_names)} channels, got {X_raw.shape[1]}")
        X = X_raw
        for i, sos in enumerate(self._sos):   # same filters as training, run causally with state
            X, self._zi[i] = sosfilt(sos, X, axis=0, zi=self._zi[i])
        self._buf = np.vstack([self._buf, X / self.scale])[-self.win:]
        self._since += len(X)
        while self._since >= self.step and len(self._buf) >= self.win:
            self._since -= self.step
            self.last = self._classify()
        return self.last

    def _classify(self):
        f = FEATURE_SETS[self.features](self._buf.T[None, :, :])
        if hasattr(self.model, "predict_proba"):
            p = self.model.predict_proba(f)[0]
            k = int(np.argmax(p))
            raw, conf = self.model.classes_[k], float(p[k])
        else:
            raw, conf = self.model.predict(f)[0], 1.0
        self._votes.append(self.reject_as if conf < self.reject_below else raw)
        return Prediction(Counter(self._votes).most_common(1)[0][0], str(raw), conf)

    def save(self, path):
        joblib.dump({"model": self.model, "channel_names": self.channel_names, "scale": self.scale,
                     "fs": self.fs, "win": self.win, "step": self.step, "vote": self.vote,
                     "features": self.features, "reject_below": self.reject_below,
                     "reject_as": self.reject_as}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        fs = d["fs"]
        return cls(d["model"], d["channel_names"], d["scale"], fs,
                   win_ms=d["win"] * 1000 / fs, step_ms=d["step"] * 1000 / fs, vote=d["vote"],
                   features=d.get("features", "td"), reject_below=d.get("reject_below", 0.0),
                   reject_as=d.get("reject_as", "rest"))
