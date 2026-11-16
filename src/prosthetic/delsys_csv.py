# Loads Trigno CSV exports
import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HEADER_LINES = 8


@dataclass
class Signal:
    t: np.ndarray  # seconds
    x: np.ndarray  # mV for EMG, G for ACC, deg/s for GYRO
    fs: float      # Hz


@dataclass
class Recording:
    path: str
    duration_s: float
    sensors: dict  # Sensor number


def load_trigno_csv(path) -> Recording:
    with open(path, newline="", encoding="utf-8-sig") as f:
        head = list(islice(csv.reader(f), HEADER_LINES))
    duration = float(head[2][1])
    sensor_row, names, rates = head[3], head[5], head[6]
    n_cols = max(i for i, s in enumerate(names) if s.strip()) + 1

    # Forward fill sensor label
    owner, cur = [], None
    for i in range(n_cols):
        label = sensor_row[i].strip() if i < len(sensor_row) else ""
        if label:
            cur = int(label.split()[0])
        owner.append(cur)

    # Skip blank cells
    data = (pd.read_csv(path, header=None, skiprows=HEADER_LINES, usecols=range(n_cols),
                        skipinitialspace=True, low_memory=False)
            .apply(pd.to_numeric, errors="coerce").to_numpy(float))

    sensors = {}
    for i in range(n_cols):
        if "Time Series" not in names[i]:
            continue
        t, x = data[:, i], data[:, i + 1]
        keep = ~np.isnan(x)     # For empty cells where some sensors stopped before others
        key = names[i + 1].split(" (")[0].strip()
        fs = float(rates[i + 1].split()[0])
        sensors.setdefault(owner[i], {})[key] = Signal(t[keep], x[keep], fs)
    return Recording(str(path), duration, sensors)


def emg_matrix(rec: Recording, order, fs_out=None):
    """Stack one EMG channel per sensor into (n_samples, n_channels) at a single rate."""
    sigs = [rec.sensors[s]["EMG 1"] for s in order]
    fs_out = fs_out or min(s.fs for s in sigs)
    cols = []
    for s in sigs:
        ratio = Fraction(fs_out / s.fs).limit_denominator(100) # Galileo run on higher Hz so normalize
        cols.append(s.x if ratio == 1 else resample_poly(s.x, ratio.numerator, ratio.denominator))
    n = min(len(c) for c in cols)
    return np.column_stack([c[:n] for c in cols]), fs_out

def emg_all(rec: Recording, fs_out=None):
    """Stack every EMG channel of every sensor (Quattros have EMG 1..4) at one rate.

    Returns (X, fs, names) with X shaped (n_samples, n_channels) and names like "9:EMG 3".
    Defaults to the slowest EMG rate (Quattro, ~963 Hz) so nothing is upsampled.
    """
    keys = [(sid, k) for sid in sorted(rec.sensors) for k in sorted(rec.sensors[sid])
            if k.startswith("EMG")]
    sigs = [rec.sensors[sid][k] for sid, k in keys]
    fs_out = fs_out or min(s.fs for s in sigs)
    cols = []
    for s in sigs:
        ratio = Fraction(fs_out / s.fs).limit_denominator(100)
        cols.append(s.x if ratio == 1 else resample_poly(s.x, ratio.numerator, ratio.denominator))
    n = min(len(c) for c in cols)
    return np.column_stack([c[:n] for c in cols]), fs_out, [f"{sid}:{k}" for sid, k in keys]
