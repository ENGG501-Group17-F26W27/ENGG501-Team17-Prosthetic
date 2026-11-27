# EMG sources: where live EMG comes from. Every source has the same read() method,
# so the rest of the code doesn't care whether data is replayed or truly live.
import time
from fractions import Fraction

import numpy as np
from scipy.signal import firwin

from .delsys_csv import emg_all, load_trigno_csv


class EMGSource:
    """Base class. A source gives the newest EMG samples each time read() is called.

    read() returns an array shaped (n_samples, n_channels) of raw EMG in mV: everything
    that arrived since the last call (possibly zero rows). It returns None when the
    source has ended (e.g. a recording ran out).
    """
    channel_names: list
    fs: float

    def start(self):
        pass

    def read(self):
        raise NotImplementedError

    def stop(self):
        pass


class ReplaySource(EMGSource):
    """Plays a recorded Trigno CSV back in real time, as if the sensors were streaming now.

    It remembers when start() was called and, on each read(), hands out the samples whose
    timestamps have "happened" since the previous read. speed=2.0 plays twice as fast.
    """

    def __init__(self, csv_path, speed=1.0):
        X, fs, names = emg_all(load_trigno_csv(csv_path))   # 13 channels resampled to ~963 Hz
        self.X, self.fs, self.channel_names, self.speed = X, fs, names, speed
        self._t0 = None
        self._pos = 0

    @property
    def duration_s(self):
        return len(self.X) / self.fs

    def start(self):
        self._t0 = time.perf_counter()
        self._pos = 0

    def read(self):
        if self._t0 is None:
            self.start()
        if self._pos >= len(self.X):
            return None                                    # recording finished
        elapsed = (time.perf_counter() - self._t0) * self.speed
        end = min(len(self.X), int(elapsed * self.fs))     # how far "now" is in the recording
        chunk = self.X[self._pos:end]
        self._pos = max(self._pos, end)
        return chunk


class StreamingResampler:
    """Polyphase resampler that works chunk by chunk and gives exactly what
    scipy.signal.resample_poly(x, up, down) gives on the whole signal, so live data
    matches the training data sample for sample (apart from the very end)."""

    def __init__(self, up, down):
        self.up, self.down = up, down
        max_rate = max(up, down)
        half_len = 10 * max_rate                       # same filter as resample_poly
        self.h = firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0)) * up
        self.c = half_len                              # filter centre
        self.x = np.zeros(0)                           # input not yet fully used
        self.offset = 0                                # absolute index of self.x[0]
        self.j = 0                                     # next output index

    def push(self, x_new):
        self.x = np.concatenate([self.x, np.asarray(x_new, float)])
        n_have = self.offset + len(self.x)             # input samples received so far
        # output j needs inputs up to n = floor((j*down + c) / up)
        j_max = (n_have * self.up - self.c - 1) // self.down   # last j fully covered
        if j_max < self.j:
            return np.zeros(0)
        js = np.arange(self.j, j_max + 1)
        L = len(self.h)
        # for each output, the inputs n with 0 <= j*down + c - n*up < L
        n_hi = (js * self.down + self.c) // self.up
        k = np.arange(-(-L // self.up))                # taps per output
        n = n_hi[:, None] - k[None, :]
        taps = js[:, None] * self.down + self.c - n * self.up
        ok = (n >= 0) & (taps < L)
        xi = np.where(ok, n - self.offset, 0)
        y = (np.where(ok, self.x[np.clip(xi, 0, len(self.x) - 1)] * self.h[np.clip(taps, 0, L - 1)], 0)).sum(1)
        self.j = j_max + 1
        # drop input that no future output can need
        keep_from = max(0, (self.j * self.down + self.c - L + 1) // self.up)
        if keep_from > self.offset:
            self.x = self.x[keep_from - self.offset:]
            self.offset = keep_from
        return y


class DelsysSource(EMGSource):
    """Live EMG from the Trigno base station through the official DelsysAPI (AeroPy layer).

    Needs, on the lab laptop:
      - the Delsys Example-Applications repo (github.com/delsys-inc/Example-Applications),
        whose Python/resources folder holds DelsysAPI.dll, and `pip install pythonnet`
      - the key and licence strings Delsys supplied with the system
      - Trigno Discover closed (only one program can own the base station at a time)
      - sensors already paired, and set to the same modes as in the training recordings
        (the EMG rates must come out as ~1259 Hz for sensors 1-5 and ~963 Hz for 9 and 10)

    It finds each expected channel by sensor pair number and EMG index (e.g. "9:EMG 3"),
    resamples every channel to fs_out exactly as the training loader did, and returns
    the 13 channels in training order. `gain` converts the API's units to mV; check it
    with scripts/11_check_delsys.py on the first run.
    """

    def __init__(self, channel_names, delsys_python_dir=None, key="", license="",
                 fs_out=962.963, gain=1.0, aero=None):
        self.channel_names = list(channel_names)
        self.fs = fs_out
        self.gain = gain
        self._dir, self._key, self._license = delsys_python_dir, key, license
        self._aero = aero                    # tests can pass a fake; otherwise made in start()
        self.found = []                      # what the scan found, for printing
        self._guids, self._rates, self._resamplers, self._pending = [], [], [], []

    # -- setup ------------------------------------------------------------------------
    def _load_aero(self):
        import os
        import sys
        from pythonnet import load
        load("coreclr")
        import clr
        sys.path.insert(0, self._dir)
        clr.AddReference(os.path.join(self._dir, "resources", "DelsysAPI"))
        clr.AddReference("System.Collections")
        from Aero import AeroPy
        return AeroPy()

    def start(self):
        if self._aero is None:
            if not self._dir:
                raise ValueError("give delsys_python_dir (the Example-Applications/Python folder)")
            self._aero = self._load_aero()
        a = self._aero
        a.ValidateBase(self._key, self._license)
        a.ScanSensors().Result
        a.SelectAllSensors()

        # Map "<pair number>:EMG <k>" -> (guid, rate), k counting EMG channels within the sensor
        available = {}
        for i in range(len(a.GetSensors())):
            pair = int(a.GetSensorPairNumber(i))
            k = 0
            chans = []
            for c in a.GetSensorChannelInfo(i):
                chans.append(f"{c['Name']} {c['Type']} {float(c['Sample Rate']):.1f} Hz")
                if str(c["Type"]) == "EMG":
                    k += 1
                    available[f"{pair}:EMG {k}"] = (str(c["Guid"]), float(c["Sample Rate"]))
            self.found.append((pair, str(a.GetCurrentSensorMode(i)), chans))
        missing = [n for n in self.channel_names if n not in available]
        if missing:
            raise RuntimeError(f"sensors/channels not found: {missing}. Found: {sorted(available)}")

        a.Configure()
        if not a.IsPipelineConfigured():
            raise RuntimeError("DelsysAPI pipeline did not configure")
        self._guids = [available[n][0] for n in self.channel_names]
        self._rates = [available[n][1] for n in self.channel_names]
        self._resamplers = []
        for r in self._rates:
            ratio = Fraction(self.fs / r).limit_denominator(100)     # same rule as emg_all
            self._resamplers.append(None if ratio == 1 else StreamingResampler(ratio.numerator, ratio.denominator))
        self._pending = [np.zeros(0) for _ in self._guids]
        a.Start(False)

    # -- streaming --------------------------------------------------------------------
    def read(self):
        a = self._aero
        if a.CheckDataQueue():
            data = a.PollDataByString()            # {guid: [samples since last poll]}
            for i, g in enumerate(self._guids):
                x = np.asarray(list(data[g]), float) * self.gain if g in data else np.zeros(0)
                if self._resamplers[i] is not None:
                    x = self._resamplers[i].push(x)
                self._pending[i] = np.concatenate([self._pending[i], x])
        # hand out only as many samples as every channel has
        n = min(len(p) for p in self._pending)
        out = np.column_stack([p[:n] for p in self._pending]) if n else np.zeros((0, len(self._guids)))
        self._pending = [p[n:] for p in self._pending]
        return out

    def stop(self):
        if self._aero is not None:
            try:
                self._aero.Stop()
            except Exception:
                pass
