# EMG sources: where live EMG comes from. Every source has the same read() method,
# so the rest of the code doesn't care whether data is replayed or truly live.
import time

import numpy as np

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


class DelsysSource(EMGSource):
    """Live EMG from the Trigno base station. To be written in the lab once we know which
    Delsys interface is available (Delsys API or Trigno Control Utility TCP stream).
    Must return the same 13 channels, in the same order and at the same rate as training."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("DelsysSource needs the lab hardware; use ReplaySource for now")
