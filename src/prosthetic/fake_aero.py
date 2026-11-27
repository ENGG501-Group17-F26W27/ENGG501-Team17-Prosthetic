# A stand-in for the DelsysAPI AeroPy object, built from a recorded Trigno CSV.
# It answers the same calls DelsysSource makes, at each sensor's real sample rate,
# so DelsysSource and scripts/11_check_delsys.py can be tested without the hardware.
import time
import uuid

import numpy as np

from .delsys_csv import load_trigno_csv


class _Task:
    Result = None


class FakeAero:
    def __init__(self, csv_path, speed=1.0, mode_names=None):
        rec = load_trigno_csv(csv_path)
        self.speed = speed
        self.sensors = []            # (pair, [ (name, type, rate, guid, samples) ])
        for pair, sigs in rec.sensors.items():
            chans = []
            for key in sorted(k for k in sigs if k.startswith("EMG")):
                s = sigs[key]
                chans.append((key, "EMG", s.fs, str(uuid.uuid4()), s.x))
            self.sensors.append((pair, chans))
        self._t0 = None
        self._sent = {}

    # connection / scan
    def ValidateBase(self, key, license): pass
    def ScanSensors(self, *a): return _Task()
    def SelectAllSensors(self): return True
    def GetSensors(self): return [p for p, _ in self.sensors]
    def GetSensorPairNumber(self, i): return self.sensors[i][0]
    def GetCurrentSensorMode(self, i): return "(fake, from recording)"
    def GetSensorChannelInfo(self, i):
        return [{"Name": n, "Type": t, "Sample Rate": str(r), "Guid": g, "Enabled": "True"}
                for n, t, r, g, _ in self.sensors[i][1]]

    # pipeline
    def Configure(self, *a): pass
    def IsPipelineConfigured(self): return True
    def Start(self, yt=False):
        self._t0 = time.perf_counter()
        self._sent = {g: 0 for _, ch in self.sensors for _, _, _, g, _ in ch}
    def Stop(self): self._t0 = None
    def CheckDataQueue(self): return self._t0 is not None

    def PollDataByString(self):
        el = (time.perf_counter() - self._t0) * self.speed
        out = {}
        for _, ch in self.sensors:
            for _, _, r, g, x in ch:
                end = min(len(x), int(el * r))
                out[g] = list(x[self._sent[g]:end])
                self._sent[g] = max(self._sent[g], end)
        return out
