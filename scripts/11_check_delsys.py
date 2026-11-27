# First-run check for the live Trigno connection. Run this in the lab before anything else.
#
#   set DELSYS_KEY=...   and   set DELSYS_LICENSE=...   (Windows; never commit these)
#   python scripts/11_check_delsys.py --delsys-dir C:/path/to/Example-Applications/Python
#
# Without hardware, try it on a recording:   python scripts/11_check_delsys.py --fake
import argparse
import os
import time
from pathlib import Path

import numpy as np

from prosthetic.delsys_csv import emg_all, load_trigno_csv
from prosthetic.features import preprocess
from prosthetic.labeling import read_labels
from prosthetic.realtime import GestureClassifier
from prosthetic.sources import DelsysSource

EXPECTED_RATES = {"avanti": 1259.259, "quattro": 962.963}

ap = argparse.ArgumentParser()
ap.add_argument("--delsys-dir", help="the Example-Applications/Python folder (holds resources/DelsysAPI.dll)")
ap.add_argument("--reference", default="Trial_2", help="recording to compare signal levels with")
ap.add_argument("--model", help="optional saved model: also show live predictions")
ap.add_argument("--gain", type=float, default=1.0, help="multiply API values by this to get mV")
ap.add_argument("--fake", action="store_true", help="no hardware: stream a recording through a fake API")
ap.add_argument("--fake-speed", type=float, default=1.0)
args = ap.parse_args()

# Reference: channel order and typical signal levels from a training recording
X_ref, fs, names = emg_all(load_trigno_csv(f"data/raw/{args.reference}.csv"))
Xr = preprocess(X_ref, fs)
t = np.arange(len(Xr)) / fs
segs = read_labels(f"data/labels/{args.reference}_labels.csv")
rest_m = np.zeros(len(Xr), bool); act_m = np.zeros(len(Xr), bool)
for s, e, l in segs:
    (rest_m if l.startswith("rest") else act_m)[(t >= s) & (t <= e)] = True
ref_rest = np.sqrt((Xr[rest_m] ** 2).mean(0))
ref_fist = np.sqrt((Xr[np.isin(np.arange(len(Xr)), np.flatnonzero(act_m))] ** 2).mean(0))

if args.fake:
    from prosthetic.fake_aero import FakeAero
    aero = FakeAero("data/raw/Trial_3.csv", speed=args.fake_speed)
    src = DelsysSource(names, aero=aero, gain=args.gain)
else:
    key, lic = os.environ.get("DELSYS_KEY", ""), os.environ.get("DELSYS_LICENSE", "")
    if not (key and lic and args.delsys_dir):
        raise SystemExit("Set DELSYS_KEY and DELSYS_LICENSE and pass --delsys-dir (see top of file).")
    src = DelsysSource(names, args.delsys_dir, key, lic, gain=args.gain)

print("1) Connecting and scanning ...")
src.start()
print("   Sensors found (pair number, mode, channels):")
for pair, mode, chans in src.found:
    print(f"   - sensor {pair:>2}  mode: {mode}")
    for c in chans:
        print(f"       {c}")

print("\n2) EMG channels and sample rates:")
ok = True
for n, r in zip(names, src._rates):
    kind = "quattro" if r < 1100 else "avanti"
    good = abs(r - EXPECTED_RATES[kind]) < 1
    ok &= good
    print(f"   {n:<10} {r:8.1f} Hz  {'ok' if good else 'DIFFERENT from training - check the sensor mode'}")
print("   rates match training" if ok else "   !! fix sensor modes before going on")

clf = GestureClassifier.load(args.model) if args.model else None


def collect(label, seconds):
    chunks, t_end, last_print = [], time.perf_counter() + seconds, 0.0
    while time.perf_counter() < t_end:
        time.sleep(0.025)
        c = src.read()
        if c is not None and len(c):
            chunks.append(c)
            if clf:
                p = clf.push(c)
                if p and time.perf_counter() - last_print > 0.25:      # update the line 4x a second
                    last_print = time.perf_counter()
                    print(f"\r   [{label}] model says: {p.gesture:<20} ({p.confidence:.2f})", end="")
    print()
    return np.vstack(chunks) if chunks else np.zeros((0, len(names)))


print("\n3) Follow the cues (wait for each):")
blocks = []
for label, secs in (("REST, arm relaxed", 4), ("MAKE A FIST and hold", 4), ("REST", 3)):
    print(f"   >>> {label} for {secs} s")
    t0 = time.perf_counter()
    blocks.append((label, collect(label, secs), time.perf_counter() - t0))
src.stop()

allX = np.vstack([b[1] for b in blocks])
wall = sum(b[2] for b in blocks)
print(f"\n4) Received {len(allX)} samples in {wall:.1f} s = {len(allX) / wall:.0f} samples/s "
      f"(expected about {fs:.0f}; a bit less is normal at the start)")

pre = preprocess(allX, fs)
n0, n1 = len(blocks[0][1]), len(blocks[0][1]) + len(blocks[1][1])
skip = int(0.5 * fs)                      # ignore the first half second of each block
live_rest = np.sqrt((pre[skip:n0] ** 2).mean(0))
live_fist = np.sqrt((pre[n0 + skip:n1] ** 2).mean(0))
print("\n5) Signal size vs the training recording (RMS after filtering, mV):")
print(f"   {'channel':<10} {'rest live':>10} {'rest ref':>10} {'fist live':>10} {'active ref':>10}")
for i, n in enumerate(names):
    print(f"   {n:<10} {live_rest[i]:10.4f} {ref_rest[i]:10.4f} {live_fist[i]:10.4f} {ref_fist[i]:10.4f}")
ratio = np.median(live_rest / ref_rest)
print(f"\n   median rest ratio live/ref: {ratio:.3g}")
if ratio > 100 or ratio < 0.01:
    print(f"   !! units look different: try --gain {1 / ratio:.3g} (e.g. 1000 if the API gives volts)")
elif np.median(live_fist / live_rest) < 2:
    print("   !! the fist is hardly bigger than rest: check sensors are on, on skin, and in the right place")
else:
    print("   units and levels look consistent with training")

out = Path("data/live"); out.mkdir(parents=True, exist_ok=True)
f = out / f"check_{time.strftime('%Y%m%d_%H%M%S')}.npz"
np.savez(f, X=allX, fs=fs, names=names, blocks=[b[0] for b in blocks],
         lengths=[len(b[1]) for b in blocks])
print(f"\nSaved the raw stream to {f}")
