# Step 1 demo: read a recording through ReplaySource as if it were live
import argparse
import time

import numpy as np

from prosthetic.sources import ReplaySource

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/raw/Trial_3.csv")
ap.add_argument("--seconds", type=float, default=3.0, help="how long to listen")
ap.add_argument("--speed", type=float, default=1.0)
args = ap.parse_args()

src = ReplaySource(args.csv, speed=args.speed)
print(f"{len(src.channel_names)} channels at {src.fs:.1f} Hz, recording is {src.duration_s:.1f} s long")
print(f"channels: {', '.join(src.channel_names)}\n")

src.start()
t_end = time.perf_counter() + args.seconds
total = 0
while time.perf_counter() < t_end:
    time.sleep(0.025)                     # pretend the rest of the loop takes ~25 ms
    chunk = src.read()
    if chunk is None:
        print("recording finished"); break
    total += len(chunk)
    loudest = np.abs(chunk).max(axis=0).argmax() if len(chunk) else -1
    print(f"got {len(chunk):3d} samples | total {total:5d} ({total / src.fs:5.2f} s of EMG) | "
          f"loudest channel now: {src.channel_names[loudest] if loudest >= 0 else '-'}")
src.stop()
