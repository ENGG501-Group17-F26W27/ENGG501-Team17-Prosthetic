# Train the live gesture classifier on recorded trials and save it for the servo code
import argparse
from pathlib import Path

from prosthetic.realtime import MODELS, train

ap = argparse.ArgumentParser()
ap.add_argument("trials", nargs="*", default=["Trial_2", "Trial_3"])
ap.add_argument("--model", choices=sorted(MODELS), default="svm")
ap.add_argument("--no-merge-wrist", action="store_true", help="keep left/down and right/up apart")
ap.add_argument("--out", default="data/models/gesture_classifier.joblib")
args = ap.parse_args()

clf = train(args.trials, args.model, merge_wrist=not args.no_merge_wrist)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
clf.save(args.out)
print(f"trained {args.model} on {', '.join(args.trials)}")
print(f"classes: {clf.classes}")
print(f"channels: {len(clf.channel_names)} at {clf.fs:.1f} Hz, window {clf.win} samples, step {clf.step}")
print(f"saved {args.out}")
print("\nUse it:\n  from prosthetic.realtime import GestureClassifier\n"
      f"  clf = GestureClassifier.load('{args.out}')\n"
      "  pred = clf.push(emg_chunk)   # (n_samples, 13) raw mV\n"
      "  if pred: print(pred.gesture, pred.confidence)")
