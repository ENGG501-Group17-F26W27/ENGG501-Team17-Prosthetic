# Live Trigno connection: first run in the lab

The live code reads EMG through `DelsysSource` (`src/prosthetic/sources.py`), which uses the
official DelsysAPI "AeroPy" layer from Delsys' Example-Applications repository.

## One-time setup (Windows lab laptop)

1. Clone https://github.com/delsys-inc/Example-Applications somewhere outside this repo.
   The folder we need is `Example-Applications/Python` (it holds `resources/DelsysAPI.dll`).
2. In this repo's Python environment: `pip install pythonnet` (plus `pip install -e .`).
3. Get the **key** and **license** strings Delsys supplied with the system (Delsys support
   can resend them). Never commit them. Set them for the session:
   ```
   set DELSYS_KEY=...
   set DELSYS_LICENSE=...
   ```
4. Close Trigno Discover. Only one program can use the base station at a time.
5. Make sure the sensors are paired and in the same modes as the training recordings:
   EMG at ~1259 Hz on the single-channel sensors (1-5) and ~963 Hz on the four-channel
   sensors (9, 10). The checker below prints the rates and flags any mismatch.

## First run: the checker

```
python scripts/11_check_delsys.py --delsys-dir C:\path\to\Example-Applications\Python
```

It connects, lists the sensors and channels it found, checks the sample rates, then asks the
wearer to rest, make a fist, and rest. It reports:
- samples per second actually received (should be about 963),
- signal size per channel at rest and during the fist, next to the training recording,
- whether the units look right. If it suggests a gain (e.g. 1000 when the API gives volts),
  rerun with `--gain 1000` and use that gain from then on.

Add `--model data/models/gesture_classifier.joblib` to also see live predictions.
The raw stream is saved to `data/live/` for later comparison.

To try the checker without hardware: `python scripts/11_check_delsys.py --fake`
(it streams Trial_3 through a fake API at the real sensor rates).

## Things this code assumes (verify on the first run)

- Channels are matched by sensor pair number and EMG index, e.g. `9:EMG 3` is the 3rd EMG
  channel of the sensor paired as number 9. If sensors are re-paired with other numbers,
  the model's channel names won't match and `DelsysSource.start()` lists what it found.
- `ScanSensors()` finds previously paired sensors; pairing new ones is done in Trigno
  Discover or the Delsys demo app.
- The API's EMG units: checked by the gain test above.

## A lab session, start to finish (what works today)

1. **Calibration recording (Trigno Discover):** the wearer does the "short" list (TEST #2) or
   the "full" list. Export the CSV and save it as e.g. `data/raw/Qasim_cal1.csv`.
2. **Label it:** `python scripts/03_label_new_trials.py data/raw/Qasim_cal1.csv --protocol short`
   and look at `figures/Qasim_cal1_blocks.png` to check every block was found.
3. **Train the wearer's model:** `python scripts/06_train_live_model.py Qasim_cal1 --out data/models/qasim.joblib`
4. **Close Trigno Discover**, then go live:
   `python scripts/11_check_delsys.py --delsys-dir <path> --model data/models/qasim.joblib`
   Do the cued rest / fist / rest and watch the predicted gesture update on screen.

The hand output, the full live loop with logging, and the cue program for measuring live
accuracy are the next steps on the branch.
