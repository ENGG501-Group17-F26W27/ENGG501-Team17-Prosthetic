# Recordings in this repo

Two different EMG systems have been used. Their files are not interchangeable: different
hardware, sample rates, channel counts and file formats.

| File | System | Date | Length | Sensors / channels | Protocol | Labels |
|---|---|---|---|---|---|---|
| `Test Files/Test1.data` (+ `.header`) | BioRadio | Oct 2026 (added 2026-10-22) | ~31 s | 2 EMG channels (Biceps, Wrist Extensor) + filtered EMG, ball and elbow position, 2000 Hz | early test | none |
| `Test Files/Test1Fingers.data` (+ `.header`) | BioRadio | Oct 2026 (added 2026-10-22) | ~31.5 s | 2 EMG channels (Biceps, Wrist Extensor) + filtered EMG, 2000 Hz | early finger test | none |
| `data/raw/Trial_1.csv` | Delsys Trigno (Trigno Discover 2.0.1.3) | 2026-11-04 | 30.0 s | sensors 1, 2, 3, 5 (Avanti) + 12 (Galileo); 1 EMG channel each | TEST #1: pinches, wrist, pronate/supinate | `data/labels/Trial_1_labels.csv` (hand-made) |
| `data/raw/Trial_2.csv` | Delsys Trigno (Trigno Discover 2.0.1.3) | 2026-11-12 | 90.2 s | sensors 1-5 (Avanti, ~1259 Hz) + 9, 10 (Quattro, 4 EMG each, ~963 Hz) = 13 EMG channels | full list (below) | `data/labels/Trial_2_labels.csv` (from `scripts/03_label_new_trials.py`) |
| `data/raw/Trial_3.csv` | Delsys Trigno (Trigno Discover 2.0.1.3) | 2026-11-12 | 61.1 s | same 13-channel setup as Trial_2 | TEST #2 (short list) | `data/labels/Trial_3_labels.csv` (from `scripts/03_label_new_trials.py`) |

Which code reads what:
- BioRadio `.data`/`.header`: `Test Files/plot_bioradio_emg.py`
- Delsys CSV exports: `src/prosthetic/delsys_csv.py` (`load_trigno_csv`, `emg_all`)

Trial_2 and Trial_3 are the current data for model work (the 13-channel setup is meant to stay).
Trial_1 and the BioRadio files are kept for reference.

Not recorded anywhere yet: who the subject was and where each sensor sat on the arm
(`src/prosthetic/config.py` has "?" for every placement). Please add them when known.

## Protocols

**Full list (Trial_2):** rest perpendicular; index/middle/thumb pinch x6; rest 4 s; pinky/ring
to palm x6; rest 4 s; grasp x6; rest 4 s; fist x6; rest 4 s; wrist flexion/extension left and
right x12; rest 4 s; pronate (palm to the ground) and rest 4 s; wrist flexion/extension down and
up x12; rest pronated 4 s; supinate and pronate x12; rest pronated 4 s.

**TEST #2, short list (Trial_3):** the full list without the two finger blocks: rest
perpendicular; grasp x6; rest 4 s; fist x6; rest 4 s; wrist left/right x12; rest 4 s; pronate and
rest 4 s; wrist down/up x12; rest pronated 4 s; supinate/pronate x12; rest pronated 4 s.

## Adding a new recording

Export from Trigno Discover to `data/raw/<name>.csv`, then label it with
`python scripts/03_label_new_trials.py data/raw/<name>.csv --protocol short` (or `full`),
and add a row to the table above.
