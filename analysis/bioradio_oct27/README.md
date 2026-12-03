# BioRadio EMG analysis (Oct 27, 2026)

First analysis of the two BioRadio test recordings in `Test Files/` (Test1, Test1Fingers;
2 EMG channels, 2000 Hz). Kept here as the source for the interim report figure.

- `burst_detection.py`: band-pass 20-450 Hz + 60 Hz notch, 100 ms RMS envelopes, finds
  contraction bursts and reports RMS, median frequency and channel lag per burst.
  Run: `python analysis/bioradio_oct27/burst_detection.py "Test Files" bursts.pkl`
- `separability_test.py`: 200 ms windows, four Hudgins features per channel, checks rest vs
  active separation (k-means) and how separable movements are with LDA.
  Run: `python analysis/bioradio_oct27/separability_test.py "Test Files"`
- `emg_patterns.png`: filtered envelopes, power spectrum and windows in feature space
  (interim report Figure 2.2).
