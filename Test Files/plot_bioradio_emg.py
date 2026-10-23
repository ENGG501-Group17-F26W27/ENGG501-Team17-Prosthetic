#!/usr/bin/env python3
"""
Plot BioRadio EMG channels from a .data or .test file and its .header file.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_EXTENSIONS = {".data", ".test"}
RMS_WINDOW_SECONDS = 0.050  # 50 ms


def list_recording_names(folder: Path) -> list[str]:
    return sorted(
        {p.stem for p in folder.iterdir() if p.is_file() and p.suffix.lower() in DATA_EXTENSIONS},
        key=str.casefold,
    )


def find_data_file(folder: Path, base_name: str) -> Path:
    candidates = [
        p for p in folder.iterdir()
        if p.is_file() and p.stem == base_name and p.suffix.lower() in DATA_EXTENSIONS
    ]
    if candidates:
        candidates.sort(key=lambda p: (p.suffix.lower() != ".data", p.name))
        if len(candidates) > 1:
            print("More than one matching data file was found; using:", candidates[0].name)
        return candidates[0]

    available = list_recording_names(folder)
    case_insensitive_matches = [name for name in available if name.casefold() == base_name.casefold()]
    if case_insensitive_matches:
        raise FileNotFoundError(
            f"No recording matched {base_name!r} with that exact capitalization. "
            f"The matching name on disk is {case_insensitive_matches[0]!r}."
        )

    message = f"Could not find {base_name!r}.data or {base_name!r}.test in:\n  {folder}"
    if available:
        message += "\n\nAvailable recording names (enter one exactly as shown):\n  " + "\n  ".join(available)
    raise FileNotFoundError(message)


def read_header(header_path: Path) -> tuple[float, dict[int, str]]:
    """Parse sampling rate and channel names from a BioRadio .header file."""
    try:
        header_text = header_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise OSError(f"Could not read header file {header_path.name}: {exc}") from exc

    sampling_rate: float | None = None
    channel_names: dict[int, str] = {}

    for line in header_text.splitlines():
        rate_match = re.search(r"^\s*Sampling\s+Rate\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", line, re.IGNORECASE)
        if rate_match:
            sampling_rate = float(rate_match.group(1))
            continue

        channel_match = re.match(r"^\s*Chan\s*(\d+)\s+(.+?)\s*$", line, re.IGNORECASE)
        if channel_match:
            channel_number = int(channel_match.group(1))
            channel_names[channel_number] = channel_match.group(2).strip()

    if sampling_rate is None or sampling_rate <= 0:
        raise ValueError(
            f"A positive 'Sampling Rate' value was not found in {header_path.name}. "
            "Check the header file before plotting."
        )

    return sampling_rate, channel_names


def calculate_moving_rms(signal: np.ndarray, window_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Calculate a centred moving RMS efficiently, returning values and offsets."""
    window_samples = max(1, min(int(window_samples), len(signal)))
    squared = np.square(signal, dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(squared)))
    mean_square = (cumulative[window_samples:] - cumulative[:-window_samples]) / window_samples
    rms = np.sqrt(np.maximum(mean_square, 0.0))
    # Place each RMS value at the centre of its sample window.
    offsets = np.arange(len(rms), dtype=float) + (window_samples - 1) / 2.0
    return rms, offsets


def plot_recording(data_path: Path, header_path: Path) -> Path:
    sampling_rate, channel_names = read_header(header_path)

    try:
        data = np.loadtxt(data_path, dtype=float, ndmin=2)
    except ValueError as exc:
        raise ValueError(
            f"Could not read {data_path.name} as a whitespace-separated numeric data file. "
            "Check whether it contains any text rows or uses a different delimiter."
        ) from exc
    except OSError as exc:
        raise OSError(f"Could not read data file {data_path.name}: {exc}") from exc

    if data.size == 0 or data.shape[0] == 0:
        raise ValueError(f"{data_path.name} does not contain any data rows.")
    if data.shape[1] < 2:
        raise ValueError(
            f"{data_path.name} has {data.shape[1]} column(s); at least two are needed "
            "to plot the two EMG channels."
        )
    if not np.isfinite(data[:, :2]).all():
        raise ValueError(
            f"One or both EMG columns in {data_path.name} contain missing or non-finite values. "
            "Inspect the recording before plotting."
        )

    # The BioRadio examples use channel 1 for the biceps-labelled input and
    # channel 2 for the wrist-extensor-labelled input. These names are read
    # from the header; they may not describe the electrode placement if the
    # physical electrodes were moved for a different experiment.
    label_1 = channel_names.get(1, "Channel 1")
    label_2 = channel_names.get(2, "Channel 2")
    signal_1 = data[:, 0]
    signal_2 = data[:, 1]
    sample_count = len(data)
    time_seconds = np.arange(sample_count, dtype=float) / sampling_rate

    window_samples = max(1, round(RMS_WINDOW_SECONDS * sampling_rate))
    rms_1, rms_offsets_1 = calculate_moving_rms(signal_1, window_samples)
    rms_2, rms_offsets_2 = calculate_moving_rms(signal_2, window_samples)
    rms_time_1 = rms_offsets_1 / sampling_rate
    rms_time_2 = rms_offsets_2 / sampling_rate

    color_1 = "tab:blue"
    color_2 = "tab:orange"
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig.suptitle(
        f"BioRadio EMG Recording: {data_path.stem}\n"
        f"{sample_count:,} samples · {sampling_rate:g} Hz · {sample_count / sampling_rate:.2f} seconds",
        fontsize=13,
    )

    axes[0].plot(time_seconds, signal_1, color=color_1, linewidth=0.55)
    axes[0].set_title(f"Channel 1 — {label_1}")
    axes[0].set_ylabel("Signal amplitude")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(time_seconds, signal_2, color=color_2, linewidth=0.55)
    axes[1].set_title(f"Channel 2 — {label_2}")
    axes[1].set_ylabel("Signal amplitude")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(rms_time_1, rms_1, color=color_1, linewidth=1.25, label=f"Channel 1 — {label_1}")
    axes[2].plot(rms_time_2, rms_2, color=color_2, linewidth=1.25, label=f"Channel 2 — {label_2}")
    axes[2].set_title(f"Smoothed activity (moving RMS, {RMS_WINDOW_SECONDS * 1000:.0f} ms window)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("RMS amplitude")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output_path = data_path.with_name(f"{data_path.stem}_emg_plot.png")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved graph to: {output_path}")
    print(f"Rows: {sample_count:,} | Columns: {data.shape[1]} | Duration: {sample_count / sampling_rate:.2f} s")
    print("Only columns 1 and 2 were plotted; any additional columns were ignored.")
    print("Note: channel names come from the BioRadio header, not from the actual electrode placement.")
    plt.show()
    return output_path


def main() -> int:
    folder = Path(__file__).resolve().parent
    print("BioRadio EMG Plotter")
    print(f"Looking for recordings in: {folder}\n")
    print("Enter the recording name exactly as it appears on disk, without .data, .test, or .header.")

    base_name = input("Test name: ").strip()
    if not base_name:
        print("No test name entered. Nothing was plotted.", file=sys.stderr)
        return 1

    for suffix in (".data", ".test", ".header"):
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]
            break

    try:
        data_path = find_data_file(folder, base_name)
        header_path = folder / f"{base_name}.header"
        if not header_path.is_file():
            raise FileNotFoundError(
                f"Found {data_path.name}, but could not find its matching header file "
                f"{header_path.name} in {folder}. Make sure both files are in the same folder "
                "and have the same base name and capitalization."
            )
        plot_recording(data_path, header_path)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
