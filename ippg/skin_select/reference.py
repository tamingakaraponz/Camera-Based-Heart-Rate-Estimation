"""Reference PPG: the heart rate (Hz) the finger sensor shows in a window.

The reference is used only to score methods.  Methods themselves never see it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_ground_truth import analyze_file  # noqa: E402


@dataclass
class Reference:
    time: np.ndarray  # uniform time axis, seconds from the first sample
    filtered: np.ndarray  # band-passed PPG on the uniform axis
    fs: float
    original_time: np.ndarray  # stored timestamps, used to find sensor gaps
    path: str
    uniform_ppg: np.ndarray | None = None  # unfiltered uniform PPG for matched-filter correlation


def load_reference(path: Path) -> Reference:
    result = analyze_file(Path(path))
    return Reference(
        time=np.asarray(result.time, dtype=float),
        filtered=np.asarray(result.filtered_ppg, dtype=float),
        fs=float(result.fps),
        original_time=np.asarray(result.original_time, dtype=float),
        path=str(path),
        uniform_ppg=np.asarray(result.uniform_ppg, dtype=float),
    )


def window_peak_bpm(ref: Reference, start_s: float, end_s: float) -> float:
    """PPG rate by counting peaks in time (a ruler independent of the FFT)."""

    from .oracle import peak_rate_bpm

    selected = (ref.time >= start_s) & (ref.time <= end_s)
    return peak_rate_bpm(ref.filtered[selected], ref.fs)


def window_reference_hz(
    ref: Reference,
    start_s: float,
    end_s: float,
    max_gap_s: float = 0.5,
    low_hz: float = 0.6,
    high_hz: float = 3.0,
    n_fft: int = 1 << 16,
) -> float | None:
    """Dominant PPG frequency in [start_s, end_s], or ``None`` if unusable."""

    stored = ref.original_time
    inside = stored[(stored >= start_s) & (stored <= end_s)]
    if inside.size < 2:
        return None
    edges = np.concatenate(([start_s], inside, [end_s]))
    if np.max(np.diff(edges)) > max_gap_s:
        return None

    selected = (ref.time >= start_s) & (ref.time <= end_s)
    segment = ref.filtered[selected]
    if segment.size < int(2 * ref.fs):
        return None
    segment = (segment - np.mean(segment)) * np.hanning(segment.size)
    spectrum = np.abs(np.fft.rfft(segment, n_fft))
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / ref.fs)
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(band) or np.max(spectrum[band]) <= 1e-12:
        return None
    return float(frequencies[band][np.argmax(spectrum[band])])
