"""Step 2: patch signal quality, and the floor / ceiling reference points.

Idea in plain words
-------------------
* Cut every ROI into small 8x8-pixel patches.
* For each patch and each time window, turn its colour trace into a pulse
  (POS) and ask: how much of the signal sits at the heart rate the finger
  sensor reports?  That is the patch SNR in dB.
* floor   = use every pixel inside the ROI polygons (no skin selection).
* ceiling = use the best 30 % of patches.  The patches are chosen on one half
  of the clip and scored on the other half, so the score is not inflated by
  patches that were lucky in the very windows being scored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ippg_v2_refactored as core  # noqa: E402

LOW_HZ = 0.6
HIGH_HZ = 3.0
FILTER_ORDER = 6
PATCH = 8


@dataclass
class PatchData:
    """Colour sums per patch: sum_rgb[N, P, 3] and pixel counts[N, P]."""

    time: np.ndarray
    found: np.ndarray
    fps: float
    sum_rgb: np.ndarray
    counts: np.ndarray
    roi_index: np.ndarray  # which ROI each patch belongs to
    row: np.ndarray
    col: np.ndarray
    valid: np.ndarray  # patch lies mostly inside its polygon
    roi_names: tuple[str, ...]
    roi_grid: tuple[tuple[int, int], ...]  # (rows, cols) per ROI


def build_patches(cache: dict, roi_names: tuple[str, ...], patch: int = PATCH) -> PatchData:
    """Sum RGB and pixel counts inside every patch of every ROI."""

    sums, counts, roi_idx, rows, cols, grids = [], [], [], [], [], []
    for index, name in enumerate(roi_names):
        crops = cache[f"{name}_crops"].astype(np.float64)  # [N, H, W, 3] BGR
        inside = (cache[f"{name}_geom"] > 0).astype(np.float64)  # [N, H, W]
        n, height, width, _ = crops.shape
        if height % patch or width % patch:
            raise ValueError("ROI size must be a multiple of the patch size.")
        grid_rows, grid_cols = height // patch, width // patch
        masked = (crops * inside[..., None])[..., ::-1]  # BGR -> RGB
        shaped = masked.reshape(n, grid_rows, patch, grid_cols, patch, 3)
        sum_rgb = shaped.sum(axis=(2, 4)).reshape(n, grid_rows * grid_cols, 3)
        shaped_mask = inside.reshape(n, grid_rows, patch, grid_cols, patch)
        pixel_counts = shaped_mask.sum(axis=(2, 4)).reshape(n, grid_rows * grid_cols)
        sums.append(sum_rgb)
        counts.append(pixel_counts)
        roi_idx += [index] * (grid_rows * grid_cols)
        rows += [r for r in range(grid_rows) for _ in range(grid_cols)]
        cols += [c for _ in range(grid_rows) for c in range(grid_cols)]
        grids.append((grid_rows, grid_cols))

    sum_rgb = np.concatenate(sums, axis=1)
    pixel_counts = np.concatenate(counts, axis=1)
    found = cache["found"].astype(bool)
    typical = np.median(pixel_counts[found], axis=0) if np.any(found) else 0 * pixel_counts[0]
    return PatchData(
        time=cache["time"],
        found=found,
        fps=float(cache["fps"]),
        sum_rgb=sum_rgb,
        counts=pixel_counts,
        roi_index=np.array(roi_idx),
        row=np.array(rows),
        col=np.array(cols),
        valid=typical >= 0.5 * patch * patch,
        roi_names=tuple(roi_names),
        roi_grid=tuple(grids),
    )


def combine(
    sum_rgb: np.ndarray, counts: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-weighted mean RGB over chosen patches.

    ``weights`` is [P] (same for every frame) or [N, P].  Returns
    (rgb[N, 3] with NaN where nothing was selected, weighted pixel count[N]).
    """

    weights = np.asarray(weights, dtype=float)
    if weights.ndim == 1:
        weights = np.broadcast_to(weights, counts.shape)
    numerator = np.einsum("np,npc->nc", weights, sum_rgb)
    denominator = (weights * counts).sum(axis=1)
    rgb = np.full((counts.shape[0], 3), np.nan)
    usable = denominator > 0
    rgb[usable] = numerator[usable] / denominator[usable, None]
    return rgb, denominator


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN rows of an [N, C] array."""

    filled = values.copy()
    good = np.all(np.isfinite(values), axis=1)
    if good.sum() < 2:
        return filled
    index = np.arange(values.shape[0])
    for channel in range(values.shape[1]):
        filled[:, channel] = np.interp(index, index[good], values[good, channel])
    return filled


def pulse_from_rgb(rgb: np.ndarray, fps: float) -> np.ndarray:
    """POS pulse followed by the pipeline's band-pass filter."""

    pulse = core.calculate_pos(rgb, fps, 1.6)
    return core.bandpass_filter(pulse, fps, LOW_HZ, HIGH_HZ, FILTER_ORDER)


def spectrum_of(pulse: np.ndarray, fps: float, n_fft: int = 8192):
    centred = (pulse - np.mean(pulse)) * np.hanning(pulse.size)
    power = np.abs(np.fft.rfft(centred, n_fft)) ** 2
    return np.fft.rfftfreq(n_fft, d=1.0 / fps), power


def pulse_snr_db(
    pulse: np.ndarray, fps: float, reference_hz: float, half_width_hz: float = 0.1
) -> float:
    """de Haan-style SNR: power near the reference HR and its first harmonic
    against the remaining power in 0.6-3 Hz.  NaN if undefined."""

    frequencies, power = spectrum_of(pulse, fps)
    band = (frequencies >= LOW_HZ) & (frequencies <= HIGH_HZ)
    signal = band & (
        (np.abs(frequencies - reference_hz) <= half_width_hz)
        | (np.abs(frequencies - 2.0 * reference_hz) <= half_width_hz)
    )
    noise = band & ~signal
    signal_power, noise_power = power[signal].sum(), power[noise].sum()
    if signal_power <= 0 or noise_power <= 0:
        return float("nan")
    return float(10.0 * np.log10(signal_power / noise_power))


def peak_bpm(pulse: np.ndarray, fps: float) -> float:
    frequencies, power = spectrum_of(pulse, fps)
    band = (frequencies >= LOW_HZ) & (frequencies <= HIGH_HZ)
    return float(60.0 * frequencies[band][np.argmax(power[band])])


def peak_rate_bpm(signal: np.ndarray, fs: float, max_bpm: float = 180.0) -> float:
    """Rate from counting waveform peaks in time (no FFT).

    Uses the median gap between peaks, so one missed or extra beat does not
    drag the answer.  NaN when fewer than three peaks are found.
    """

    from scipy.signal import find_peaks

    values = np.asarray(signal, dtype=float)
    values = values - np.mean(values)
    spread = float(np.std(values))
    if values.size < 3 or spread <= 1e-12:
        return float("nan")
    peaks, _ = find_peaks(values, distance=max(1, int(fs * 60.0 / max_bpm)),
                          prominence=0.3 * spread)
    if peaks.size < 3:
        return float("nan")
    return float(60.0 / (np.median(np.diff(peaks)) / fs))


def window_peak_bpm(rgb: np.ndarray, i0: int, i1: int, fps: float) -> float:
    """Peak-count rate of the POS pulse built from one window of RGB."""

    segment = rgb[i0:i1]
    if not np.all(np.isfinite(segment)):
        return float("nan")
    try:
        return peak_rate_bpm(pulse_from_rgb(segment, fps), fps)
    except ValueError:
        return float("nan")


def window_metrics(
    rgb: np.ndarray, i0: int, i1: int, fps: float, reference_hz: float
) -> tuple[float, float]:
    """(SNR in dB, absolute BPM error) for one window of an [N, 3] RGB trace."""

    segment = rgb[i0:i1]
    if not np.all(np.isfinite(segment)):
        return float("nan"), float("nan")
    try:
        pulse = pulse_from_rgb(segment, fps)
    except ValueError:
        return float("nan"), float("nan")
    return (
        pulse_snr_db(pulse, fps, reference_hz),
        abs(peak_bpm(pulse, fps) - 60.0 * reference_hz),
    )


def waveform_correlation(
    pulse: np.ndarray,
    reference_pulse: np.ndarray,
    fps: float,
    max_lag_s: float = 0.5,
) -> float:
    """Max Pearson r over integer-frame lags in [-max_lag_s, +max_lag_s]."""

    x = np.asarray(pulse, dtype=float)
    y = np.asarray(reference_pulse, dtype=float)
    if x.size != y.size or x.size < 3 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return float("nan")
    radius = max(0, int(round(max_lag_s * fps)))
    min_overlap = max(3, int(round(0.5 * x.size)))
    best = float("-inf")
    for k in range(-radius, radius + 1):
        if k >= 0:
            a, b = x[k:], y[: y.size - k]
        else:
            a, b = x[: x.size + k], y[-k:]
        if a.size < min_overlap:
            continue
        ac = a - np.mean(a)
        bc = b - np.mean(b)
        denom = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
        if denom <= 1e-12:
            continue
        r = float(np.dot(ac, bc) / denom)
        if r > best:
            best = r
    return best if np.isfinite(best) and best > float("-inf") else float("nan")


def window_correlation(
    rgb: np.ndarray,
    i0: int,
    i1: int,
    fps: float,
    video_time: np.ndarray,
    ref_time: np.ndarray,
    ref_uniform_ppg: np.ndarray,
    max_lag_s: float = 0.5,
) -> float:
    """Correlation between POS+bandpass pulse and identically bandpassed PPG (+-max_lag_s)."""

    segment = rgb[i0:i1]
    if not np.all(np.isfinite(segment)):
        return float("nan")
    try:
        pulse = pulse_from_rgb(segment, fps)
        ppg_seg = np.interp(video_time[i0:i1], ref_time, ref_uniform_ppg)
        ref_pulse = core.bandpass_filter(
            ppg_seg - np.mean(ppg_seg), fps, LOW_HZ, HIGH_HZ, FILTER_ORDER
        )
    except ValueError:
        return float("nan")
    return waveform_correlation(pulse, ref_pulse, fps, max_lag_s=max_lag_s)


def make_windows(
    time: np.ndarray, fps: float, duration_s: float, step_s: float, min_start_s: float
) -> list[tuple[int, int, float, float]]:
    """(first index, last index + 1, start s, end s) for each window."""

    length = int(round(duration_s * fps))
    windows = []
    start = min_start_s
    while start + duration_s <= time[-1]:
        i0 = int(np.searchsorted(time, start))
        if i0 + length <= time.size:
            windows.append((i0, i0 + length, float(time[i0]), float(time[i0 + length - 1])))
        start += step_s
    return windows


def patch_snr_table(
    data: PatchData, windows: list, reference_hz: list[float | None]
) -> np.ndarray:
    """SNR of every patch in every window -> [W, P] (NaN where unusable)."""

    table = np.full((len(windows), data.sum_rgb.shape[1]), np.nan)
    for w, ((i0, i1, _, _), f_ref) in enumerate(zip(windows, reference_hz)):
        if f_ref is None:
            continue
        for p in np.flatnonzero(data.valid):
            single = np.zeros(data.sum_rgb.shape[1])
            single[p] = 1.0
            rgb, _ = combine(data.sum_rgb, data.counts, single)
            table[w, p] = window_metrics(fill_gaps(rgb), i0, i1, data.fps, f_ref)[0]
    return table


def top_patches(
    snr_rows: np.ndarray, valid: np.ndarray, fraction: float = 0.30
) -> np.ndarray:
    """0/1 weights for the best ``fraction`` of valid patches by mean SNR."""

    mean_snr = np.nanmean(snr_rows, axis=0)
    mean_snr[~valid] = np.nan
    ranked = np.flatnonzero(np.isfinite(mean_snr))
    keep = max(1, int(round(fraction * ranked.size)))
    best = ranked[np.argsort(mean_snr[ranked])[::-1][:keep]]
    weights = np.zeros(snr_rows.shape[1])
    weights[best] = 1.0
    return weights


def split_halves(
    windows: list, min_start_s: float, end_s: float
) -> tuple[list[int], list[int], list[int]]:
    """Window indices fully in the first half, fully in the second half, and
    the straddlers (which are left out of the cross-fitted ceiling)."""

    middle = 0.5 * (min_start_s + end_s)
    first = [i for i, w in enumerate(windows) if w[3] <= middle]
    second = [i for i, w in enumerate(windows) if w[2] >= middle]
    straddle = [i for i in range(len(windows)) if i not in first and i not in second]
    return first, second, straddle


def summarise(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "median": float("nan"), "mean": float("nan")}
    return {"n": int(values.size), "median": float(np.median(values)),
            "mean": float(np.mean(values))}
