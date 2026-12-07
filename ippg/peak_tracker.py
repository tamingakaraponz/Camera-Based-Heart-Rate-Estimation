"""Spectrum peak tracker (B2): reduces big BPM jumps by preferring candidates near the last rate."""

from __future__ import annotations

import numpy as np


class PeakTracker:
    """Track heart-rate spectral peaks across consecutive readings."""

    def __init__(
        self,
        close_ratio: float = 0.80,
        max_candidates: int = 3,
        init_readings: int = 3,
        init_agree_bpm: float = 3.0,
        escape_readings: int = 3,
        far_bpm: float = 3.0,
    ) -> None:
        self.close_ratio = float(close_ratio)
        self.max_candidates = int(max_candidates)
        self.init_readings = int(init_readings)
        self.init_agree_bpm = float(init_agree_bpm)
        self.escape_readings = int(escape_readings)
        self.far_bpm = float(far_bpm)
        self.anchor: float | None = None
        self.init: list[float] = []
        self.escape_count: int = 0

    def reset(self) -> None:
        self.anchor = None
        self.init = []
        self.escape_count = 0

    def update(
        self,
        frequencies_hz: np.ndarray,
        power: np.ndarray,
        low_hz: float,
        high_hz: float,
    ) -> tuple[float, float, dict]:
        """Choose (bpm, peak_hz, info) from an estimated reading's spectrum."""

        freqs = np.asarray(frequencies_hz, dtype=float)
        pwr = np.asarray(power, dtype=float)
        band = (freqs >= low_hz) & (freqs <= high_hz)
        f_band = freqs[band]
        p_band = pwr[band]
        if p_band.size == 0:
            raise ValueError("No frequency bins inside the heart-rate band")

        if p_band.size == 1:
            peak_indices = [0]
        else:
            peak_indices = []
            for i in range(p_band.size):
                left_ok = True if i == 0 else p_band[i] > p_band[i - 1]
                right_ok = True if i == p_band.size - 1 else p_band[i] > p_band[i + 1]
                if left_ok and right_ok:
                    peak_indices.append(i)
            if not peak_indices:
                peak_indices = [int(np.argmax(p_band))]

        peaks_desc = sorted(
            ((float(p_band[i]), float(f_band[i]), float(60.0 * f_band[i])) for i in peak_indices),
            key=lambda item: (-item[0], item[1]),
        )
        raw_power, raw_hz, raw_bpm = peaks_desc[0]

        if self.anchor is None:
            self.init.append(raw_bpm)
            if len(self.init) > self.init_readings:
                self.init = self.init[-self.init_readings:]
            if (
                len(self.init) == self.init_readings
                and (max(self.init) - min(self.init)) <= self.init_agree_bpm
            ):
                self.anchor = float(np.median(self.init))
            info = {
                "raw_bpm": raw_bpm,
                "mode": "init",
                "n_candidates": 1,
                "anchor_bpm": self.anchor,
            }
            return raw_bpm, raw_hz, info

        threshold = self.close_ratio * raw_power
        candidates = [p for p in peaks_desc if p[0] >= threshold][: self.max_candidates]
        chosen_power, chosen_hz, chosen_bpm = min(
            candidates,
            key=lambda p: (abs(p[2] - self.anchor), -p[0]),
        )

        if abs(raw_bpm - chosen_bpm) > self.far_bpm:
            self.escape_count += 1
        else:
            self.escape_count = 0

        if self.escape_count >= self.escape_readings:
            chosen_power, chosen_hz, chosen_bpm = raw_power, raw_hz, raw_bpm
            self.escape_count = 0
            mode = "escape"
        else:
            mode = "track"

        self.anchor = chosen_bpm
        info = {
            "raw_bpm": raw_bpm,
            "mode": mode,
            "n_candidates": len(candidates),
            "anchor_bpm": self.anchor,
        }
        return chosen_bpm, chosen_hz, info
