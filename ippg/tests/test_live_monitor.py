"""Checks for the live monitor's estimator, frame-rate and self-SNR helpers."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402


def synthetic_rgb(times: np.ndarray, bpm: float, noise: float = 0.0, seed: int = 1) -> np.ndarray:
    """Skin-like RGB with a small pulse along the blood-absorption direction."""

    pulse = np.sin(2 * np.pi * bpm / 60 * times)
    base = np.array([180.0, 120.0, 100.0])
    direction = np.array([0.33, 0.77, 0.53])
    rng = np.random.default_rng(seed)
    return base * (1 + 0.004 * pulse[:, None] * direction) + noise * rng.normal(size=(times.size, 3))


class SelfSnrTests(unittest.TestCase):
    def setUp(self):
        self.f = np.linspace(0, 5, 501)

    def test_clean_peak_has_high_snr_and_right_frequency(self):
        power = np.full(self.f.size, 1e-4)
        power[np.argmin(abs(self.f - 1.2))] = 1.0
        snr, peak = live.self_snr_db(self.f, power, 0.6, 3.0)
        self.assertAlmostEqual(peak, 1.2, places=2)
        self.assertGreater(snr, 10)

    def test_flat_spectrum_has_low_snr(self):
        snr, _ = live.self_snr_db(self.f, np.ones(self.f.size), 0.6, 3.0)
        self.assertLess(snr, -5)

    def test_empty_band_is_nan(self):
        snr, peak = live.self_snr_db(self.f, np.zeros(self.f.size), 0.6, 3.0)
        self.assertTrue(np.isnan(snr) and np.isnan(peak))


class QualityLevelTests(unittest.TestCase):
    def test_levels_follow_the_thresholds(self):
        self.assertEqual(live.quality_level(5.0), "good")
        self.assertEqual(live.quality_level(0.0), "good")  # boundary belongs to the better level
        self.assertEqual(live.quality_level(-1.0), "fair")
        self.assertEqual(live.quality_level(-2.0), "fair")
        self.assertEqual(live.quality_level(-2.1), "poor")
        self.assertEqual(live.quality_level(-9.0), "poor")

    def test_missing_or_nan_is_unknown_not_poor(self):
        self.assertEqual(live.quality_level(float("nan")), "unknown")
        self.assertEqual(live.quality_level(None), "unknown")

    def test_infinite_snr_is_good(self):
        self.assertEqual(live.quality_level(float("inf")), "good")


class MeasureFpsTests(unittest.TestCase):
    def test_regular_clock(self):
        self.assertAlmostEqual(live.measure_fps(np.arange(60) / 30.0), 30.0, places=6)

    def test_short_or_broken_input_falls_back(self):
        self.assertEqual(live.measure_fps(np.array([0.0, 0.1])), 30.0)
        self.assertEqual(live.measure_fps(np.zeros(10)), 30.0)


class LiveEstimatorTests(unittest.TestCase):
    def run_clip(self, rgb_for, seconds=15.0, fps=30.0):
        config = core.IPPGConfig(show_preview=False)
        estimator = live.LiveEstimator(config, window_s=10.0)
        times = np.arange(1, int(seconds * fps)) / fps
        rgb = rgb_for(times)
        readings = [r for t, v in zip(times, rgb) if (r := estimator.push(float(t), v)) is not None]
        return readings

    def test_waits_for_a_full_window_then_finds_the_rate(self):
        readings = self.run_clip(lambda t: synthetic_rgb(t, 72.0, noise=0.05))
        self.assertTrue(all(r.status != "estimated" for r in readings if r.time_s < 9.5))
        late = [r for r in readings if r.status == "estimated"]
        self.assertGreaterEqual(len(late), 4)
        for reading in late:
            self.assertAlmostEqual(reading.bpm, 72.0, delta=6.0)
            self.assertGreater(reading.snr_db, 0.0)
            self.assertIsNotNone(reading.pulse)

    def test_one_reading_per_second(self):
        readings = self.run_clip(lambda t: synthetic_rgb(t, 90.0))
        gaps = np.diff([r.time_s for r in readings])
        self.assertTrue(np.allclose(gaps, 1.0, atol=1 / 30 + 1e-9))

    def test_missing_face_frames_give_no_estimate(self):
        config = core.IPPGConfig(show_preview=False)
        estimator = live.LiveEstimator(config, window_s=10.0)
        readings = [estimator.push(t / 30, None, "face_missing") for t in range(1, 400)]
        self.assertTrue(all(r is None or r.status != "estimated" for r in readings))

    def test_fixed_fps_overrides_the_measured_rate(self):
        config = core.IPPGConfig(show_preview=False, denoise="none")
        estimator = live.LiveEstimator(config, window_s=10.0, fixed_fps=30.0)
        times = np.arange(1, 25 * 14) / 25.0  # camera really runs at 25 FPS
        readings = [r for t, v in zip(times, synthetic_rgb(times, 72.0, noise=0.05))
                    if (r := estimator.push(float(t), v)) is not None]
        late = [r for r in readings if r.status == "estimated"]
        self.assertTrue(late)
        self.assertTrue(all(r.fps == 30.0 for r in readings))
        self.assertAlmostEqual(np.median(np.diff(estimator.last_stages["time_seconds"])), 1 / 30)
        self.assertAlmostEqual(late[-1].bpm, 72.0, delta=6.0)

    def test_reset_clears_history(self):
        config = core.IPPGConfig(show_preview=False)
        estimator = live.LiveEstimator(config, window_s=10.0)
        for t in range(1, 30):
            estimator.push(t / 30, np.array([180.0, 120.0, 100.0]))
        estimator.reset()
        self.assertEqual(len(estimator.buffer.items), 0)
        self.assertIsNone(estimator.latest)
        estimator.push(0.5, np.array([180.0, 120.0, 100.0]))  # earlier time is fine after reset


class ZeroPadTests(unittest.TestCase):
    """B1: zero-padding x8 reads a peak that falls between the 6 BPM-wide bins of a 10 s window."""

    def run_web(self, bpm, **kwargs):
        config = core.IPPGConfig(show_preview=False, denoise="none")
        estimator = live.LiveEstimator(config, window_s=10.0, fixed_fps=30.0, **kwargs)
        times = np.arange(1, 30 * 13) / 30.0
        readings = [r for t, v in zip(times, synthetic_rgb(times, bpm, noise=0.02))
                    if (r := estimator.push(float(t), v)) is not None]
        return [r for r in readings if r.status == "estimated"]

    def test_padding_moves_the_reading_closer_to_the_true_rate(self):
        coarse = self.run_web(75.0, pad_factor=1)[-1].bpm
        fine = self.run_web(75.0, pad_factor=8)[-1].bpm
        self.assertLess(abs(fine - 75.0), abs(coarse - 75.0))
        self.assertLessEqual(abs(fine - coarse), 6.0 + 1e-9)  # stays within one coarse bin

    def test_pad_factor_one_is_the_old_answer(self):
        config = core.IPPGConfig(show_preview=False, denoise="none")
        estimator = live.LiveEstimator(config, window_s=10.0, fixed_fps=30.0, pad_factor=1)
        times = np.arange(1, 30 * 13) / 30.0
        for t, v in zip(times, synthetic_rgb(times, 75.0, noise=0.02)):
            reading = estimator.push(float(t), v)
            if reading is not None and reading.status == "estimated":
                s = estimator.last_stages
                coarse = core.estimate_heart_rate(s["frequencies_hz"], np.sqrt(s["power"]),
                                                  config.forehead_low_hz, config.forehead_high_hz)
                self.assertEqual(reading.bpm, coarse)

    def test_display_is_an_ema_of_the_readings(self):
        readings = self.run_web(75.0, display_alpha=0.6)
        self.assertEqual(readings[0].display_bpm, readings[0].bpm)
        shown = readings[0].bpm
        for reading in readings[1:]:
            shown = 0.6 * reading.bpm + 0.4 * shown
            self.assertAlmostEqual(reading.display_bpm, shown)


if __name__ == "__main__":
    unittest.main()
