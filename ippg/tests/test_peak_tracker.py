import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
from peak_tracker import PeakTracker  # noqa: E402

LOW_HZ = 0.6
HIGH_HZ = 3.0


def make_spectrum(freqs: np.ndarray, peaks: dict[float, float]) -> np.ndarray:
    power = np.full_like(freqs, 0.01, dtype=float)
    for bpm, height in peaks.items():
        idx = int(np.argmin(np.abs(freqs - bpm / 60.0)))
        power[idx] = height
    return power


class PeakTrackerTests(unittest.TestCase):
    def test_startup_waits_for_three_agreeing_readings(self):
        freqs = np.arange(0.0, 4.0, 1.0 / 60.0)  # 1 BPM spacing
        tracker = PeakTracker()
        outputs = []
        for target in (110.0, 75.0, 76.0, 75.0):
            pwr = make_spectrum(freqs, {target: 10.0})
            bpm, _, info = tracker.update(freqs, pwr, LOW_HZ, HIGH_HZ)
            outputs.append((bpm, info["mode"], info["anchor_bpm"]))

        self.assertAlmostEqual(outputs[0][0], 110.0)
        self.assertIsNone(outputs[0][2])
        self.assertIsNone(outputs[1][2])
        self.assertIsNone(outputs[2][2])
        self.assertEqual(outputs[3][1], "init")
        self.assertAlmostEqual(outputs[3][2], 75.0)

        # 5th call with a near-tie at 110 should now track near 75
        pwr5 = make_spectrum(freqs, {75.0: 8.5, 110.0: 10.0})
        bpm5, _, info5 = tracker.update(freqs, pwr5, LOW_HZ, HIGH_HZ)
        self.assertEqual(info5["mode"], "track")
        self.assertAlmostEqual(bpm5, 75.0)

    def test_near_tie_picks_peak_closer_to_anchor(self):
        freqs = np.arange(0.0, 4.0, 0.125)  # 7.5 BPM spacing: 97.5, 105.0 (valley), 112.5
        tracker = PeakTracker()
        for _ in range(3):
            tracker.update(freqs, make_spectrum(freqs, {97.5: 10.0}), LOW_HZ, HIGH_HZ)

        pwr = make_spectrum(freqs, {97.5: 10.0, 112.5: 10.3})
        bpm, _, info = tracker.update(freqs, pwr, LOW_HZ, HIGH_HZ)
        self.assertEqual(info["mode"], "track")
        self.assertAlmostEqual(bpm, 97.5)
        self.assertAlmostEqual(info["raw_bpm"], 112.5)

    def test_clear_winner_switches_at_once(self):
        freqs = np.arange(0.0, 4.0, 0.125)
        tracker = PeakTracker()
        for _ in range(3):
            tracker.update(freqs, make_spectrum(freqs, {97.5: 10.0}), LOW_HZ, HIGH_HZ)

        pwr = make_spectrum(freqs, {97.5: 5.0, 75.0: 10.0})
        bpm, _, info = tracker.update(freqs, pwr, LOW_HZ, HIGH_HZ)
        self.assertAlmostEqual(bpm, 75.0)
        self.assertEqual(info["mode"], "track")

    def test_escape_after_three_far_readings(self):
        freqs = np.arange(0.0, 4.0, 0.125)
        tracker = PeakTracker()
        for _ in range(3):
            tracker.update(freqs, make_spectrum(freqs, {97.5: 10.0}), LOW_HZ, HIGH_HZ)

        pwr = make_spectrum(freqs, {97.5: 8.5, 75.0: 10.0})
        r1 = tracker.update(freqs, pwr, LOW_HZ, HIGH_HZ)
        r2 = tracker.update(freqs, pwr, LOW_HZ, HIGH_HZ)
        r3 = tracker.update(freqs, pwr, LOW_HZ, HIGH_HZ)
        self.assertAlmostEqual(r1[0], 97.5)
        self.assertEqual(r1[2]["mode"], "track")
        self.assertAlmostEqual(r2[0], 97.5)
        self.assertEqual(r2[2]["mode"], "track")
        self.assertAlmostEqual(r3[0], 75.0)
        self.assertEqual(r3[2]["mode"], "escape")

    def test_reset_clears_anchor(self):
        freqs = np.arange(0.0, 4.0, 0.125)
        tracker = PeakTracker()
        for _ in range(3):
            tracker.update(freqs, make_spectrum(freqs, {97.5: 10.0}), LOW_HZ, HIGH_HZ)
        self.assertIsNotNone(tracker.anchor)
        tracker.reset()
        self.assertIsNone(tracker.anchor)
        self.assertEqual(tracker.init, [])
        self.assertEqual(tracker.escape_count, 0)

    def test_self_snr_db_peak_hz_matches_default(self):
        freqs = np.arange(0.0, 4.0, 0.125)
        pwr = make_spectrum(freqs, {75.0: 8.5, 105.0: 10.0})
        snr_default, pk_default = live.self_snr_db(freqs, pwr, LOW_HZ, HIGH_HZ)
        snr_same, pk_same = live.self_snr_db(freqs, pwr, LOW_HZ, HIGH_HZ, peak_hz=pk_default)
        self.assertEqual(snr_default, snr_same)
        self.assertEqual(pk_default, pk_same)
        snr_alt, pk_alt = live.self_snr_db(freqs, pwr, LOW_HZ, HIGH_HZ, peak_hz=75.0 / 60.0)
        self.assertAlmostEqual(pk_alt, 75.0 / 60.0)
        self.assertNotEqual(snr_alt, snr_default)

    def test_live_estimator_tracking_false_matches_baseline(self):
        cfg = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
        est_default = live.LiveEstimator(cfg, window_s=8.0, fixed_fps=30.0)
        est_false = live.LiveEstimator(cfg, window_s=8.0, fixed_fps=30.0, tracking=False)
        rng = np.random.default_rng(42)
        for k in range(360):
            t = (k + 1) / 30.0
            pulse = np.sin(2.0 * np.pi * 1.25 * t)
            rgb = np.array([150.0 + pulse, 120.0 + 2.0 * pulse, 100.0 + 0.5 * pulse]) + rng.normal(0, 0.05, 3)
            r1 = est_default.push(t, rgb, "valid")
            r2 = est_false.push(t, rgb, "valid")
            if r1 is None or r2 is None:
                self.assertEqual(r1, r2)
            else:
                self.assertEqual(r1.status, r2.status)
                self.assertEqual(r1.bpm, r2.bpm)
                self.assertEqual(r1.snr_db, r2.snr_db)
                self.assertEqual(r1.quality, r2.quality)


if __name__ == "__main__":
    unittest.main()
