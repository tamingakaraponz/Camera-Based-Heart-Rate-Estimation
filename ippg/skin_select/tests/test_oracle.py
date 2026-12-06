"""Synthetic checks: the measuring tool must prefer skin over hair and glare.

Run:  python -m unittest discover -s ippg/skin_select/tests
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from skin_select import oracle  # noqa: E402

FPS = 30.0
SECONDS = 62.0
HEART_HZ = 1.2
SKIN, HAIR, GLARE = 0, 1, 2


def synthetic_patches(seed: int = 0) -> tuple[oracle.PatchData, np.ndarray]:
    """100 patches: 50 % skin that pulses, 30 % hair, 20 % glare (no pulse)."""

    rng = np.random.default_rng(seed)
    n = int(SECONDS * FPS)
    time = np.arange(n) / FPS
    kinds = np.array([SKIN] * 50 + [HAIR] * 30 + [GLARE] * 20)
    p = kinds.size
    pulse = np.sin(2 * np.pi * HEART_HZ * time)
    direction = np.array([0.3, 1.0, 0.5])  # relative colour change of blood volume

    # Head motion shifts hair edges and glare together, at a frequency that is
    # neither the heart rate nor its harmonic, with a colour change POS cannot
    # cancel.  This is what makes non-skin pixels harmful, not just useless.
    motion = 0.03 * np.sin(2 * np.pi * 1.9 * time + 0.7)
    motion_direction = np.array([0.2, 1.0, 0.3])

    mean_rgb = {SKIN: np.array([190.0, 130, 110]), HAIR: np.array([40.0, 30, 25]),
                GLARE: np.array([250.0, 240, 235])}
    rgb = np.zeros((n, p, 3))
    for j, kind in enumerate(kinds):
        drift = np.cumsum(rng.normal(0, 0.0004, n))  # slow wandering, no pulse
        noise = rng.normal(0, 0.002 if kind == SKIN else 0.01, (n, 3))
        if kind == SKIN:
            modulation = 0.01 * pulse[:, None] * direction
        else:
            modulation = motion[:, None] * motion_direction
        rgb[:, j, :] = mean_rgb[kind] * (1 + modulation + drift[:, None] + noise)
    counts = np.full((n, p), 64.0)
    data = oracle.PatchData(
        time=time, found=np.ones(n, bool), fps=FPS, sum_rgb=rgb * counts[..., None],
        counts=counts, roi_index=np.zeros(p, int), row=np.arange(p) // 10,
        col=np.arange(p) % 10, valid=np.ones(p, bool), roi_names=("synthetic",),
        roi_grid=((10, 10),))
    return data, kinds


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.kinds = synthetic_patches()
        cls.windows = oracle.make_windows(cls.data.time, FPS, 10.0, 5.0, 3.0)
        cls.f_ref = [HEART_HZ] * len(cls.windows)
        cls.table = oracle.patch_snr_table(cls.data, cls.windows, cls.f_ref)

    def test_windows_exist(self):
        self.assertGreaterEqual(len(self.windows), 8)

    def test_skin_patches_beat_hair_and_glare(self):
        mean = np.nanmean(self.table, axis=0)
        skin, hair, glare = (mean[self.kinds == k].mean() for k in (SKIN, HAIR, GLARE))
        self.assertGreater(skin - hair, 5.0, f"skin {skin:.1f} dB vs hair {hair:.1f} dB")
        self.assertGreater(skin - glare, 5.0, f"skin {skin:.1f} dB vs glare {glare:.1f} dB")

    def test_top_patches_are_skin(self):
        weights = oracle.top_patches(self.table, self.data.valid, 0.30)
        self.assertEqual(int(weights.sum()), 30)
        self.assertTrue(np.all(self.kinds[weights > 0] == SKIN))

    def test_floor_is_worse_than_skin_only(self):
        floor_rgb, _ = oracle.combine(self.data.sum_rgb, self.data.counts, np.ones(100))
        best_rgb, _ = oracle.combine(self.data.sum_rgb, self.data.counts,
                                     oracle.top_patches(self.table, self.data.valid, 0.30))
        i0, i1, _, _ = self.windows[2]
        floor_snr, _ = oracle.window_metrics(floor_rgb, i0, i1, FPS, HEART_HZ)
        best_snr, best_error = oracle.window_metrics(best_rgb, i0, i1, FPS, HEART_HZ)
        self.assertGreater(best_snr, floor_snr + 3.0)
        self.assertLess(best_error, 3.0)

    def test_snr_pure_tone_versus_wrong_frequency(self):
        t = np.arange(int(10 * FPS)) / FPS
        tone = np.sin(2 * np.pi * HEART_HZ * t)
        right = oracle.pulse_snr_db(tone, FPS, HEART_HZ)
        wrong = oracle.pulse_snr_db(tone, FPS, 2.5)
        self.assertGreater(right, wrong + 10.0)

    def test_noise_has_low_snr(self):
        rng = np.random.default_rng(1)
        noise = rng.normal(size=int(10 * FPS))
        self.assertLess(oracle.pulse_snr_db(noise, FPS, HEART_HZ), 0.0)

    def test_crossfit_halves_do_not_overlap(self):
        first, second, straddle = oracle.split_halves(self.windows, 3.0, float(self.data.time[-1]))
        self.assertFalse(set(first) & set(second))
        self.assertTrue(first and second)
        middle = 0.5 * (3.0 + float(self.data.time[-1]))
        self.assertTrue(all(self.windows[i][3] <= middle for i in first))
        self.assertTrue(all(self.windows[i][2] >= middle for i in second))
        self.assertEqual(len(first) + len(second) + len(straddle), len(self.windows))

    def test_peak_count_matches_known_rate(self):
        t = np.arange(int(10 * FPS)) / FPS
        rate = oracle.peak_rate_bpm(np.sin(2 * np.pi * HEART_HZ * t), FPS)
        self.assertAlmostEqual(rate, 60 * HEART_HZ, delta=2.0)

    def test_peak_count_survives_one_missing_beat(self):
        """The median gap, not the mean, so a dropped beat barely moves it."""
        t = np.arange(int(12 * FPS)) / FPS
        wave = np.sin(2 * np.pi * HEART_HZ * t)
        wave[(t > 5.0) & (t < 5.8)] = 0.0  # one beat flattened
        rate = oracle.peak_rate_bpm(wave, FPS)
        self.assertAlmostEqual(rate, 60 * HEART_HZ, delta=4.0)

    def test_peak_count_gives_nan_for_flat_or_noise_free_of_peaks(self):
        self.assertTrue(np.isnan(oracle.peak_rate_bpm(np.zeros(300), FPS)))
        self.assertTrue(np.isnan(oracle.peak_rate_bpm(np.array([1.0, 2.0]), FPS)))

    def test_peak_count_ignores_dicrotic_notch_when_fft_would_not(self):
        """A beat with a small second bump: peaks must still count one per beat."""
        t = np.arange(int(12 * FPS)) / FPS
        main = np.sin(2 * np.pi * HEART_HZ * t)
        bump = 0.25 * np.sin(2 * np.pi * 2 * HEART_HZ * t + 1.0)
        rate = oracle.peak_rate_bpm(main + bump, FPS)
        self.assertAlmostEqual(rate, 60 * HEART_HZ, delta=4.0)

    def test_window_peak_bpm_on_synthetic_skin(self):
        weights = np.zeros(100)
        weights[self.kinds == SKIN] = 1.0
        rgb, _ = oracle.combine(self.data.sum_rgb, self.data.counts, weights)
        i0, i1, _, _ = self.windows[2]
        rate = oracle.window_peak_bpm(rgb, i0, i1, FPS)
        self.assertAlmostEqual(rate, 60 * HEART_HZ, delta=4.0)

    def test_combine_ignores_unselected_patches(self):
        weights = np.zeros(100)
        weights[0] = 1.0
        rgb, count = oracle.combine(self.data.sum_rgb, self.data.counts, weights)
        expected = self.data.sum_rgb[:, 0, :] / self.data.counts[:, :1]
        self.assertTrue(np.allclose(rgb, expected))
        self.assertTrue(np.all(count == 64.0))

    def test_waveform_correlation_same_vs_different_frequency(self):
        t = np.arange(int(10 * FPS)) / FPS
        s1 = np.sin(2 * np.pi * HEART_HZ * t)
        s2_shifted = np.sin(2 * np.pi * HEART_HZ * (t - 0.25))  # within +-0.5 s lag
        s_diff = np.sin(2 * np.pi * 2.1 * t)
        self.assertGreater(oracle.waveform_correlation(s1, s2_shifted, FPS), 0.99)
        self.assertLess(oracle.waveform_correlation(s1, s_diff, FPS), 0.25)

    def test_window_correlation_matches_synthetic_skin_and_rejects_wrong_freq(self):
        weights = np.zeros(100)
        weights[self.kinds == SKIN] = 1.0
        rgb, _ = oracle.combine(self.data.sum_rgb, self.data.counts, weights)
        i0, i1, _, _ = self.windows[2]
        t = self.data.time
        good_ppg = np.sin(2 * np.pi * HEART_HZ * t)
        bad_ppg = np.sin(2 * np.pi * 2.3 * t)
        self.assertGreater(
            oracle.window_correlation(rgb, i0, i1, FPS, t, t, good_ppg), 0.9
        )
        self.assertLess(
            oracle.window_correlation(rgb, i0, i1, FPS, t, t, bad_ppg), 0.3
        )


if __name__ == "__main__":
    unittest.main()
