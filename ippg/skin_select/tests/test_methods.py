"""Mask sanity checks on a tiny hand-made cache."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from skin_select import methods  # noqa: E402
from skin_select.cache import ROI_NAMES, ROI_SIZE  # noqa: E402

SKIN_BGR = (110, 130, 190)  # a plausible skin tone


def tiny_cache(frames: int = 4) -> dict:
    cache = {"time": np.arange(frames) / 30.0, "found": np.ones(frames, bool), "fps": 30.0}
    for name in ROI_NAMES:
        w, h = ROI_SIZE[name]
        crops = np.zeros((frames, h, w, 3), np.uint8)
        crops[:] = SKIN_BGR
        crops[:, 20, 20] = (255, 255, 255)  # glare pixel
        crops[:, 25, 25] = (5, 5, 5)  # hair or shadow pixel
        cache[f"{name}_crops"] = crops
        cache[f"{name}_geom"] = np.full((frames, h, w), 255, np.uint8)
    return cache


class MethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tiny_cache()
        cls.feats = {n: methods.features(cls.cache[f"{n}_crops"]) for n in ROI_NAMES}

    def test_glare_filter_flags_white_pixel_only(self):
        removed = methods.f1_glare(self.cache, self.feats)["forehead"][0]
        self.assertTrue(removed[20, 20])
        self.assertFalse(removed[10, 10])
        self.assertFalse(removed[25, 25])

    def test_dark_filter_flags_black_pixel_not_skin(self):
        removed = methods.f2_hair_shadow(self.cache, self.feats)["forehead"][0]
        self.assertTrue(removed[25, 25])
        self.assertFalse(removed[40, 80])

    def test_fixed_box_keeps_skin_drops_white_and_black(self):
        kept = methods.s2_fixed_ycrcb(self.cache, self.feats)["forehead"][0]
        self.assertTrue(kept[10, 10])
        self.assertFalse(kept[20, 20])
        self.assertFalse(kept[25, 25])

    def test_cheek_chroma_keeps_same_colour_as_cheeks(self):
        kept = methods.s3_cheek_chroma(self.cache, self.feats)["forehead"][0]
        self.assertTrue(kept[10, 10])
        self.assertFalse(kept[25, 25] and kept[20, 20])

    def test_edge_erosion_removes_the_outer_ring_only(self):
        removed = methods.f4_edge_erode(self.cache, self.feats)["left_cheek"][0]
        self.assertTrue(removed[0, 0])
        self.assertTrue(removed[methods.EDGE_ERODE_PIXELS - 1, 30])
        self.assertFalse(removed[30, 30])

    def test_candidate_combines_base_and_filters(self):
        base = methods.s0_all(self.cache, self.feats)
        removal = [methods.f1_glare(self.cache, self.feats)]
        masks = methods.build_candidate(base, removal)["forehead"][0]
        self.assertFalse(masks[20, 20])
        self.assertTrue(masks[25, 25])  # S0 + F1 does not touch the dark pixel

    def test_masked_rgb_averages_selected_pixels_in_rgb_order(self):
        masks = {n: np.ones(self.cache[f"{n}_geom"].shape, bool) for n in ROI_NAMES}
        for n in ROI_NAMES:  # keep only plain skin pixels
            masks[n][:, 20, 20] = False
            masks[n][:, 25, 25] = False
        rgb, count = methods.masked_rgb(self.cache, masks)
        self.assertTrue(np.allclose(rgb[0], SKIN_BGR[::-1]))
        self.assertTrue(np.all(count > 1000))


if __name__ == "__main__":
    unittest.main()
