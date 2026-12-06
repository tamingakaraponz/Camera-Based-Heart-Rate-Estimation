"""Unit tests for Round 3 components (F4 real surface orientation, etc.)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from skin_select import landmarks_cache  # noqa: E402
from skin_select.cache import ROI_NAMES, ROI_SIZE  # noqa: E402


class Round3Tests(unittest.TestCase):
    def test_triangle_angles_flat_vs_tilted(self):
        # Triangle 0: lies in z=0 plane (normal along z -> 0 deg)
        # Triangle 1: tilted 75 degrees around y-axis (z = x * tan(75 deg))
        tan75 = np.tan(np.radians(75.0))
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 10.0 * tan75],
                [0.0, 10.0, 0.0],
            ],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        angles = landmarks_cache.triangle_angles_deg(pts, tris)
        self.assertAlmostEqual(float(angles[0]), 0.0, delta=0.1)
        self.assertAlmostEqual(float(angles[1]), 75.0, delta=0.1)

    def test_f4_real_masks_cuts_tilted_region_and_keeps_flat(self):
        # Single-frame synthetic forehead crop with two triangles:
        # left half flat (0 deg), right half steeply tilted (75 deg)
        w, h = ROI_SIZE["forehead"]
        pts = np.zeros((1, 6, 3), dtype=np.float32)
        tan75 = np.tan(np.radians(75.0))
        # Left triangle covering (0,0)-(48,0)-(0,48) -> flat z=0
        # Right triangle covering (48,0)-(96,0)-(96,48) -> tilted 75 deg
        pts[0] = [
            [0, 0, 0],
            [48, 0, 0],
            [0, 48, 0],
            [48, 0, 0],
            [96, 0, 48 * tan75],
            [96, 48, 48 * tan75],
        ]
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        boxes = np.zeros((1, 3, 4), dtype=np.int32)
        boxes[0, 0] = [0, 0, w, h]
        cache = {"found": np.array([True])}
        geom3d = {"landmarks": pts, "boxes": boxes, "found": np.array([True])}
        removed = landmarks_cache.f4_real_masks(
            cache, geom3d, max_angle_deg=60.0, triangles=tris
        )["forehead"][0]
        self.assertFalse(removed[10, 10])  # inside flat left triangle
        self.assertTrue(removed[10, 80])   # inside tilted right triangle


if __name__ == "__main__":
    unittest.main()
