"""S1: the project's current adaptive YCrCb skin test, run on cached crops.

The detector learns the person's skin colour from the first 2 s, then marks
pixels inside those limits.  It runs here on resized crops, so it is close to
but not byte-identical with run_ippg.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ippg_v2_refactored as core  # noqa: E402

from .cache import ROI_NAMES  # noqa: E402

MIN_SKIN_PIXELS = 20


def s1_rgb(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """(mean RGB [N, 3] with NaN before calibration or without a face,
    selected pixel count [N])."""

    config = core.IPPGConfig(show_preview=False)
    detector = core.AdaptiveSkinDetector(config)
    n = cache["time"].size
    rgb = np.full((n, 3), np.nan)
    counts = np.zeros(n)
    dummy_box = (0, 0, 0, 0)

    for i in range(n):
        if not cache["found"][i]:
            continue
        crop = {name: cache[f"{name}_crops"][i] for name in ROI_NAMES}
        geom = {name: cache[f"{name}_geom"][i] for name in ROI_NAMES}
        regions = core.FaceRegions(
            forehead=crop["forehead"], left_cheek=crop["left_cheek"],
            right_cheek=crop["right_cheek"], face_box=dummy_box,
            forehead_box=dummy_box, left_cheek_box=dummy_box,
            right_cheek_box=dummy_box, forehead_geometry=geom["forehead"],
            left_cheek_geometry=geom["left_cheek"],
            right_cheek_geometry=geom["right_cheek"],
        )
        detector.calibrate(regions, float(cache["time"][i]))
        total = np.zeros(3)
        count = 0
        for name in ROI_NAMES:
            mask = detector.create_mask(crop[name], geom[name], name)
            pixels = crop[name][mask > 0]
            if pixels.size:
                total += pixels.astype(np.float64).sum(axis=0)
                count += pixels.shape[0]
        if detector.ready and count >= MIN_SKIN_PIXELS:
            rgb[i] = (total / count)[::-1]  # BGR -> RGB
            counts[i] = count
    return rgb, counts
