"""Quick-race candidates: skin classifiers (S*) and noise filters (F*).

Every function works on a whole clip at once and returns boolean masks
[N, H, W] per ROI.  Classifiers say "this pixel looks like skin"; filters say
"throw this pixel away".  A candidate is ``classifier & ~filters``.

Rough by design.  Thresholds are first guesses, not tuned values.
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ippg_v2_refactored as core  # noqa: E402

from .cache import ROI_NAMES  # noqa: E402

CONFIG = core.IPPGConfig(show_preview=False)
GLARE_SATURATION_MAX = 35  # HSV S below this (washed out) ...
GLARE_VALUE_MIN = 215  # ... and V above this (very bright) counts as glare
DARK_VALUE_MAX = 60  # darker than this is hair or shadow
# First guess was 14 with a 3x3 dilation; on Subject 5 that flagged 82% of the
# forehead (skin texture and video block noise, not hair).  Retuned once to 40,
# no dilation, after looking at the masks on development subjects 5 and 8.
TEXTURE_LAPLACIAN_MIN = 40  # strong local edges: hair strands, eyebrows
EDGE_ERODE_PIXELS = 3  # F4-lite: drop this many pixels inside the polygon edge (was 5: kept only 31%)
CHEEK_CHROMA_HALF_WIDTH = 9  # S3: how far from the cheek colour still counts
CALIBRATION_SECONDS = 3.0


def _stack(crops: np.ndarray) -> np.ndarray:
    n, h, w, c = crops.shape
    return np.ascontiguousarray(crops.reshape(n * h, w, c))


def features(crops_bgr: np.ndarray) -> dict:
    """YCrCb, HSV and a Laplacian edge strength for every pixel of a ROI."""

    n, h, w, _ = crops_bgr.shape
    flat = _stack(crops_bgr)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    return {
        "ycrcb": cv2.cvtColor(flat, cv2.COLOR_BGR2YCrCb).reshape(n, h, w, 3),
        "hsv": cv2.cvtColor(flat, cv2.COLOR_BGR2HSV).reshape(n, h, w, 3),
        "edge": np.abs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3)).reshape(n, h, w),
    }


def inside_masks(cache: dict) -> dict[str, np.ndarray]:
    return {name: cache[f"{name}_geom"] > 0 for name in ROI_NAMES}


# ---------- classifiers ----------

def s0_all(cache, feats) -> dict[str, np.ndarray]:
    """No selection: every pixel inside the polygon."""
    return inside_masks(cache)


def s2_fixed_ycrcb(cache, feats) -> dict[str, np.ndarray]:
    """Textbook skin box in YCrCb plus the pipeline's saturation / value floors."""
    out = {}
    for name in ROI_NAMES:
        cr, cb = feats[name]["ycrcb"][..., 1], feats[name]["ycrcb"][..., 2]
        s, v = feats[name]["hsv"][..., 1], feats[name]["hsv"][..., 2]
        out[name] = (
            (cr >= CONFIG.skin_cr_min) & (cr <= CONFIG.skin_cr_max)
            & (cb >= CONFIG.skin_cb_min) & (cb <= CONFIG.skin_cb_max)
            & (s >= CONFIG.skin_saturation_min) & (v >= CONFIG.skin_value_min)
        )
    return {name: out[name] & (cache[f"{name}_geom"] > 0) for name in ROI_NAMES}


def s3_cheek_chroma(cache, feats) -> dict[str, np.ndarray]:
    """Keep pixels whose colour (Cr, Cb only, brightness ignored) is close to
    this person's cheek colour, learnt from the first seconds of the clip."""
    early = (cache["time"] < CALIBRATION_SECONDS) & cache["found"]
    samples = []
    for name in ("left_cheek", "right_cheek"):
        inside = cache[f"{name}_geom"][early] > 0
        chroma = feats[name]["ycrcb"][early][..., 1:3][inside]
        samples.append(chroma)
    reference = np.median(np.concatenate(samples, axis=0), axis=0)
    out = {}
    for name in ROI_NAMES:
        cr, cb = feats[name]["ycrcb"][..., 1], feats[name]["ycrcb"][..., 2]
        close = (np.abs(cr.astype(int) - reference[0]) <= CHEEK_CHROMA_HALF_WIDTH) & (
            np.abs(cb.astype(int) - reference[1]) <= CHEEK_CHROMA_HALF_WIDTH)
        out[name] = close & (cache[f"{name}_geom"] > 0)
    return out


def s1_adaptive(cache, feats) -> dict[str, np.ndarray]:
    """The project's current detector (learns YCrCb limits from the first 2 s)."""
    n = cache["time"].size
    masks = {name: np.zeros(cache[f"{name}_geom"].shape, dtype=bool) for name in ROI_NAMES}
    detector = core.AdaptiveSkinDetector(CONFIG)
    dummy = (0, 0, 0, 0)
    for i in range(n):
        if not cache["found"][i]:
            continue
        crop = {name: cache[f"{name}_crops"][i] for name in ROI_NAMES}
        geom = {name: cache[f"{name}_geom"][i] for name in ROI_NAMES}
        regions = core.FaceRegions(
            forehead=crop["forehead"], left_cheek=crop["left_cheek"],
            right_cheek=crop["right_cheek"], face_box=dummy, forehead_box=dummy,
            left_cheek_box=dummy, right_cheek_box=dummy,
            forehead_geometry=geom["forehead"], left_cheek_geometry=geom["left_cheek"],
            right_cheek_geometry=geom["right_cheek"])
        detector.calibrate(regions, float(cache["time"][i]))
        for name in ROI_NAMES:
            masks[name][i] = detector.create_mask(crop[name], geom[name], name) > 0
    return masks


CLASSIFIERS = {"S0": s0_all, "S1": s1_adaptive, "S2": s2_fixed_ycrcb, "S3": s3_cheek_chroma}


# ---------- filters: True where the pixel should be REMOVED ----------

def f1_glare(cache, feats) -> dict[str, np.ndarray]:
    """Bright and washed-out: the sheen on a forehead, not blood colour."""
    return {name: (feats[name]["hsv"][..., 1] < GLARE_SATURATION_MAX)
            & (feats[name]["hsv"][..., 2] > GLARE_VALUE_MIN) for name in ROI_NAMES}


def f2_hair_shadow(cache, feats) -> dict[str, np.ndarray]:
    """Dark pixels, and pixels sitting on strong edges (hair strands, brows)."""
    return {name: (feats[name]["hsv"][..., 2] < DARK_VALUE_MAX)
            | (feats[name]["edge"] > TEXTURE_LAPLACIAN_MIN) for name in ROI_NAMES}


def f4_edge_erode(cache, feats) -> dict[str, np.ndarray]:
    """Stand-in for the 'face turns away from the camera' cut: shrink the
    polygon so the outer ring (where the surface tilts away) is dropped.
    The real method uses landmark geometry; this is only a rough proxy."""
    size = 2 * EDGE_ERODE_PIXELS + 1
    kernel = np.ones((size, size), np.uint8)
    out = {}
    for name in ROI_NAMES:
        geom = (cache[f"{name}_geom"] > 0).astype(np.uint8)
        kept = np.stack([cv2.erode(g, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                         for g in geom]) > 0
        out[name] = ~kept
    return out


FILTERS = {"F1": f1_glare, "F2": f2_hair_shadow, "F4": f4_edge_erode}


def build_candidate(
    base: dict[str, np.ndarray], removal: list[dict[str, np.ndarray]]
) -> dict[str, np.ndarray]:
    out = {}
    for name in ROI_NAMES:
        mask = base[name].copy()
        for r in removal:
            mask &= ~r[name]
        out[name] = mask
    return out


def masked_rgb(cache: dict, masks: dict[str, np.ndarray], min_pixels: int = 20):
    """Mean RGB of the selected pixels over all three ROIs, plus pixel counts."""
    total = np.zeros((cache["time"].size, 3))
    count = np.zeros(cache["time"].size)
    for name in ROI_NAMES:
        crops = cache[f"{name}_crops"]
        mask = masks[name]
        total += (crops * mask[..., None]).sum(axis=(1, 2), dtype=np.float64)
        count += mask.sum(axis=(1, 2))
    rgb = np.full((count.size, 3), np.nan)
    ok = (count >= min_pixels) & cache["found"]
    rgb[ok] = (total[ok] / count[ok, None])[:, ::-1]  # BGR -> RGB
    return rgb, count
