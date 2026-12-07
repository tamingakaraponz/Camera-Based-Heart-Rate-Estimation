"""Golden skin-selection data for checking the browser's S3+F2 port (web/STEP3_PLAN.md).

    python ippg/web_tools/web_roi_golden.py --seconds 20   # once: makes clip.webm and roi.json
    python ippg/web_tools/web_skin_golden.py               # subject 5

Reads the same clip.webm the browser will play and writes, into
outputs/web_prep/golden/subject5/:

  skin_a.json  Layer A.  Exact inputs/outputs of the skin step for chosen frames:
               region crop (BGR), polygon geometry, work-size image, Cr/Cb, V, gray,
               Laplacian, skin mask, mean RGB, pixel count, per region; plus every
               calibration-phase input and the final Cr/Cb reference.
  skin_b.json  Layer B.  Per-frame status and combined RGB for the whole clip.

Arrays are base64 of raw bytes (uint8, or int16 little-endian for the Laplacian).
These files contain participants' faces: they stay in outputs/, never in web/.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
from web_reference import HELD_OUT, OUTPUT  # noqa: E402

REGIONS = ("forehead", "left_cheek", "right_cheek")
DETAIL_FRAMES_BEFORE_READY = 2   # warm-up branch of create_mask
DETAIL_FRAMES_AFTER_READY = 10


def b64(array: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def region_inputs(regions: core.FaceRegions) -> dict:
    out = {}
    for name in REGIONS:
        crop = getattr(regions, name)
        geometry = getattr(regions, f"{name}_geometry")
        out[name] = {"width": crop.shape[1], "height": crop.shape[0], "box": list(getattr(regions, f"{name}_box")),
                     "bgr": b64(crop, np.uint8), "geometry": b64(geometry, np.uint8)}
    return out


def region_details(regions: core.FaceRegions, detector: core.ChromaHairSkinDetector) -> dict:
    """Intermediate arrays exactly as ChromaHairSkinDetector.create_mask computes them."""

    out = {}
    for name in REGIONS:
        crop = getattr(regions, name)
        geometry = getattr(regions, f"{name}_geometry")
        small, small_geometry = detector._work(crop, geometry, name)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        mask = detector.create_mask(crop, geometry, name)
        row = {"small_bgr": b64(small, np.uint8), "small_geometry": b64(small_geometry, np.uint8),
               "ycrcb": b64(ycrcb, np.uint8), "hsv": b64(hsv, np.uint8), "gray": b64(gray, np.uint8),
               "laplacian": b64(laplacian, "<i2"), "mask": b64(mask, np.uint8),
               "small_size": [small.shape[1], small.shape[0]]}
        try:
            rgb, _, count = core.mean_skin_rgb(crop, geometry, name, detector, detector._config)
            row.update(rgb=[float(v) for v in rgb], count=count, valid=True)
        except ValueError:
            row.update(rgb=None, count=int((mask > 0).sum()), valid=False)
        out[name] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", type=int, default=5)
    args = parser.parse_args()
    if args.subject in HELD_OUT:
        raise SystemExit("Held-out subjects stay untouched.")
    folder = OUTPUT / "golden" / f"subject{args.subject}"
    clip = folder / "clip.webm"
    if not clip.exists():
        raise SystemExit(f"{clip} is missing; run ippg/web_tools/web_roi_golden.py --seconds 20 first.")

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None)
    tracker = core._create_region_tracker(config)
    detector = core.create_skin_detector(config)
    capture = cv2.VideoCapture(str(clip))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames_a, frames_b = [], []
    ready_at, last_ms, index = None, -1, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            now = index / fps
            stamp = max(last_ms + 1, int(round(now * 1000)))
            last_ms = stamp
            was_ready = detector.ready
            regions, rgb, status, _ = live.measure_frame(frame, now, stamp, tracker, detector, config)
            frames_b.append({"index": index, "time_s": now, "status": status,
                             "rgb": None if rgb is None else [float(v) for v in rgb]})
            if regions is None:
                continue
            if detector.ready and ready_at is None:
                ready_at = index
            entry = {"index": index, "time_s": now, "inputs": region_inputs(regions)}
            # Calibration frames are needed in full (inputs only); a few frames get all intermediates.
            few_before = (not detector.ready) and index <= DETAIL_FRAMES_BEFORE_READY
            few_after = ready_at is not None and index < ready_at + DETAIL_FRAMES_AFTER_READY and was_ready
            if few_before or few_after:
                entry["details"] = region_details(regions, detector)
                entry["detail_ready"] = bool(detector.ready)
            frames_a.append(entry)
    finally:
        capture.release()
        tracker.close()

    reference = None if detector._reference is None else [float(v) for v in detector._reference]
    settings = {"fps": fps, "calibration_s": config.chroma_calibration_seconds, "half_width": config.chroma_half_width,
                "dark_value_max": config.hair_dark_value_max, "edge_laplacian_min": config.hair_edge_laplacian_min,
                "skin_value_min": config.skin_value_min, "min_pixels": config.minimum_skin_pixels_per_region,
                "work_size": core.ChromaHairSkinDetector.WORK_SIZE}
    (folder / "skin_a.json").write_text(json.dumps({"settings": settings, "ready_at_index": ready_at,
                                                    "reference": reference, "frames": frames_a}), encoding="utf-8")
    (folder / "skin_b.json").write_text(json.dumps({"fps": fps, "reference": reference, "frames": frames_b}),
                                        encoding="utf-8")
    valid = sum(f["status"] == "valid" for f in frames_b)
    detailed = sum("details" in f for f in frames_a)
    print(f"{index} frames, ready at {ready_at}, reference {reference}, valid {valid}, detailed {detailed}")


if __name__ == "__main__":
    main()
