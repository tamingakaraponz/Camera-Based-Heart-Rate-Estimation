"""Step 1: decode a video once and cache fixed-size ROI crops.

Every skin-selection method then reads the same frames, so differences in the
results come from the method and not from decoding or face tracking.

Each ROI polygon is cropped to its bounding rectangle and resized to a fixed
size.  The same grid cell therefore covers roughly the same part of the face
from frame to frame.  The correspondence is approximate: it follows the
bounding rectangle of the smoothed landmarks and does not warp the polygon.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time as wall_clock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ippg_v2_refactored as core  # noqa: E402

ROI_NAMES = ("forehead", "left_cheek", "right_cheek")
# (width, height); multiples of the 8-pixel patch used by oracle.py.
ROI_SIZE = {
    "forehead": (96, 48),
    "left_cheek": (64, 64),
    "right_cheek": (64, 64),
}
CACHE_VERSION = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize_roi(
    crop: np.ndarray, geometry: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Resize a BGR crop and its polygon mask to ``size`` = (width, height)."""

    resized_crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    resized_geometry = cv2.resize(geometry, size, interpolation=cv2.INTER_AREA)
    return resized_crop, np.where(resized_geometry >= 128, 255, 0).astype(np.uint8)


def native_mean_rgb(crop: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    """Mean [R, G, B] over the polygon at the original resolution."""

    inside = geometry > 0
    if not np.any(inside):
        return np.zeros(3, dtype=np.float32)
    return crop[inside].mean(axis=0)[::-1].astype(np.float32)


def build_cache(
    video_path: Path,
    out_path: Path,
    max_seconds: float | None = None,
    progress_every: int = 300,
) -> Path:
    """Track the face in every frame and save crops, masks and timestamps."""

    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = core.IPPGConfig(show_preview=False)
    tracker = core.MediaPipeRegionTracker(config)  # no silent Haar fallback
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("The video reports an invalid FPS.")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    crops: dict[str, list] = {name: [] for name in ROI_NAMES}
    geoms: dict[str, list] = {name: [] for name in ROI_NAMES}
    found: list[bool] = []
    native: list[np.ndarray] = []
    started = wall_clock.time()

    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if max_seconds is not None and index / fps > max_seconds:
                break
            try:
                regions = tracker.detect(frame, int(round(index * 1000.0 / fps)))
            except ValueError:  # empty landmark polygon
                regions = None

            if regions is None:
                found.append(False)
                native.append(np.zeros((3, 3), dtype=np.float32))
                for name in ROI_NAMES:
                    width, height = ROI_SIZE[name]
                    crops[name].append(np.zeros((height, width, 3), np.uint8))
                    geoms[name].append(np.zeros((height, width), np.uint8))
            else:
                found.append(True)
                pairs = {
                    "forehead": (regions.forehead, regions.forehead_geometry),
                    "left_cheek": (regions.left_cheek, regions.left_cheek_geometry),
                    "right_cheek": (regions.right_cheek, regions.right_cheek_geometry),
                }
                native.append(
                    np.stack([native_mean_rgb(*pairs[name]) for name in ROI_NAMES])
                )
                for name in ROI_NAMES:
                    small_crop, small_geometry = resize_roi(*pairs[name], ROI_SIZE[name])
                    crops[name].append(small_crop)
                    geoms[name].append(small_geometry)

            index += 1
            if progress_every and index % progress_every == 0:
                print(f"  cached {index}/{total_frames} frames", flush=True)
    finally:
        capture.release()
        tracker.close()

    if index == 0:
        raise RuntimeError("No frames were read from the video.")

    arrays = {
        "time": (np.arange(index) / fps).astype(np.float64),
        "found": np.array(found, dtype=bool),
        "native_mean_rgb": np.stack(native).astype(np.float32),
    }
    for name in ROI_NAMES:
        arrays[f"{name}_crops"] = np.stack(crops[name])
        arrays[f"{name}_geom"] = np.stack(geoms[name])
    np.savez_compressed(out_path, **arrays)

    meta = {
        "cache_version": CACHE_VERSION,
        "video": str(video_path),
        "video_sha256": file_sha256(video_path),
        "fps": fps,
        "frames": index,
        "frames_with_face": int(np.sum(found)),
        "roi_size_wh": ROI_SIZE,
        "tracker": tracker.name,
        "seconds_to_build": round(wall_clock.time() - started, 1),
    }
    out_path.with_suffix(".json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Cache saved: {out_path} ({index} frames, {int(np.sum(found))} with face)")
    return out_path


def load_cache(path: Path) -> dict:
    """Load a cache into plain arrays plus ``fps`` and ``meta``."""

    path = Path(path)
    with np.load(path) as stored:
        data = {key: stored[key] for key in stored.files}
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    data["meta"] = meta
    data["fps"] = float(meta.get("fps", 1.0 / np.median(np.diff(data["time"]))))
    return data
