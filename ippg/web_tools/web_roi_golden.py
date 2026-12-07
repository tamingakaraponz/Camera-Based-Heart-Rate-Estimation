"""Golden ROI polygons for checking the browser's face/ROI step against Python.

    python ippg/web_tools/web_roi_golden.py            # subject 5, first 10 s

Browsers cannot play the dataset's .avi, so the first seconds are re-encoded to
VP8 .webm.  Python then reads *that* .webm (so both sides see the same compressed
pixels) and records the forehead/cheek polygons per frame with the real
MediaPipeRegionTracker.  Files stay in outputs/ — dataset faces are never put in web/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
from web_reference import HELD_OUT, OUTPUT, subject_folder  # noqa: E402

ROI_INDICES = {"forehead": core.FOREHEAD_LANDMARKS, "left_cheek": core.LEFT_CHEEK_LANDMARKS,
               "right_cheek": core.RIGHT_CHEEK_LANDMARKS}


def write_clip(source: Path, target: Path, seconds: float) -> float:
    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 100)
    writer.set(cv2.VIDEOWRITER_PROP_KEY_INTERVAL, 1)  # every frame a keyframe: browsers can then seek to exact frames
    for _ in range(int(round(seconds * fps))):
        ok, frame = capture.read()
        if not ok:
            break
        writer.write(frame)
    capture.release()
    writer.release()
    return fps


def polygons_from_clip(clip: Path, fps: float) -> list:
    config = core.IPPGConfig(show_preview=False)
    tracker = core.MediaPipeRegionTracker(config)
    capture = cv2.VideoCapture(str(clip))
    frames, index = [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            regions = tracker.detect(frame, int(round(index / fps * 1000)))
            if regions is None:
                frames.append(None)
                continue
            points = np.rint(tracker._smoothed_points).astype(int)
            frames.append({name: points[indices].tolist() for name, indices in ROI_INDICES.items()}
                          | {"boxes": {"forehead": regions.forehead_box, "left_cheek": regions.left_cheek_box,
                                       "right_cheek": regions.right_cheek_box}})
    finally:
        capture.release()
        tracker.close()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.subject in HELD_OUT:
        raise SystemExit("Held-out subjects stay untouched.")
    folder = OUTPUT / "golden" / f"subject{args.subject}"
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / "clip.webm"
    fps = write_clip(subject_folder(args.subject) / "vid.avi", clip, args.seconds)
    frames = polygons_from_clip(clip, fps)
    (folder / "roi.json").write_text(json.dumps({"fps": fps, "frames": frames}), encoding="utf-8")
    found = sum(frame is not None for frame in frames)
    print(f"{clip}  {len(frames)} frames, face in {found}")


if __name__ == "__main__":
    main()
