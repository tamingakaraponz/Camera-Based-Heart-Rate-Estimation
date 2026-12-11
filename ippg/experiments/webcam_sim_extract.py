"""Degrade each dev video like a webcam and extract per-ROI skin RGB (used by to-do items 3 and 4).

    py ippg/experiments/webcam_sim_extract.py [--subjects 5 8] [--conditions clean jpeg50] < /dev/null
Every condition gets its own MediaPipe tracker and skin detector (fresh, like a new camera session).
Per frame it stores forehead / left cheek / right cheek mean RGB and skin-pixel counts, plus the
combined RGB exactly as LiveEstimator gets it (NaN when any ROI fails, as in live_monitor.combined_rgb).
Output: outputs/webcam_sim_full/frames/s{n}_{condition}.npz (git-ignored; face data).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import web_reference as web  # noqa: E402
from h264_encode import H264_CONDITIONS, h264_copy  # noqa: E402

SUBJECTS = (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24)
FORBIDDEN = {3, 9, 10, 11, 4, 17, 20, 23, 25}
CONDITIONS = ("clean", "jpeg50", "jpeg20", "mp4v", "dark", "lowres", "shake", "combo")
OUT = web.OUTPUT.parent / "webcam_sim_full"
ROI_NAMES = ("forehead", "left_cheek", "right_cheek")


class Degrader:
    """Per-frame image degradation for one condition (stateful for shake)."""

    def __init__(self, condition: str, seed: int = 0):
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.offset = np.zeros(2)

    def jpeg(self, frame, quality):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def dark(self, frame):
        # Dim room: 40% light, then sensor noise from the higher gain, rounded to 8 bits.
        out = frame.astype(np.float32) * 0.4 + self.rng.normal(0, 2.0, frame.shape)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def shake(self, frame):
        # Smooth random head/camera drift: mean-reverting random walk, std about 3-4 px.
        self.offset = 0.98 * self.offset + self.rng.normal(0, 0.7, 2)
        m = np.float32([[1, 0, self.offset[0]], [0, 1, self.offset[1]]])
        return cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, frame):
        c = self.condition
        if c in ("clean", "mp4v") or c.startswith("h264_"):
            return frame
        if c.startswith("jpeg"):
            return self.jpeg(frame, int(c[4:]))
        if c == "dark":
            return self.dark(frame)
        if c == "lowres":
            return cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        if c == "shake":
            return self.shake(frame)
        if c == "combo":
            return self.jpeg(self.shake(self.dark(frame)), 50)
        raise ValueError(c)


def mp4v_copy(src: Path, dst: Path) -> Path:
    """Round-trip the clip through OpenCV's MPEG-4 (mp4v) encoder at its default quality."""

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    cap.release()
    writer.release()
    return dst


def extract(subject: int, condition: str, config: core.IPPGConfig) -> Path:
    out = OUT / "frames" / f"s{subject}_{condition}.npz"
    if out.exists():
        return out
    src = web.subject_folder(subject) / "vid.avi"
    tmp = None
    if condition == "mp4v":
        tmp = mp4v_copy(src, OUT / "tmp" / f"s{subject}.mp4")
        src = tmp
    elif condition in H264_CONDITIONS:
        tmp = h264_copy(src, OUT / "tmp" / f"s{subject}_{condition}.mp4", condition)
        src = tmp
    capture = cv2.VideoCapture(str(src))
    fps = float(cv2.VideoCapture(str(web.subject_folder(subject) / "vid.avi")).get(cv2.CAP_PROP_FPS))
    tracker = core._create_region_tracker(config)
    detector = core.create_skin_detector(config)
    degrade = Degrader(condition, seed=subject)
    times, statuses, combined, roi_rgb, roi_count = [], [], [], [], []
    last_ms, index = -1, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            now = index / fps
            stamp_ms = max(last_ms + 1, int(round(now * 1000)))
            last_ms = stamp_ms
            frame = degrade(frame)
            values = np.full((3, 3), np.nan)
            counts = np.zeros(3)
            status = "valid"
            regions = tracker.detect(frame, stamp_ms)
            if regions is None:
                status = "face_missing"
            else:
                detector.calibrate(regions, now)
                if not detector.ready:
                    status = "calibrating"
                else:
                    for k, (region, geometry, label) in enumerate((
                            (regions.forehead, regions.forehead_geometry, "forehead"),
                            (regions.left_cheek, regions.left_cheek_geometry, "left_cheek"),
                            (regions.right_cheek, regions.right_cheek_geometry, "right_cheek"))):
                        try:
                            value, _, count = core.mean_skin_rgb(region, geometry, label, detector, config)
                            values[k], counts[k] = value, count
                        except ValueError:
                            status = "invalid_skin"
            times.append(now)
            statuses.append(status)
            roi_rgb.append(values)
            roi_count.append(counts)
            combined.append(core._weighted_rgb([(values[k], counts[k]) for k in range(3)])
                            if status == "valid" else np.full(3, np.nan))
    finally:
        capture.release()
        tracker.close()
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, time_s=np.array(times), status=np.array(statuses), rgb=np.array(combined),
             roi_rgb=np.array(roi_rgb), roi_count=np.array(roi_count), video_fps=np.array(fps))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="*", default=list(SUBJECTS))
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    args = parser.parse_args()
    assert not FORBIDDEN & set(args.subjects), "held-out / excluded subject requested"
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None)
    for n in args.subjects:
        for c in args.conditions:
            begun = time.perf_counter()
            extract(n, c, config)
            print(f"s{n} {c}: {time.perf_counter() - begun:.0f} s", flush=True)


if __name__ == "__main__":
    main()
