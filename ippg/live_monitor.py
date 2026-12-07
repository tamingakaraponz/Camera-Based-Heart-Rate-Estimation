"""Live heart-rate monitor in an OpenCV window (webcam, or a video file to test).

    python ippg/live_monitor.py                 # webcam 0
    python ippg/live_monitor.py --camera 1      # another webcam
    python ippg/live_monitor.py --video vid.avi # a recorded clip, played in real time

Keys in the window: q = quit, r = restart (clear history and recalibrate).

Same steps as the offline pipeline: MediaPipe face -> forehead and cheeks ->
skin pixels (config.skin_method) -> mean RGB -> POS -> DWT -> band-pass -> FFT.
Every second the last ``--window`` seconds are analysed again.  No contact PPG
is used, so the quality light comes from the video spectrum alone.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
from peak_tracker import PeakTracker  # noqa: E402
from replay_realtime import Observation, TimeBuffer, evaluate  # noqa: E402

WINDOW_SECONDS = 10.0
UPDATE_SECONDS = 1.0
MAX_GAP_SECONDS = 0.5  # webcams drop frames more often than files
PEAK_HALF_WIDTH_HZ = 0.1
# Traffic-light cut-offs for the video's own SNR.  From the six development
# clips (outputs/live_monitor_check): at <= -2 dB only 78% of readings were
# within 5 BPM of the PPG; above that 98-100%.  Re-check with a real webcam.
GOOD_SNR_DB = 0.0
FAIR_SNR_DB = -2.0
QUALITY_COLOURS = {  # BGR
    "good": (80, 180, 60),
    "fair": (0, 190, 240),
    "poor": (60, 60, 220),
    "unknown": (150, 150, 150),
}


def self_snr_db(frequencies: np.ndarray, power: np.ndarray, low_hz: float, high_hz: float,
                half_width_hz: float = PEAK_HALF_WIDTH_HZ,
                peak_hz: float | None = None) -> tuple[float, float]:
    """(SNR in dB, peak in Hz) from the video spectrum alone, no reference.

    Signal = power within +-half_width of the strongest in-band peak (or ``peak_hz``
    when given) and of its second harmonic; noise = every other in-band bin.
    """

    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(band) or power[band].sum() <= 0:
        return float("nan"), float("nan")
    peak = float(frequencies[band][np.argmax(power[band])]) if peak_hz is None else float(peak_hz)
    signal = band & ((np.abs(frequencies - peak) <= half_width_hz)
                     | (np.abs(frequencies - 2 * peak) <= half_width_hz))
    noise = band & ~signal
    if power[noise].sum() <= 0:
        return float("inf"), peak
    return float(10 * np.log10(power[signal].sum() / power[noise].sum())), peak


def quality_level(snr_db: float) -> str:
    """Traffic light for the on-screen reading: "good", "fair", "poor" or "unknown"."""
    if snr_db is None or np.isnan(snr_db):
        return "unknown"
    if snr_db >= GOOD_SNR_DB:
        return "good"
    if snr_db >= FAIR_SNR_DB:
        return "fair"
    return "poor"


def measure_fps(times: np.ndarray, fallback: float = 30.0) -> float:
    """Frame rate from timestamps (webcams rarely deliver exactly what they promise)."""

    if times.size < 3:
        return fallback
    step = float(np.median(np.diff(times)))
    if not np.isfinite(step) or step <= 0:
        return fallback
    return float(np.clip(1.0 / step, 5.0, 60.0))


def combined_rgb(regions: core.FaceRegions, detector, config: core.IPPGConfig) -> np.ndarray:
    """Pixel-count weighted mean RGB of forehead and both cheeks (raises ValueError)."""

    values = []
    for region, geometry, label in (
        (regions.forehead, regions.forehead_geometry, "forehead"),
        (regions.left_cheek, regions.left_cheek_geometry, "left_cheek"),
        (regions.right_cheek, regions.right_cheek_geometry, "right_cheek"),
    ):
        value, _, count = core.mean_skin_rgb(region, geometry, label, detector, config)
        values.append((value, count))
    return core._weighted_rgb(values)


def measure_frame(frame: np.ndarray, now: float, stamp_ms: int, tracker, detector, config: core.IPPGConfig):
    """One video frame -> (regions, mean skin RGB or None, status, message for the screen)."""

    regions = tracker.detect(frame, stamp_ms)
    if regions is None:
        return None, None, "face_missing", "No face: look at the camera"
    detector.calibrate(regions, now)
    if not detector.ready:
        return regions, None, "calibrating", "Calibrating skin colour, keep still"
    try:
        return regions, combined_rgb(regions, detector, config), "valid", "Measuring, keep still"
    except ValueError as error:
        return regions, None, "invalid_skin", str(error)


@dataclass
class Reading:
    time_s: float
    status: str  # "estimated", "collecting", "unavailable"
    reason: str
    bpm: float | None
    snr_db: float | None
    quality: str
    fps: float
    pulse: np.ndarray | None


class LiveEstimator:
    """Collect per-frame RGB and re-analyse the recent window once per second."""

    def __init__(self, config: core.IPPGConfig, window_s: float = WINDOW_SECONDS,
                 update_s: float = UPDATE_SECONDS, max_gap_s: float = MAX_GAP_SECONDS,
                 fixed_fps: float | None = None, tracking: bool = False,
                 tracker_settings: dict | None = None):
        """``fixed_fps`` resamples every window to that rate instead of the measured one
        (the web version uses 30 so its filter coefficients never change)."""

        self.config, self.window_s, self.update_s, self.max_gap_s = config, window_s, update_s, max_gap_s
        self.fixed_fps = fixed_fps
        self.tracking = tracking
        self.tracker = PeakTracker(**(tracker_settings or {})) if tracking else None
        self.last_stages: dict = {}
        self.last_tracking: dict = {}
        self.reset()

    def reset(self) -> None:
        self.buffer = TimeBuffer(self.window_s)
        self.next_update: float | None = None
        self.latest: Reading | None = None
        if self.tracker is not None:
            self.tracker.reset()
        self.last_tracking = {}

    def push(self, time_s: float, rgb: np.ndarray | None, status: str = "valid") -> Reading | None:
        """Add one frame; return a new Reading when an update is due, else None."""

        self.buffer.append(Observation(time_s, rgb, status))
        if self.next_update is None:
            self.next_update = time_s + self.update_s
        if time_s + 1e-9 < self.next_update:
            return None
        self.next_update = time_s + self.update_s
        valid = np.array([o.time_s for o in self.buffer.items if o.rgb is not None])
        fps = self.fixed_fps or measure_fps(valid)
        row, stages = evaluate(self.buffer, time_s, self.window_s, fps, self.config,
                               reference=None, max_gap=self.max_gap_s)
        self.last_stages = stages
        snr = None
        quality = "unknown"
        pulse = None
        bpm = row["ippg_bpm"]
        if row["status"] == "estimated":
            if self.tracker is not None:
                bpm, peak_hz, info = self.tracker.update(
                    stages["frequencies_hz"],
                    stages["power"],
                    self.config.forehead_low_hz,
                    self.config.forehead_high_hz,
                )
                if info["raw_bpm"] != row["ippg_bpm"]:
                    raise AssertionError(f"raw_bpm {info['raw_bpm']} != ippg_bpm {row['ippg_bpm']}")
                self.last_tracking = info
                snr, _ = self_snr_db(stages["frequencies_hz"], stages["power"],
                                     self.config.forehead_low_hz, self.config.forehead_high_hz,
                                     peak_hz=peak_hz)
            else:
                snr, _ = self_snr_db(stages["frequencies_hz"], stages["power"],
                                     self.config.forehead_low_hz, self.config.forehead_high_hz)
            quality = quality_level(snr)
            pulse = stages["filtered"]
        else:
            if self.tracker is not None:
                self.tracker.reset()
            self.last_tracking = {}
        self.latest = Reading(time_s, row["status"], row["reason"], bpm, snr,
                              quality, fps, pulse)
        return self.latest


def draw_overlay(frame: np.ndarray, reading: Reading | None, message: str) -> np.ndarray:
    """Return the camera frame with a side panel: BPM, quality light and pulse trace."""

    height = frame.shape[0]
    panel = np.full((height, 300, 3), 30, np.uint8)
    put = lambda text, y, scale=0.6, colour=(230, 230, 230), thick=1, x=16: cv2.putText(  # noqa: E731
        panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    put("Heart rate", 36)
    if reading is not None and reading.status == "estimated" and reading.bpm is not None:
        colour = QUALITY_COLOURS.get(reading.quality, QUALITY_COLOURS["unknown"])
        put(f"{reading.bpm:5.1f}", 110, 2.0, colour, 3)
        put("BPM", 140)
        cv2.circle(panel, (30, 180), 12, colour, -1)
        put(f"{reading.quality}  SNR {reading.snr_db:+.1f} dB", 186, 0.55, x=52)
        if reading.pulse is not None and reading.pulse.size > 2:
            trace = reading.pulse[-int(min(reading.pulse.size, 5 * reading.fps)):]
            trace = (trace - trace.min()) / max(np.ptp(trace), 1e-9)
            xs = np.linspace(16, 284, trace.size)
            ys = 300 - trace * 80
            cv2.polylines(panel, [np.stack([xs, ys], 1).astype(np.int32)], False, colour, 2, cv2.LINE_AA)
            put("pulse, last 5 s", 320, 0.45, (170, 170, 170))
    else:
        put("--", 110, 2.0, (150, 150, 150), 3)
        if reading is not None and reading.reason:
            put(reading.reason[:34], 186, 0.45, (170, 170, 170))
    put(message[:34], height - 50, 0.5, (200, 200, 200))
    if reading is not None:
        put(f"{reading.fps:4.1f} fps   q quit   r restart", height - 20, 0.45, (150, 150, 150))
    return np.hstack([frame, panel])


def open_source(args) -> tuple[cv2.VideoCapture, bool]:
    if args.video is not None:
        capture = cv2.VideoCapture(str(args.video))
        return capture, True
    capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    capture.set(cv2.CAP_PROP_FPS, 30)
    return capture, False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, default=None, help="Play a file instead of the webcam")
    parser.add_argument("--window", type=float, default=WINDOW_SECONDS, help="Seconds analysed per reading")
    parser.add_argument("--seconds", type=float, default=None, help="Stop after this many seconds")
    parser.add_argument("--no-window", action="store_true", help="No display (for tests); prints readings")
    parser.add_argument("--log", type=Path, default=None, help="Write one CSV row per reading")
    parser.add_argument("--skin-method", choices=("adaptive", "chroma_hair"), default="chroma_hair")
    args = parser.parse_args()

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, skin_method=args.skin_method)
    capture, from_file = open_source(args)
    if not capture.isOpened():
        raise SystemExit("Could not open the camera or video.")
    file_fps = float(capture.get(cv2.CAP_PROP_FPS)) if from_file else 0.0
    tracker = core._create_region_tracker(config)
    detector = core.create_skin_detector(config)
    estimator = LiveEstimator(config, window_s=args.window)
    log_rows = []
    start = time.perf_counter()
    last_ms = -1
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            now = frame_index / file_fps if from_file else time.perf_counter() - start
            if args.seconds is not None and now > args.seconds:
                break
            stamp_ms = max(last_ms + 1, int(round(now * 1000)))
            last_ms = stamp_ms
            regions, rgb, status, message = measure_frame(frame, now, stamp_ms, tracker, detector, config)
            reading = estimator.push(now, rgb, status)
            if reading is not None:
                log_rows.append({"time_s": round(now, 2), "status": reading.status, "reason": reading.reason,
                                 "bpm": reading.bpm, "snr_db": reading.snr_db, "quality": reading.quality,
                                 "fps": round(reading.fps, 2)})
                if args.no_window:
                    bpm = "--" if reading.bpm is None else f"{reading.bpm:.1f}"
                    snr = "--" if reading.snr_db is None else f"{reading.snr_db:+.1f}"
                    print(f"{now:6.1f}s  {reading.status:11s} bpm {bpm:>6}  snr {snr:>6} dB  {reading.quality}",
                          flush=True)
            if args.no_window:
                continue
            if regions is not None:
                for name, box, region, geometry in (
                    ("forehead", regions.forehead_box, regions.forehead, regions.forehead_geometry),
                    ("left_cheek", regions.left_cheek_box, regions.left_cheek, regions.left_cheek_geometry),
                    ("right_cheek", regions.right_cheek_box, regions.right_cheek, regions.right_cheek_geometry),
                ):
                    try:
                        mask = detector.create_mask(region, geometry, name)
                        core._overlay_skin_pixels(frame, box, mask, geometry, (0, 200, 255))
                    except ValueError:
                        pass
            cv2.imshow("iPPG live monitor", draw_overlay(frame, estimator.latest, message))
            delay = max(1, int(1000 / file_fps)) if from_file else 1
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                estimator.reset()
                detector = core.create_skin_detector(config)
    finally:
        capture.release()
        tracker.close()
        cv2.destroyAllWindows()
    if args.log is not None and log_rows:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with open(args.log, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(log_rows[0]))
            writer.writeheader()
            writer.writerows(log_rows)
        print(f"Log: {args.log}")


if __name__ == "__main__":
    main()
