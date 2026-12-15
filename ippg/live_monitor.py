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

WINDOW_SECONDS = 8.0
UPDATE_SECONDS = 1.0
MAX_GAP_SECONDS = 0.5  # webcams drop frames more often than files
PEAK_HALF_WIDTH_HZ = 0.1
# B1: read the peak on an 8x zero-padded FFT, searching only +-1 coarse bin around the
# coarse peak (refines WHERE the peak is, never picks another one).  1 = old behaviour.
# Dev subjects 5 8 12 13 14 15, 8 s window: 93.7% -> 96.5% within 5 BPM (outputs/b1).
PAD_FACTOR = 8
# Display only: exponential smoothing of the shown BPM, shown = a*new + (1-a)*previous
# (same convention as landmark_ema_alpha).  Scoring always uses the unsmoothed bpm.
# 0.8 chosen 2026-12-11 (docs/reports/ema_alpha_report.md): dev 11 displayed within 5 BPM
# 95.7% -> 97.6% (all windows), S14 91.1 -> 92.9; 0.6 lagged behind fast HR changes.
DISPLAY_EMA_ALPHA = 0.8
# Hide the number while the quality light is "poor" (screen shows "--" and "measuring").
# Dev 11, cached RGB: shown readings 100% within 5 BPM while 82% of readings stay shown; on degraded
# copies of the videos (noise, JPEG, dark, ...) poor readings were only ~50% within 5 BPM.
# docs/reports/webcam_sim_cheap_report.md, webcam_sim_full_report.md.  Scoring still uses every bpm.
HIDE_POOR = True
# Traffic-light cut-offs for the video's own SNR.  From the six development
# clips (outputs/live_monitor_check): at <= -2 dB only 78% of readings were
# within 5 BPM of the PPG; above that 98-100%.  Re-check with a real webcam.
# Movement (same rule as web/js/estimator.js): a frame is "moving" when any colour channel changes by more
# than MOTION_RGB_STEP of its value, or the skin-pixel count by more than MOTION_COUNT_STEP, from the
# previous usable frame.  A window with movement is analysed only on the frames after the last moving
# frame + MOTION_MARGIN_SECONDS, once MOTION_MIN_STILL_SECONDS of them exist (else reason "motion"), and the
# number stays hidden for MOTION_HOLD_SECONDS after a moving frame.  motion_report.md (2026-12-11): dev 11
# clean 97.4 -> 97.4 %, synthetic movements: number back after 5.1 s instead of 8.1 s.
MOTION = True
MOTION_RGB_STEP = 0.015
MOTION_COUNT_STEP = 0.08
MOTION_MARGIN_SECONDS = 0.5
MOTION_MIN_STILL_SECONDS = 4.0
MOTION_HOLD_SECONDS = 1.0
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


def refine_peak_zeropad(time_seconds: np.ndarray, signal: np.ndarray, fps: float,
                        coarse_frequencies: np.ndarray, peak_hz: float,
                        low_hz: float, high_hz: float, pad_factor: int = PAD_FACTOR) -> float:
    """Peak in Hz read on a ``pad_factor``-times zero-padded FFT, within +-1 coarse bin of ``peak_hz``.

    Uses exactly the resampling and mean-centring of ``core.calculate_spectrum``; with
    ``pad_factor`` <= 1 the coarse peak is returned unchanged.
    """

    if pad_factor <= 1:
        return float(peak_hz)
    uniform_time = np.arange(time_seconds[0], time_seconds[-1], 1.0 / fps)
    centred = np.interp(uniform_time, time_seconds, signal)
    centred = centred - centred.mean()
    size = centred.size * int(pad_factor)
    fine_power = np.abs(np.fft.rfft(centred, n=size)) ** 2
    fine_f = np.fft.rfftfreq(size, d=1.0 / fps)
    spacing = coarse_frequencies[1] - coarse_frequencies[0]
    near = (np.abs(fine_f - peak_hz) <= spacing + 1e-12) & (fine_f >= low_hz) & (fine_f <= high_hz)
    if not np.any(near):
        return float(peak_hz)
    return float(fine_f[near][np.argmax(fine_power[near])])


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


def combined_rgb(regions: core.FaceRegions, detector, config: core.IPPGConfig,
                 with_count: bool = False):
    """Pixel-count weighted mean RGB of forehead and both cheeks (raises ValueError).

    ``with_count`` also returns the total skin-pixel count (used to notice movement)."""

    values = []
    for region, geometry, label in (
        (regions.forehead, regions.forehead_geometry, "forehead"),
        (regions.left_cheek, regions.left_cheek_geometry, "left_cheek"),
        (regions.right_cheek, regions.right_cheek_geometry, "right_cheek"),
    ):
        value, _, count = core.mean_skin_rgb(region, geometry, label, detector, config)
        values.append((value, count))
    rgb = core._weighted_rgb(values)
    return (rgb, int(sum(c for _, c in values))) if with_count else rgb


def measure_frame(frame: np.ndarray, now: float, stamp_ms: int, tracker, detector, config: core.IPPGConfig):
    """One video frame -> (regions, mean skin RGB or None, status, message, skin-pixel count or None)."""

    regions = tracker.detect(frame, stamp_ms)
    if regions is None:
        return None, None, "face_missing", "No face: look at the camera", None
    detector.calibrate(regions, now)
    if not detector.ready:
        return regions, None, "calibrating", "Calibrating skin colour, keep still", None
    try:
        rgb, count = combined_rgb(regions, detector, config, with_count=True)
        return regions, rgb, "valid", "Measuring, keep still", count
    except ValueError as error:
        return regions, None, "invalid_skin", str(error), None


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
    display_bpm: float | None = None  # smoothed for the screen; None when not estimated or hidden
    hidden: bool = False  # estimated but not shown (quality "poor" with hide_poor on, or moving)
    moving: bool = False  # a moving frame within the last MOTION_HOLD_SECONDS
    motion_cut: bool = False  # window shortened to the still frames after a movement


class LiveEstimator:
    """Collect per-frame RGB and re-analyse the recent window once per second."""

    def __init__(self, config: core.IPPGConfig, window_s: float = WINDOW_SECONDS,
                 update_s: float = UPDATE_SECONDS, max_gap_s: float = MAX_GAP_SECONDS,
                 fixed_fps: float | None = None, tracking: bool = False,
                 tracker_settings: dict | None = None, pad_factor: int = PAD_FACTOR,
                 display_alpha: float = DISPLAY_EMA_ALPHA, hide_poor: bool = HIDE_POOR,
                 motion: bool = MOTION):
        """``fixed_fps`` resamples every window to that rate instead of the measured one
        (the web version uses 30 so its filter coefficients never change).
        ``pad_factor`` 1 turns B1 off; ``display_alpha`` 1 turns display smoothing off.
        ``hide_poor`` keeps "poor" readings off the screen: they do not feed the display EMA, and
        when nothing has been shown for a whole window the EMA restarts from the next shown value."""

        self.config, self.window_s, self.update_s, self.max_gap_s = config, window_s, update_s, max_gap_s
        self.fixed_fps = fixed_fps
        self.pad_factor = int(pad_factor)
        self.display_alpha = float(display_alpha)
        self.hide_poor = bool(hide_poor)
        self.motion = bool(motion)
        self.tracking = tracking
        self.tracker = PeakTracker(**(tracker_settings or {})) if tracking else None
        self.last_stages: dict = {}
        self.last_tracking: dict = {}
        self.reset()

    def reset(self) -> None:
        self.buffer = TimeBuffer(self.window_s)
        self.next_update: float | None = None
        self.latest: Reading | None = None
        self.display_bpm: float | None = None
        self.last_shown_s: float | None = None
        self.previous_valid: tuple[np.ndarray, int | None] | None = None
        self.last_motion_s = -np.inf
        self.motion_times: list[float] = []
        if self.tracker is not None:
            self.tracker.reset()
        self.last_tracking = {}

    def is_moving(self, rgb: np.ndarray | None, count: int | None) -> bool:
        """True when this frame changed too much from the previous usable one (movement)."""
        if rgb is None or self.previous_valid is None:
            return False
        prev_rgb, prev_count = self.previous_valid
        if np.any(np.abs(np.asarray(rgb, float) - prev_rgb) > MOTION_RGB_STEP * prev_rgb):
            return True
        return bool(count and prev_count and abs(count - prev_count) > MOTION_COUNT_STEP * prev_count)

    def _evaluate_after_motion(self, time_s: float, fps: float):
        """evaluate() on the still frames after the last movement in the window, or a "motion" row."""
        last = max(m for m in self.motion_times if time_s - self.window_s < m <= time_s + 1e-9)
        cut = last + MOTION_MARGIN_SECONDS
        kept = [o for o in self.buffer.items if o.rgb is not None and cut < o.time_s <= time_s + 1e-9]
        if not kept or kept[-1].time_s - kept[0].time_s < MOTION_MIN_STILL_SECONDS - 1e-9:
            return dict(status="unavailable", reason="motion", ippg_bpm=None), {}
        seconds = time_s - kept[0].time_s + 1e-6
        short = TimeBuffer(self.window_s)
        for o in kept:
            short.append(o)
        return evaluate(short, time_s, seconds, fps, self.config, reference=None, max_gap=self.max_gap_s)

    def push(self, time_s: float, rgb: np.ndarray | None, status: str = "valid",
             count: int | None = None) -> Reading | None:
        """Add one frame (``count`` = skin pixels, optional, helps to see movement);
        return a new Reading when an update is due, else None."""

        moving = self.motion and self.is_moving(rgb, count)
        if rgb is not None:
            self.previous_valid = (np.asarray(rgb, float), count)
        if moving:
            self.last_motion_s = time_s
            self.motion_times.append(time_s)
        self.motion_times = [m for m in self.motion_times if m > time_s - self.window_s - 2]
        self.buffer.append(Observation(time_s, rgb, status))
        if self.next_update is None:
            self.next_update = time_s + self.update_s
        if time_s + 1e-9 < self.next_update:
            return None
        self.next_update = time_s + self.update_s
        valid = np.array([o.time_s for o in self.buffer.items if o.rgb is not None])
        fps = self.fixed_fps or measure_fps(valid)
        motion_cut = any(time_s - self.window_s < m <= time_s + 1e-9 for m in self.motion_times)
        if motion_cut:
            row, stages = self._evaluate_after_motion(time_s, fps)
        else:
            row, stages = evaluate(self.buffer, time_s, self.window_s, fps, self.config,
                                   reference=None, max_gap=self.max_gap_s)
        moving_now = self.motion and time_s - self.last_motion_s <= MOTION_HOLD_SECONDS + 1e-9
        self.last_stages = stages
        snr = None
        quality = "unknown"
        pulse = None
        hidden = False
        bpm = row["ippg_bpm"]
        if row["status"] == "estimated":
            low, high = self.config.forehead_low_hz, self.config.forehead_high_hz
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
                snr, _ = self_snr_db(stages["frequencies_hz"], stages["power"], low, high, peak_hz=peak_hz)
            else:
                snr, peak_hz = self_snr_db(stages["frequencies_hz"], stages["power"], low, high)
            if self.pad_factor > 1:
                bpm = 60.0 * refine_peak_zeropad(stages["time_seconds"], stages["filtered"], fps,
                                                 stages["frequencies_hz"], peak_hz, low, high, self.pad_factor)
            quality = quality_level(snr)
            pulse = stages["filtered"]
            hidden = (self.hide_poor and quality == "poor") or moving_now
            if not hidden:
                stale = self.last_shown_s is None or time_s - self.last_shown_s > self.window_s + 1e-9
                self.display_bpm = bpm if (self.display_bpm is None or stale) else (
                    self.display_alpha * bpm + (1 - self.display_alpha) * self.display_bpm)
                self.last_shown_s = time_s
        else:
            if self.tracker is not None:
                self.tracker.reset()
            self.last_tracking = {}
            self.display_bpm = None
            self.last_shown_s = None
        self.latest = Reading(time_s, row["status"], row["reason"], bpm, snr,
                              quality, fps, pulse,
                              self.display_bpm if row["status"] == "estimated" and not hidden else None,
                              hidden, moving_now, motion_cut)
        return self.latest


def draw_overlay(frame: np.ndarray, reading: Reading | None, message: str) -> np.ndarray:
    """Return the camera frame with a side panel: BPM, quality light and pulse trace."""

    height = frame.shape[0]
    panel = np.full((height, 300, 3), 30, np.uint8)
    put = lambda text, y, scale=0.6, colour=(230, 230, 230), thick=1, x=16: cv2.putText(  # noqa: E731
        panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    put("Heart rate", 36)
    if reading is not None and reading.hidden:
        colour = QUALITY_COLOURS["poor"]
        put("--", 110, 2.0, colour, 3)
        cv2.circle(panel, (30, 180), 12, colour, -1)
        put(f"weak signal, measuring  SNR {reading.snr_db:+.1f} dB", 186, 0.45, x=52)
    elif reading is not None and reading.status == "estimated" and reading.bpm is not None:
        colour = QUALITY_COLOURS.get(reading.quality, QUALITY_COLOURS["unknown"])
        shown = reading.bpm if reading.display_bpm is None else reading.display_bpm
        put(f"{shown:5.1f}", 110, 2.0, colour, 3)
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
    parser.add_argument("--pad-factor", type=int, default=PAD_FACTOR, help="Zero-padding for the peak (1 = off)")
    parser.add_argument("--seconds", type=float, default=None, help="Stop after this many seconds")
    parser.add_argument("--show-poor", action="store_true", help="Show the number even when quality is poor")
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
    estimator = LiveEstimator(config, window_s=args.window, pad_factor=args.pad_factor)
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
            regions, rgb, status, message, count = measure_frame(frame, now, stamp_ms, tracker, detector, config)
            reading = estimator.push(now, rgb, status, count)
            if reading is not None and reading.moving:
                message = "Moving: keep still for a moment"
            if reading is not None:
                log_rows.append({"time_s": round(now, 2), "status": reading.status, "reason": reading.reason,
                                 "bpm": reading.bpm, "snr_db": reading.snr_db, "quality": reading.quality,
                                 "fps": round(reading.fps, 2), "hidden": reading.hidden})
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
