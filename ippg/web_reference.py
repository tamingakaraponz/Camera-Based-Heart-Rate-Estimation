"""Groundwork for the in-browser version: is DWT needed, and golden files for the JS port.

    python ippg/web_reference.py                    # development subjects 5 8 12 13 14 15
    python ippg/web_reference.py --subjects 5 8     # fewer subjects

1. Each video is played once through the live monitor's per-frame step (MediaPipe
   face -> ROIs -> skin mask -> mean RGB) and the per-frame RGB is cached.
2. The same RGB stream is replayed through LiveEstimator twice:
      dwt      : the current live monitor (measured FPS, POS -> DWT -> band-pass)
      web      : the planned browser version (always 30 FPS, no DWT)
   Every reading is scored against the contact PPG of the same 10 s (PPG only;
   the device BPM row is never used).
3. Golden files for one subject are written from the "web" arm so the JavaScript
   port can be checked stage by stage against Python.

Outputs go to outputs/web_prep/.  Held-out subjects 9, 10, 11 are refused.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.signal import butter, lfilter_zi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
DATASET = PROJECT.parent / "dataset for ipph"
OUTPUT = PROJECT / "outputs" / "web_prep"
DEVELOPMENT = (5, 8, 12, 13, 14, 15)
HELD_OUT = {9, 10, 11}
WEB_FPS = 30.0
GOLDEN_SUBJECT = 5
GOLDEN_TIMES_S = (15.0, 30.0, 45.0)
ARMS = {"dwt": dict(denoise="dwt", fixed_fps=None), "web": dict(denoise="none", fixed_fps=WEB_FPS)}


def subject_folder(subject: int) -> Path:
    matches = sorted(DATASET.glob(f"subject{subject}-*/subject{subject}"))
    batch2 = DATASET / "ubfc2_batch2" / f"subject{subject}"
    if not matches and (batch2 / "vid.avi").exists():
        matches = [batch2]
    if not matches:
        raise FileNotFoundError(f"No folder for subject {subject} under {DATASET}")
    return matches[0]


def extract_frames(subject: int, config: core.IPPGConfig) -> dict:
    """Per-frame time, status and mean skin RGB (NaN when no RGB), cached as .npz."""

    cache = OUTPUT / "frames" / f"subject{subject}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return {key: data[key] for key in data.files}
    capture = cv2.VideoCapture(str(subject_folder(subject) / "vid.avi"))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    tracker = core._create_region_tracker(config)
    detector = core.create_skin_detector(config)
    times, statuses, rgbs = [], [], []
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
            _, rgb, status, _, _ = live.measure_frame(frame, now, stamp_ms, tracker, detector, config)
            times.append(now)
            statuses.append(status)
            rgbs.append(np.full(3, np.nan) if rgb is None else np.asarray(rgb, dtype=float))
    finally:
        capture.release()
        tracker.close()
    data = {"time_s": np.array(times), "status": np.array(statuses), "rgb": np.array(rgbs),
            "video_fps": np.array(fps)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    return data


def replay(frames: dict, denoise: str, fixed_fps: float | None, keep_stages_at=()) -> tuple[list, dict]:
    """Feed cached frames to LiveEstimator; return readings and stages at chosen times."""

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise=denoise)
    estimator = live.LiveEstimator(config, window_s=10.0, fixed_fps=fixed_fps)  # golden files were made at 10 s
    readings, stages, wanted = [], {}, list(keep_stages_at)
    for time_s, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        value = None if np.any(np.isnan(rgb)) else rgb
        reading = estimator.push(float(time_s), value, str(status))
        if reading is None:
            continue
        readings.append(reading)
        if wanted and reading.time_s >= wanted[0] and reading.status == "estimated":
            stages[wanted.pop(0)] = (reading, estimator.last_stages)
    return readings, stages


def score(readings: list, reference, window_s: float) -> list[dict]:
    rows = []
    for r in readings:
        if r.status != "estimated":
            continue
        hz = window_reference_hz(reference, r.time_s - window_s, r.time_s)
        if hz is not None:
            rows.append({"time_s": r.time_s, "bpm": r.bpm, "ppg_bpm": 60 * hz,
                         "error": abs(r.bpm - 60 * hz), "snr_db": r.snr_db})
    return rows


def summarise(rows: list[dict]) -> dict:
    error = np.array([row["error"] for row in rows])
    if error.size == 0:
        return {"n": 0, "mae": np.nan, "median": np.nan, "within5": np.nan}
    return {"n": int(error.size), "mae": float(error.mean()), "median": float(np.median(error)),
            "within5": float(100 * np.mean(error <= 5))}


def write_golden(frames: dict, subject: int) -> Path:
    """Everything the JS port needs to prove it computes what Python computes."""

    folder = OUTPUT / "golden" / f"subject{subject}"
    folder.mkdir(parents=True, exist_ok=True)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    readings, stages = replay(frames, "none", WEB_FPS, GOLDEN_TIMES_S)

    with open(folder / "frames.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "status", "r", "g", "b"])
        for t, s, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
            writer.writerow([repr(float(t)), str(s), *("" if np.isnan(v) else repr(float(v)) for v in rgb)])

    with open(folder / "readings.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "status", "reason", "bpm", "snr_db", "quality"])
        for r in readings:
            writer.writerow([repr(r.time_s), r.status, r.reason, "" if r.bpm is None else repr(r.bpm),
                             "" if r.snr_db is None else repr(r.snr_db), r.quality])

    windows = []
    for target, (reading, stage) in stages.items():
        windows.append({
            "requested_time_s": target, "time_s": reading.time_s, "bpm": reading.bpm, "snr_db": reading.snr_db,
            "grid_time_s": stage["time_seconds"].tolist(), "resampled_rgb": stage["rgb"].tolist(),
            "pos": stage["raw_pos"].tolist(), "filtered": stage["filtered"].tolist(),
            "frequencies_hz": stage["frequencies_hz"].tolist(), "power": stage["power"].tolist(),
        })
    (folder / "windows.json").write_text(json.dumps(windows), encoding="utf-8")

    nyquist = WEB_FPS / 2
    b, a = butter(config.forehead_filter_order,
                  [config.forehead_low_hz / nyquist, config.forehead_high_hz / nyquist], btype="band")
    settings = {
        "fps": WEB_FPS, "window_s": live.WINDOW_SECONDS, "update_s": live.UPDATE_SECONDS,
        "max_gap_s": live.MAX_GAP_SECONDS, "pos_window_s": config.pos_window_seconds,
        "pos_epsilon": config.pos_epsilon, "band_hz": [config.forehead_low_hz, config.forehead_high_hz],
        "filter": {"kind": "butter ba + filtfilt (scipy default padding)", "order": config.forehead_filter_order,
                   "b": b.tolist(), "a": a.tolist(), "zi": lfilter_zi(b, a).tolist(),
                   "padlen": 3 * max(len(a), len(b)), "padtype": "odd"},
        "snr_peak_half_width_hz": live.PEAK_HALF_WIDTH_HZ,
        "quality_db": {"good": live.GOOD_SNR_DB, "fair": live.FAIR_SNR_DB},
        "skin": {"method": config.skin_method, "calibration_s": config.chroma_calibration_seconds,
                 "chroma_half_width": config.chroma_half_width, "dark_value_max": config.hair_dark_value_max,
                 "edge_laplacian_min": config.hair_edge_laplacian_min},
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(DEVELOPMENT))
    args = parser.parse_args()
    if HELD_OUT & set(args.subjects):
        raise SystemExit("Held-out subjects 9, 10, 11 were used once already; they stay untouched.")

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    per_reading, summary = [], []
    for subject in args.subjects:
        frames = extract_frames(subject, config)
        reference = load_reference(subject_folder(subject) / "ground_truth.txt")
        scored = {}
        for arm, options in ARMS.items():
            readings, _ = replay(frames, **options)
            scored[arm] = {round(r["time_s"], 3): r for r in score(readings, reference, live.WINDOW_SECONDS)}
            summary.append({"subject": subject, "arm": arm, **summarise(list(scored[arm].values()))})
        for t in sorted(set(scored["dwt"]) & set(scored["web"])):
            per_reading.append({"subject": subject, "time_s": t, "ppg_bpm": scored["web"][t]["ppg_bpm"],
                                **{f"{arm}_{k}": scored[arm][t][k] for arm in ARMS for k in ("bpm", "error", "snr_db")}})
        line = "  ".join(f"{s['arm']}: within5 {s['within5']:.0f}% median {s['median']:.2f}"
                         for s in summary[-2:])
        print(f"subject {subject:>2}  {line}", flush=True)
        if subject == GOLDEN_SUBJECT:
            print(f"golden files: {write_golden(frames, subject)}", flush=True)

    for name, rows in (("summary.csv", summary), ("readings_paired.csv", per_reading)):
        with open(OUTPUT / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    both = {arm: np.array([row[f"{arm}_error"] for row in per_reading]) for arm in ARMS}
    bpm = {arm: np.array([row[f"{arm}_bpm"] for row in per_reading]) for arm in ARMS}
    print(f"\nall paired readings: {both['web'].size}")
    for arm, error in both.items():
        print(f"  {arm:4s} MAE {error.mean():.2f}  median {np.median(error):.2f}  within5 {100*np.mean(error<=5):.1f}%")
    print(f"  readings where the two arms differ by >1 BPM: {np.mean(abs(bpm['web']-bpm['dwt'])>1)*100:.1f}%")


if __name__ == "__main__":
    main()
