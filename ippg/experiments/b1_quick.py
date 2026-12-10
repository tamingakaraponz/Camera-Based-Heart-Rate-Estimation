"""B1 quick check: read the heart-rate peak more finely (between FFT bins).

Offline only: replays the web-equivalent LiveEstimator on the cached per-frame RGB of the
development subjects and refines each reading's peak afterwards.  The app code is not changed.

Settings fixed BEFORE running (2026-12-08):
  base  - today's answer: the highest in-band bin
  P     - parabolic interpolation on power through the peak bin and its two neighbours;
          no shift when the peak is at a band edge or the three points are not a hill
  Z     - zero-padding to 8x the length; search only within +-1 original bin of today's peak
          (B1 refines the position of the same peak, it never picks another peak)
Windows: 8 s (current default) and 6 s.  fixed_fps 30, denoise none (the web settings).
"Promising" (rough guide, written before running): P or Z at 8 s gives within +-3 BPM at least
+5 points or MAE at least 0.2 BPM lower, AND big jumps at least 25% fewer, AND within +-5 not lower,
AND hurt <= helped.

Outputs: outputs/b1/quick_summary.csv, outputs/b1/quick_readings_w{6,8}.csv
Development subjects only (5, 8, 12, 13, 14, 15); never held-out or Subject 3.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference  # noqa: E402

SUBJECTS = (5, 8, 12, 13, 14, 15)
WINDOWS = (8.0, 6.0)
PAD_FACTOR = 8
JUMP_BPM = 5.0
OUT = web.OUTPUT.parent / "b1"


def parabolic_bpm(freqs: np.ndarray, power: np.ndarray, low: float, high: float) -> float:
    band = np.flatnonzero((freqs >= low) & (freqs <= high))
    k = int(band[np.argmax(power[band])])
    if k == band[0] or k == band[-1]:
        return float(freqs[k] * 60)
    a, b, c = power[k - 1], power[k], power[k + 1]
    denom = a - 2 * b + c
    if denom >= 0:  # not a hill
        return float(freqs[k] * 60)
    shift = 0.5 * (a - c) / denom
    return float((freqs[k] + shift * (freqs[1] - freqs[0])) * 60)


def zeropad_bpm(stages: dict, fps: float, low: float, high: float) -> float:
    t, signal = stages["time_seconds"], stages["filtered"]
    uniform_time = np.arange(t[0], t[-1], 1.0 / fps)  # same steps as core.calculate_spectrum
    centred = np.interp(uniform_time, t, signal)
    centred = centred - centred.mean()
    n = centred.size
    freqs, power = stages["frequencies_hz"], stages["power"]
    band = np.flatnonzero((freqs >= low) & (freqs <= high))
    peak_hz = freqs[int(band[np.argmax(power[band])])]
    spacing = freqs[1] - freqs[0]
    fine = np.abs(np.fft.rfft(centred, n=n * PAD_FACTOR)) ** 2
    fine_f = np.fft.rfftfreq(n * PAD_FACTOR, d=1.0 / fps)
    near = (np.abs(fine_f - peak_hz) <= spacing + 1e-12) & (fine_f >= low) & (fine_f <= high)
    return float(fine_f[near][np.argmax(fine[near])] * 60)


def replay(subject: int, window_s: float) -> list[dict]:
    frames = web.extract_frames(subject, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    low, high = config.forehead_low_hz, config.forehead_high_hz
    estimator = live.LiveEstimator(config, window_s=window_s, fixed_fps=web.WEB_FPS, pad_factor=1)
    reference = load_reference(web.subject_folder(subject) / "ground_truth.txt")
    rows = []
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        reading = estimator.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if reading is None or reading.status != "estimated":
            continue
        s = estimator.last_stages
        variants = {"base": reading.bpm,
                    "P": parabolic_bpm(s["frequencies_hz"], s["power"], low, high),
                    "Z": zeropad_bpm(s, web.WEB_FPS, low, high)}
        scored = {name: web.score([replace(reading, bpm=bpm)], reference, window_s) for name, bpm in variants.items()}
        if not scored["base"]:
            continue  # no PPG reference for this window
        rows.append({"subject": subject, "time_s": reading.time_s, "ppg_bpm": scored["base"][0]["ppg_bpm"],
                     **{f"{n}_bpm": v for n, v in variants.items()},
                     **{f"{n}_err": scored[n][0]["error"] for n in variants}})
    return rows


def summarise(rows: list[dict], name: str) -> dict:
    err = np.array([r[f"{name}_err"] for r in rows])
    base = np.array([r["base_err"] for r in rows])
    jumps = 0
    for prev, cur in zip(rows, rows[1:]):
        if prev["subject"] == cur["subject"] and abs(cur["time_s"] - prev["time_s"] - 1) < 0.1:
            jumps += abs(cur[f"{name}_bpm"] - prev[f"{name}_bpm"]) > JUMP_BPM
    return {"n": err.size, "within5": 100 * np.mean(err <= 5), "within3": 100 * np.mean(err <= 3),
            "mae": err.mean(), "big_jumps": jumps,
            "helped": int(np.sum((base > 5) & (err <= 5))), "hurt": int(np.sum((base <= 5) & (err > 5)))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for window_s in WINDOWS:
        rows = [row for n in SUBJECTS for row in replay(n, window_s)]
        with open(OUT / f"quick_readings_w{int(window_s)}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for name in ("base", "P", "Z"):
            pooled = summarise(rows, name)
            per_subject = {n: summarise([r for r in rows if r["subject"] == n], name)["within5"] for n in SUBJECTS}
            summary.append({"window_s": window_s, "run": name, **pooled,
                            **{f"within5_s{n}": v for n, v in per_subject.items()}})
            print(f"w{window_s:.0f} {name:4s} n={pooled['n']} within5={pooled['within5']:.1f} "
                  f"within3={pooled['within3']:.1f} mae={pooled['mae']:.3f} jumps={pooled['big_jumps']} "
                  f"helped={pooled['helped']} hurt={pooled['hurt']}", flush=True)
    with open(OUT / "quick_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
