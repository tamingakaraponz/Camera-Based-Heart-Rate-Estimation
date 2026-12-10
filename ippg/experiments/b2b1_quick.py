"""Quick check: B2 (peak tracking) again, now on top of B1 (zero-padding x8).

Division of work: B2 chooses WHICH coarse peak (PeakTracker, settings of docs/plans/B2_TRACKING_PLAN.md
section 4); B1 then reads WHERE that peak is (zero-padding x8, search within +-1 coarse bin of
the chosen peak).  Offline only, app code unchanged.

Fixed before running (2026-12-08):
  runs   8 s: Z (baseline), Z+B2 ratio 0.80, Z+B2 ratio 0.90; 6 s: Z (baseline), Z+B2 ratio 0.80
  "promising" (rough guide): big jumps at least 25% fewer than its Z baseline, within +-5 not lower,
  hurt <= helped.
Development subjects 5, 8, 12, 13, 14, 15 only; PPG waveform reference only.
Outputs: outputs/b2b1/quick_summary.csv, outputs/b2b1/quick_readings_w{6,8}.csv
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
from b1_quick import JUMP_BPM, PAD_FACTOR, SUBJECTS  # noqa: E402
from skin_select.reference import load_reference  # noqa: E402

OUT = web.OUTPUT.parent / "b2b1"
RUNS = {8.0: {"Z": None, "ZB80": 0.80, "ZB90": 0.90}, 6.0: {"Z": None, "ZB80": 0.80}}


def refine(stages: dict, fps: float, peak_hz: float, low: float, high: float) -> float:
    """Zero-padding x8; the strongest fine bin within +-1 coarse bin of peak_hz."""
    t, signal = stages["time_seconds"], stages["filtered"]
    uniform_time = np.arange(t[0], t[-1], 1.0 / fps)  # same steps as core.calculate_spectrum
    centred = np.interp(uniform_time, t, signal)
    centred = centred - centred.mean()
    n = centred.size
    spacing = stages["frequencies_hz"][1] - stages["frequencies_hz"][0]
    fine = np.abs(np.fft.rfft(centred, n=n * PAD_FACTOR)) ** 2
    fine_f = np.fft.rfftfreq(n * PAD_FACTOR, d=1.0 / fps)
    near = (np.abs(fine_f - peak_hz) <= spacing + 1e-12) & (fine_f >= low) & (fine_f <= high)
    return float(fine_f[near][np.argmax(fine[near])] * 60)


def replay(subject: int, window_s: float, ratio: float | None) -> dict[float, dict]:
    frames = web.extract_frames(subject, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    low, high = config.forehead_low_hz, config.forehead_high_hz
    estimator = live.LiveEstimator(config, window_s=window_s, fixed_fps=web.WEB_FPS, tracking=ratio is not None, pad_factor=1,
                                   tracker_settings=None if ratio is None else {"close_ratio": ratio})
    reference = load_reference(web.subject_folder(subject) / "ground_truth.txt")
    out = {}
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        reading = estimator.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if reading is None or reading.status != "estimated":
            continue
        bpm = refine(estimator.last_stages, web.WEB_FPS, reading.bpm / 60.0, low, high)
        scored = web.score([replace(reading, bpm=bpm)], reference, window_s)
        if scored:
            mode = estimator.last_tracking.get("mode", "") if ratio is not None else ""
            out[round(reading.time_s, 6)] = {"bpm": bpm, "err": scored[0]["error"], "ppg": scored[0]["ppg_bpm"], "mode": mode}
    return out


def summarise(rows: list[dict], name: str) -> dict:
    err = np.array([r[f"{name}_err"] for r in rows])
    base = np.array([r["Z_err"] for r in rows])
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
    for window_s, runs in RUNS.items():
        rows = []
        for n in SUBJECTS:
            results = {name: replay(n, window_s, ratio) for name, ratio in runs.items()}
            times = sorted(set.intersection(*(set(r) for r in results.values())))
            for t in times:
                row = {"subject": n, "time_s": t, "ppg_bpm": results["Z"][t]["ppg"]}
                for name in runs:
                    row.update({f"{name}_bpm": results[name][t]["bpm"], f"{name}_err": results[name][t]["err"],
                                f"{name}_mode": results[name][t]["mode"]})
                rows.append(row)
        with open(OUT / f"quick_readings_w{int(window_s)}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for name in runs:
            pooled = summarise(rows, name)
            per_subject = {n: summarise([r for r in rows if r["subject"] == n], name)["within5"] for n in SUBJECTS}
            summary.append({"window_s": window_s, "run": name, **pooled, **{f"within5_s{n}": v for n, v in per_subject.items()}})
            print(f"w{window_s:.0f} {name:5s} n={pooled['n']} within5={pooled['within5']:.1f} within3={pooled['within3']:.1f} "
                  f"mae={pooled['mae']:.3f} jumps={pooled['big_jumps']} helped={pooled['helped']} hurt={pooled['hurt']} "
                  f"per-subject within5={[round(v) for v in per_subject.values()]}", flush=True)
    with open(OUT / "quick_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
