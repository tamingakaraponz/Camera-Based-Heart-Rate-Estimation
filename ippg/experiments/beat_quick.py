"""Quick check: count pulse peaks in time (beat-to-beat) instead of reading the FFT peak.

Offline only: replays the web-equivalent LiveEstimator (8 s window, fixed 30 fps, no DWT) on the
cached per-frame RGB of development subjects 5, 8, 12, 13, 14, 15 and, for every reading, takes
the filtered POS pulse the estimator already made (no new filtering).

Fixed BEFORE running (2026-12-08):
  F   FFT + B1 (zero-padding x8, +-1 coarse bin around today's peak) = current best
  K8  peak counting on the last 8 s of the filtered pulse
  K4  peak counting on the last 4 s of the same pulse (follows fast changes sooner)
  Peak counting = the project's existing skin_select.oracle.peak_rate_bpm (peaks at least
  60/180 s apart, prominence >= 0.3 x std, rate = 60 / median gap; NaN if < 3 peaks).
  Two references, both from the PPG waveform only:
    ref_fft   PPG dominant frequency over the last 8 s (the reference used so far)
    ref_beat  PPG peak counting over the same span as the method (8 s for F and K8, 4 s for K4)
  "Promising" (rough guide): K8 or K4 raises Subject 14 within +-5 by >= 5 points vs F, AND
  pooled within +-5 not more than 1 point below F, AND it gives an answer >= 95% of the time
  (both judged against ref_beat of the method's own span).
Outputs: outputs/beat/quick_summary.csv, outputs/beat/quick_readings.csv
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from b1_quick import JUMP_BPM, SUBJECTS  # noqa: E402
from b2b1_quick import refine  # noqa: E402
from skin_select.oracle import peak_rate_bpm  # noqa: E402
from skin_select.reference import load_reference, window_peak_bpm, window_reference_hz  # noqa: E402

WINDOW_S = 8.0
OUT = web.OUTPUT.parent / "beat"
METHODS = {"F": 8.0, "K8": 8.0, "K4": 4.0}  # method -> span it describes


def replay(subject: int) -> list[dict]:
    frames = web.extract_frames(subject, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    low, high = config.forehead_low_hz, config.forehead_high_hz
    estimator = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=web.WEB_FPS, pad_factor=1)
    ref = load_reference(web.subject_folder(subject) / "ground_truth.txt")
    rows = []
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        reading = estimator.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if reading is None or reading.status != "estimated":
            continue
        s = estimator.last_stages
        hz = window_reference_hz(ref, reading.time_s - WINDOW_S, reading.time_s)
        if hz is None:
            continue
        grid, pulse = s["time_seconds"], s["filtered"]
        row = {"subject": subject, "time_s": reading.time_s, "ref_fft": 60 * hz,
               "F": refine(s, web.WEB_FPS, reading.bpm / 60.0, low, high),
               "K8": peak_rate_bpm(pulse, web.WEB_FPS),
               "K4": peak_rate_bpm(pulse[grid >= grid[-1] - 4.0], web.WEB_FPS)}
        for span in (8.0, 4.0):
            row[f"ref_beat{int(span)}"] = window_peak_bpm(ref, reading.time_s - span, reading.time_s)
        rows.append(row)
    return rows


def ref_beat(name: str) -> str:
    return f"ref_beat{int(METHODS[name])}"


def summarise(rows: list[dict], name: str, ref_col: str) -> dict:
    have = [r for r in rows if np.isfinite(r[name]) and np.isfinite(r[ref_col])]
    err = np.array([abs(r[name] - r[ref_col]) for r in have])
    jumps = sum(1 for a, b in zip(have, have[1:]) if a["subject"] == b["subject"]
                and abs(b["time_s"] - a["time_s"] - 1) < 0.1 and abs(b[name] - a[name]) > JUMP_BPM)
    coverage = 100 * np.mean([np.isfinite(r[name]) for r in rows]) if rows else np.nan
    return {"n": err.size, "coverage": coverage, "within5": 100 * np.mean(err <= 5) if err.size else np.nan,
            "within3": 100 * np.mean(err <= 3) if err.size else np.nan, "mae": err.mean() if err.size else np.nan,
            "big_jumps": jumps}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [row for n in SUBJECTS for row in replay(n)]
    with open(OUT / "quick_readings.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for ref_kind in ("ref_fft", "ref_beat"):
        for name in METHODS:
            ref_col = "ref_fft" if ref_kind == "ref_fft" else ref_beat(name)
            pooled = summarise(rows, name, ref_col)
            per = {n: summarise([r for r in rows if r["subject"] == n], name, ref_col)["within5"] for n in SUBJECTS}
            summary.append({"reference": ref_col, "method": name, **pooled, **{f"within5_s{n}": v for n, v in per.items()}})
            print(f"{ref_col:10s} {name:3s} n={pooled['n']} cover={pooled['coverage']:.1f}% within5={pooled['within5']:.1f} "
                  f"within3={pooled['within3']:.1f} mae={pooled['mae']:.2f} jumps={pooled['big_jumps']} "
                  f"per-subject within5={[round(v) for v in per.values()]}", flush=True)
    with open(OUT / "quick_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
