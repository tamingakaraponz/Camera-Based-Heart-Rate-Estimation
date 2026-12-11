"""P1: POS vs G vs G-R vs CHROM on compressed copies of the dev videos.

    py ippg/experiments/compression_color.py < /dev/null
Criteria: docs/plans/compression_color_criteria.md. Needs outputs/webcam_sim_full/frames (webcam_sim_extract.py).
Outputs: outputs/compression_color/
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, filtfilt, windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from fft_s14 import read_bpm  # noqa: E402
from webcam_sim_extract import CONDITIONS, FORBIDDEN, OUT as FRAMES_OUT, SUBJECTS  # noqa: E402

WINDOW_S = 8.0
FPS = web.WEB_FPS
METHODS = ("POS", "G", "G-R", "CHROM")
COMPRESSED = ("jpeg50", "jpeg20", "mp4v", "combo")
OUT = web.OUTPUT.parent / "compression_color"


def chrom(rgb, fps):
    """CHROM overlap-add (de Haan & Jeanne 2013); returns the covered length only."""
    length = int(np.ceil(1.6 * fps))
    length += length % 2
    half = length // 2
    b, a = butter(3, [.7, 2.5], btype="bandpass", fs=fps)
    out = np.zeros(len(rgb))
    stop = 0
    for start in range(0, len(rgb) - length + 1, half):
        part = rgb[start:start + length]
        n = part / part.mean(axis=0)
        x = 3 * n[:, 0] - 2 * n[:, 1]
        y = 1.5 * n[:, 0] + n[:, 1] - 1.5 * n[:, 2]
        x, y = filtfilt(b, a, x), filtfilt(b, a, y)
        out[start:start + length] += (x - np.std(x) / max(np.std(y), 1e-12) * y) * windows.hann(length)
        stop = start + length
    return out[:stop]


def method_bpm(name, grid, rgb, config, low, high):
    if name == "POS":
        pulse = core.calculate_pos(rgb, FPS, config.pos_window_seconds, config.pos_epsilon)
    elif name == "CHROM":
        pulse = chrom(rgb, FPS)
        grid = grid[:pulse.size]
    else:
        norm = rgb / rgb.mean(axis=0)
        pulse = norm[:, 1] - 1 if name == "G" else norm[:, 1] - norm[:, 0]
    filtered = core.process_pulse(pulse, FPS, "pos", config).filtered
    return read_bpm(grid, filtered, FPS, low, high)


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    low, high = config.forehead_low_hz, config.forehead_high_hz
    rows = []
    for n in SUBJECTS:
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        for cond in CONDITIONS:
            d = np.load(FRAMES_OUT / "frames" / f"s{n}_{cond}.npz")
            est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=FPS, hide_poor=False)
            for t, v, s in zip(d["time_s"], d["rgb"], d["status"]):
                r = est.push(float(t), None if np.any(np.isnan(v)) else v, str(s))
                if r is None or r.status != "estimated":
                    continue
                hz = window_reference_hz(ref, r.time_s - WINDOW_S, r.time_s)
                if hz is None:
                    continue
                st = est.last_stages
                row = {"subject": n, "condition": cond, "time_s": r.time_s, "ppg_bpm": 60 * hz}
                for m in METHODS:
                    row[m] = method_bpm(m, st["time_seconds"], st["rgb"], config, low, high)
                assert abs(row["POS"] - r.bpm) < 1e-6, (n, cond, r.time_s, row["POS"], r.bpm)
                rows.append(row)
        print(f"s{n} done", flush=True)
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def w5(sel, m):
        e = np.array([abs(r[m] - r["ppg_bpm"]) for r in sel])
        return 100 * np.mean(e <= 5) if e.size else float("nan")

    by = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    comp = [r for r in rows if r["condition"] in COMPRESSED]
    print("method  " + " ".join(f"{c:>7s}" for c in CONDITIONS) + "  compressed")
    res = {}
    for m in METHODS:
        res[m] = {c: w5(by[c], m) for c in CONDITIONS}
        res[m]["compressed"] = w5(comp, m)
        res[m]["per_clean"] = {n: w5([r for r in by["clean"] if r["subject"] == n], m) for n in SUBJECTS}
        print(f"{m:7s} " + " ".join(f"{res[m][c]:7.1f}" for c in CONDITIONS) + f"  {res[m]['compressed']:7.1f}")
    for c in ("clean", "jpeg50", "jpeg20", "mp4v"):
        print(f"per subject {c}: " + " | ".join(
            f"s{n} " + "/".join(f"{w5([r for r in by[c] if r['subject'] == n], m):.0f}" for m in METHODS)
            for n in SUBJECTS) + "   (POS/G/G-R/CHROM)")
    p = res["POS"]
    for m in METHODS[1:]:
        q1 = all((res[m]["clean"] - res[m][c]) < (p["clean"] - p[c]) for c in ("jpeg50", "jpeg20"))
        drops = [n for n in SUBJECTS if res[m]["per_clean"][n] < p["per_clean"][n] - 2 - 1e-9]
        cand = (res[m]["compressed"] >= p["compressed"] + 5 and res[m]["clean"] >= p["clean"] - 1 and not drops)
        print(f"{m}: Q1 smaller JPEG drop than POS = {q1}; candidate = {cand}; clean drops {drops}")


if __name__ == "__main__":
    main()
