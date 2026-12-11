"""FFT read-out tweaks for S14 (Hann / harmonic / centroid). Criteria: docs/plans/fft_s14_criteria.md

    py ippg/experiments/fft_s14.py < /dev/null
Uses the cached RGB (outputs/web_prep/frames). Scores against the contact PPG waveform only.
Outputs: outputs/fft_s14/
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
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402

SUBJECTS = (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24)
FORBIDDEN = {3, 9, 10, 11, 4, 17, 20, 23, 25}
WINDOW_S = 8.0
PAD = 8
OUT = web.OUTPUT.parent / "fft_s14"
ARMS = {
    "A0_base": dict(),
    "A1_hann": dict(hann=True),
    "A2_harmonic": dict(harmonic=0.5),
    "A3_centroid": dict(centroid=True),
    "X_hann_centroid": dict(hann=True, centroid=True),
    "X_hann_harmonic": dict(hann=True, harmonic=0.5),
}


def read_bpm(t, x, fps, low, high, hann=False, harmonic=0.0, centroid=False, pad=PAD) -> float:
    """BPM from one filtered window; with defaults identical to LiveEstimator (max bin + B1)."""

    grid = np.arange(t[0], t[-1], 1.0 / fps)
    xs = np.interp(grid, t, x)
    xs = xs - xs.mean()
    w = np.hanning(xs.size) if hann else np.ones(xs.size)
    f = np.fft.rfftfreq(xs.size, d=1.0 / fps)
    p = np.abs(np.fft.rfft(xs * w)) ** 2
    band = (f >= low) & (f <= high)
    score = p.copy()
    if harmonic:
        score = p + harmonic * np.interp(2 * f, f, p, right=0.0)
    peak = float(f[band][np.argmax(score[band])])
    size = xs.size * pad
    ff = np.fft.rfftfreq(size, d=1.0 / fps)
    pf = np.abs(np.fft.rfft(xs * w, n=size)) ** 2
    near = (np.abs(ff - peak) <= (f[1] - f[0]) + 1e-12) & (ff >= low) & (ff <= high)
    if not np.any(near):
        return 60 * peak
    if centroid:
        return 60 * float(np.sum(ff[near] * pf[near]) / np.sum(pf[near]))
    return 60 * float(ff[near][np.argmax(pf[near])])


def windows_for(frames: dict) -> list[tuple]:
    """(time_s, live bpm, t, filtered) for every estimated reading."""

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=web.WEB_FPS, pad_factor=PAD)
    out = []
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        r = est.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if r is not None and r.status == "estimated":
            s = est.last_stages
            out.append((r.time_s, r.bpm, s["time_seconds"], s["filtered"]))
    return out


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = core.IPPGConfig(show_preview=False, max_duration_seconds=None)
    low, high = cfg.forehead_low_hz, cfg.forehead_high_hz
    rows = []
    for n in SUBJECTS:
        frames = web.extract_frames(n, cfg)
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        for time_s, live_bpm, t, x in windows_for(frames):
            hz = window_reference_hz(ref, time_s - WINDOW_S, time_s)
            if hz is None:
                continue
            row = {"subject": n, "time_s": time_s, "ppg_bpm": 60 * hz}
            for name, kw in ARMS.items():
                row[name] = read_bpm(t, x, web.WEB_FPS, low, high, **kw)
            assert abs(row["A0_base"] - live_bpm) < 1e-6, (n, time_s, row["A0_base"], live_bpm)
            rows.append(row)
        print(f"s{n}: {sum(r['subject'] == n for r in rows)} readings", flush=True)

    summary = []
    for name in ARMS:
        err = np.array([abs(r[name] - r["ppg_bpm"]) for r in rows])
        per = {n: 100 * np.mean([abs(r[name] - r["ppg_bpm"]) <= 5 for r in rows if r["subject"] == n])
               for n in SUBJECTS}
        summary.append({"arm": name, "n": err.size, "within5": 100 * np.mean(err <= 5),
                        "within3": 100 * np.mean(err <= 3), "mae": err.mean(),
                        **{f"s{n}": v for n, v in per.items()}})
    base = summary[0]
    for s in summary:
        drops = [n for n in SUBJECTS if s[f"s{n}"] < base[f"s{n}"] - 2 - 1e-9]
        s["pass"] = (s["within5"] >= base["within5"] - 1e-9 and s["mae"] <= base["mae"] + 1e-9
                     and s["s14"] >= base["s14"] + 3.5 and not drops) if s is not base else ""
        s["drops"] = " ".join(f"s{n}" for n in drops)
        print(f"{s['arm']:16s} w5={s['within5']:.1f} w3={s['within3']:.1f} mae={s['mae']:.2f} "
              f"s14={s['s14']:.1f} s15={s['s15']:.1f} drops=[{s['drops']}] pass={s['pass']}", flush=True)
        print("   " + " ".join(f"s{n}={s[f's{n}']:.1f}" for n in SUBJECTS), flush=True)
    for fname, data in (("summary.csv", summary), ("readings.csv", rows)):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
