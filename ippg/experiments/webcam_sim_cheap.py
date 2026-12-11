"""Cheap webcam simulation on the cached RGB: where it breaks, B2 on/off, quality light.

    py ippg/experiments/webcam_sim_cheap.py < /dev/null
Criteria: docs/plans/webcam_sim_cheap_criteria.md. Outputs: outputs/webcam_sim_cheap/
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402

SUBJECTS = (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24)
FORBIDDEN = {3, 9, 10, 11, 4, 17, 20, 23, 25}
WINDOW_S = 8.0
SEEDS = (0, 1, 2)
OUT = web.OUTPUT.parent / "webcam_sim_cheap"
CONDITIONS = ("clean", "noise1", "noise2", "noise4", "drop10", "drop25", "fps15", "jitter", "light", "combo")


def pulse_std(t: np.ndarray, rgb: np.ndarray) -> float:
    ok = ~np.any(np.isnan(rgb), axis=1)
    grid = np.arange(t[ok][0], t[ok][-1], 1 / 30)
    g = np.interp(grid, t[ok], rgb[ok, 1])
    sos = butter(3, [0.6, 3.0], btype="bandpass", fs=30, output="sos")
    return float(np.std(sosfiltfilt(sos, g - g.mean())))


def degrade(frames: dict, condition: str, seed: int, g_std: float):
    """Return (times, rgb with NaN rows for missing frames, statuses)."""

    rng = np.random.default_rng(seed)
    t = frames["time_s"].astype(float).copy()
    rgb = frames["rgb"].astype(float).copy()
    status = frames["status"].astype(str).copy()
    parts = {"combo": ("noise2", "drop10", "jitter", "light")}.get(condition, (condition,))
    for p in parts:
        if p.startswith("noise"):
            rgb += rng.normal(0, int(p[5:]) * g_std, rgb.shape)
        elif p.startswith("drop"):
            gone = rng.random(t.size) < int(p[4:]) / 100
            rgb[gone] = np.nan
            status[gone] = "dropped"
        elif p == "fps15":
            keep = np.arange(t.size) % 2 == 0
            t, rgb, status = t[keep], rgb[keep], status[keep]
        elif p == "jitter":
            t = t + rng.normal(0, 0.010, t.size)
            order = np.argsort(t)
            t, rgb, status = t[order], rgb[order], status[order]
        elif p == "light":
            gain = 1 + 0.03 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 2 * np.pi))
            steps = np.floor((t - t[0]) / 10.0).astype(int)
            jumps = 1 + rng.uniform(-0.02, 0.02, steps.max() + 1)
            rgb *= (gain * np.cumprod(jumps)[steps])[:, None]
    return t, rgb, status


def replay(t, rgb, status, tracking: bool) -> list:
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=web.WEB_FPS, tracking=tracking)
    out = []
    for ti, v, s in zip(t, rgb, status):
        r = est.push(float(ti), None if np.any(np.isnan(v)) else v, str(s))
        if r is not None and r.status == "estimated":
            out.append(r)
    return out


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = core.IPPGConfig(show_preview=False, max_duration_seconds=None)
    rows = []
    ref_cache: dict = {}
    for n in SUBJECTS:
        frames = web.extract_frames(n, cfg)
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        g_std = pulse_std(frames["time_s"].astype(float), frames["rgb"].astype(float))
        for cond in CONDITIONS:
            for seed in (SEEDS if cond != "clean" else (0,)):
                t, rgb, status = degrade(frames, cond, seed, g_std)
                for tracking in (False, True):
                    for r in replay(t, rgb, status, tracking):
                        key = (n, round(r.time_s, 3))
                        if key not in ref_cache:
                            hz = window_reference_hz(ref, r.time_s - WINDOW_S, r.time_s)
                            ref_cache[key] = None if hz is None else 60 * hz
                        if ref_cache[key] is None:
                            continue
                        rows.append({"subject": n, "condition": cond, "seed": seed, "tracking": int(tracking),
                                     "time_s": r.time_s, "bpm": r.bpm, "ppg_bpm": ref_cache[key],
                                     "error": abs(r.bpm - ref_cache[key]), "snr_db": r.snr_db,
                                     "quality": r.quality})
        print(f"s{n} done (g_std {g_std:.3f})", flush=True)

    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def w5(sel):
        e = np.array([r["error"] for r in sel])
        return (100 * np.mean(e <= 5)) if e.size else float("nan"), e.size

    summary = []
    for cond in CONDITIONS:
        off = [r for r in rows if r["condition"] == cond and not r["tracking"]]
        on = [r for r in rows if r["condition"] == cond and r["tracking"]]
        shown = [r for r in off if r["quality"] != "poor"]
        per = {n: w5([r for r in off if r["subject"] == n])[0] for n in SUBJECTS}
        s = {"condition": cond, "n_off": len(off), "w5_off": w5(off)[0], "w5_on": w5(on)[0],
             "mae_off": np.mean([r["error"] for r in off]), "mae_on": np.mean([r["error"] for r in on]),
             "w5_shown": w5(shown)[0], "coverage": 100 * len(shown) / max(len(off), 1),
             "worst_subject": min(per, key=per.get), "worst_w5": min(per.values()),
             **{f"w5_q_{q}": w5([r for r in off if r["quality"] == q])[0] for q in ("good", "fair", "poor")},
             **{f"n_q_{q}": sum(r["quality"] == q for r in off) for q in ("good", "fair", "poor")}}
        summary.append(s)
        print(f"{cond:7s} off={s['w5_off']:.1f} on={s['w5_on']:.1f} (B2 {s['w5_on']-s['w5_off']:+.1f}) "
              f"mae {s['mae_off']:.2f}/{s['mae_on']:.2f} | shown={s['w5_shown']:.1f} cov={s['coverage']:.0f}% "
              f"| good {s['w5_q_good']:.0f}({s['n_q_good']}) fair {s['w5_q_fair']:.0f}({s['n_q_fair']}) "
              f"poor {s['w5_q_poor']:.0f}({s['n_q_poor']}) | worst s{s['worst_subject']} {s['worst_w5']:.1f}",
              flush=True)
    off_all = [r for r in rows if not r["tracking"]]
    print("pooled quality: " + " ".join(f"{q}={w5([r for r in off_all if r['quality'] == q])[0]:.1f}"
                                        f"(n={w5([r for r in off_all if r['quality'] == q])[1]})"
                                        for q in ("good", "fair", "poor")), flush=True)
    # exploratory: threshold curve, pooled over degraded conditions
    for thr in (-6, -4, -3, -2, -1, 0, 1, 2):
        sel = [r for r in off_all if r["snr_db"] is not None and r["snr_db"] >= thr]
        print(f"  hide below {thr:+d} dB: shown {100*len(sel)/len(off_all):.0f}%  w5 {w5(sel)[0]:.1f}", flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
