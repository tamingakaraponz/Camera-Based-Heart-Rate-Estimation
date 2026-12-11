"""Idea A: choose POS alpha from the pulse band only.

    py ippg/experiments/pos_alpha_band.py --synthetic < /dev/null   # self-check first
    py ippg/experiments/pos_alpha_band.py < /dev/null               # dev 11 x 8 conditions
Criteria: docs/plans/pos_alpha_band_criteria.md. Needs outputs/webcam_sim_full/frames (webcam_sim_extract.py).
Outputs: outputs/pos_alpha_band/
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import detrend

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
ARMS = ("POS", "A1", "A1f", "A2", "A1n")  # A1n = diagnostic: A1 normalisation, raw alpha
BAD = ("jpeg50", "jpeg20", "mp4v", "dark", "combo")
OUT = web.OUTPUT.parent / "pos_alpha_band"
EPS = 1e-12


def _band(x, config):
    return core.bandpass_filter(x, FPS, config.forehead_low_hz, config.forehead_high_hz,
                                config.forehead_filter_order)


def _rolling_mean(rgb, w):
    """Mean of the w samples around each sample (window clamped inside the signal)."""

    c = np.vstack([np.zeros((1, 3)), np.cumsum(rgb, axis=0)])
    n = len(rgb)
    lo = np.clip(np.arange(n) - w // 2, 0, n - w)
    return (c[lo + w] - c[lo]) / w


def pos_variant(rgb, arm, config):
    """POS overlap-add; only the way alpha (and for A1/A1f the normalisation) is formed changes."""

    if arm == "POS":
        return core.calculate_pos(rgb, FPS, config.pos_window_seconds, config.pos_epsilon)
    w = max(2, int(round(config.pos_window_seconds * FPS)))
    n = len(rgb)
    pulse = np.zeros(n)
    if arm in ("A1", "A1f", "A1n"):
        c = rgb / _rolling_mean(rgb, w)
        s1_all = c[:, 1] - c[:, 2]
        s2_all = c[:, 1] + c[:, 2] - 2 * c[:, 0]
        f1, f2 = _band(s1_all, config), _band(s2_all, config)
    for s in range(n - w + 1):
        e = s + w
        if arm == "A2":
            c = rgb[s:e] / rgb[s:e].mean(axis=0)
            s1 = c[:, 1] - c[:, 2]
            s2 = c[:, 1] + c[:, 2] - 2 * c[:, 0]
            sd2 = np.std(detrend(s2))
            alpha = np.std(detrend(s1)) / sd2 if sd2 > EPS else 0.0
        else:
            a1, a2 = (s1_all[s:e], s2_all[s:e]) if arm == "A1n" else (f1[s:e], f2[s:e])
            sd2 = np.std(a2)
            alpha = np.std(a1) / sd2 if sd2 > EPS else 0.0
            s1, s2 = (f1[s:e], f2[s:e]) if arm == "A1f" else (s1_all[s:e], s2_all[s:e])
        h = s1 + alpha * s2
        pulse[s:e] += h - h.mean()
    return pulse


def estimate(arm, grid, rgb, config):
    """(bpm, snr_db) using the same filter, read-out and SNR as LiveEstimator."""

    low, high = config.forehead_low_hz, config.forehead_high_hz
    filtered = core.process_pulse(pos_variant(rgb, arm, config), FPS, "pos", config).filtered
    bpm = read_bpm(grid, filtered, FPS, low, high)
    x = filtered - filtered.mean()
    f = np.fft.rfftfreq(x.size, 1.0 / FPS)
    snr, _ = live.self_snr_db(f, np.abs(np.fft.rfft(x)) ** 2, low, high, peak_hz=bpm / 60)
    return bpm, snr


# ---------------------------------------------------------------- synthetic self-check
def _rgb_from(s1, s2):
    return np.stack([-s2 / 3, s1 / 2 + s2 / 6, -s1 / 2 + s2 / 6], axis=1)


def synthetic() -> bool:
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    t = np.arange(int(WINDOW_S * FPS)) / FPS
    pulse = np.sin(2 * np.pi * 1.2 * t)                      # 72 BPM
    slow = np.sin(2 * np.pi * 0.25 * t + 0.4)                # large head drift
    fast = np.sin(2 * np.pi * 0.9 * t + 1.0)                 # 54 BPM, opposite in S1/S2
    light = 0.01 * np.sin(2 * np.pi * 0.1 * t)[:, None]
    base = np.array([180.0, 140.0, 120.0])
    clean = base * (1 + _rgb_from(.24 * pulse, .64 * pulse) * 1e-3 + light)
    noisy = base * (1 + 1e-3 * (_rgb_from(.24 * pulse, .64 * pulse) + 3 * _rgb_from(slow, -2 * slow)
                                + _rgb_from(fast, -.5 * fast)) + light)
    ok = True
    for name, rgb in (("clean", clean), ("noisy", noisy)):
        res = {a: estimate(a, t, rgb, config)[0] for a in ARMS}
        print(name, " ".join(f"{a} {v:.1f}" for a, v in res.items()))
        if name == "clean":
            ok &= all(abs(v - 72) <= 1 for v in res.values())
        else:
            ok &= abs(res["POS"] - 72) > 5 and abs(res["A1"] - 72) <= 1
    print("synthetic check", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------- dev run
def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    rows, cost = [], {a: 0.0 for a in ARMS}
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
                for a in ARMS:
                    t0 = time.perf_counter()
                    row[a], row[a + "_snr"] = estimate(a, st["time_seconds"], st["rgb"], config)
                    cost[a] += time.perf_counter() - t0
                assert abs(row["POS"] - r.bpm) < 1e-6, (n, cond, r.time_s, row["POS"], r.bpm)
                rows.append(row)
        print(f"s{n} done", flush=True)
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report(rows, cost)


def _err(sel, a):
    return np.array([abs(r[a] - r["ppg_bpm"]) for r in sel])


def w5(sel, a, tol=5.0):
    e = _err(sel, a)
    return 100 * np.mean(e <= tol) if e.size else float("nan")


def report(rows, cost) -> None:
    by = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    bad = [r for r in rows if r["condition"] in BAD]
    res = {}
    print("\n+/-5 BPM raw  " + " ".join(f"{c:>7s}" for c in CONDITIONS) + "      bad")
    for a in ARMS:
        res[a] = {c: w5(by[c], a) for c in CONDITIONS}
        res[a]["bad"] = w5(bad, a)
        print(f"{a:10s} " + " ".join(f"{res[a][c]:7.1f}" for c in CONDITIONS) + f"  {res[a]['bad']:7.1f}")
    print("\n+/-3 BPM raw / MAE (all conditions)")
    for a in ARMS:
        print(f"{a:10s} +/-3 {w5(rows, a, 3):5.1f}  MAE {np.mean(_err(rows, a)):5.2f}"
              f"  +/-3 clean {w5(by['clean'], a, 3):5.1f}  MAE clean {np.mean(_err(by['clean'], a)):5.2f}")
    print("\nshown only (SNR >= -2 dB): +/-5 / % shown")
    for a in ARMS:
        for c in ("clean",) + BAD:
            sel = [r for r in by[c] if r[a + "_snr"] >= live.FAIR_SNR_DB]
            print(f"{a:5s} {c:7s} {w5(sel, a):5.1f} / {100 * len(sel) / max(1, len(by[c])):5.1f}%", end="   ")
        print()
    for c in ("clean", "jpeg50", "jpeg20", "dark"):
        print(f"\nper subject {c} (POS/A1/A1f/A2): " + " | ".join(
            f"s{n} " + "/".join(f"{w5([r for r in by[c] if r['subject'] == n], a):.0f}" for a in ARMS)
            for n in SUBJECTS))
    print("\ntime per reading (ms): " + " ".join(f"{a} {1000 * cost[a] / len(rows):.1f}" for a in ARMS))
    p = res["POS"]
    print()
    for a in ARMS[1:]:
        drops = [n for n in SUBJECTS
                 if w5([r for r in by["clean"] if r["subject"] == n], a)
                 < w5([r for r in by["clean"] if r["subject"] == n], "POS") - 2 - 1e-9]
        checks = {
            "1 clean": res[a]["clean"] >= p["clean"] - 0.5 - 1e-9 and not drops,
            "2 bad +3": res[a]["bad"] >= p["bad"] + 3 - 1e-9,
            "3 shake/lowres": all(res[a][c] >= p[c] - 1 - 1e-9 for c in ("shake", "lowres")),
            "4 time": cost[a] <= 2 * cost["POS"],
        }
        print(f"{a}: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in checks.items())
              + f" -> {'PASS' if all(checks.values()) else 'fail'}; clean drops {drops}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    if args.synthetic:
        sys.exit(0 if synthetic() else 1)
    main()
