"""Ideas B + C: POS window length and Hann overlap-add.

    py ippg/experiments/pos_window_hann.py < /dev/null
Criteria: docs/plans/pos_window_hann_criteria.md. Needs outputs/webcam_sim_full/frames.
Outputs: outputs/pos_window_hann/
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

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
BAD = ("jpeg50", "jpeg20", "mp4v", "dark", "combo")
# name -> (POS window seconds, hann)
ARMS = {"POS": (1.6, False), "B1.0": (1.0, False), "B2.4": (2.4, False), "B3.2": (3.2, False),
        "C": (1.6, True), "B2.4+C": (2.4, True), "B3.2+C": (3.2, True), "B1.0+C": (1.0, True)}
OUT = web.OUTPUT.parent / "pos_window_hann"


def pos(rgb, seconds, hann):
    w = max(2, int(round(seconds * FPS)))
    taper = np.hanning(w) if hann else np.ones(w)
    out = np.zeros(len(rgb))
    for s in range(len(rgb) - w + 1):
        c = rgb[s:s + w] / rgb[s:s + w].mean(axis=0)
        s1 = c[:, 1] - c[:, 2]
        s2 = c[:, 1] + c[:, 2] - 2 * c[:, 0]
        sd2 = np.std(s2)
        h = s1 + (np.std(s1) / sd2 if sd2 > 1e-12 else 0.0) * s2
        out[s:s + w] += (h - h.mean()) * taper
    return out


def estimate(arm, grid, rgb, config):
    low, high = config.forehead_low_hz, config.forehead_high_hz
    seconds, hann = ARMS[arm]
    filtered = core.process_pulse(pos(rgb, seconds, hann), FPS, "pos", config).filtered
    bpm = read_bpm(grid, filtered, FPS, low, high)
    x = filtered - filtered.mean()
    f = np.fft.rfftfreq(x.size, 1.0 / FPS)
    snr, _ = live.self_snr_db(f, np.abs(np.fft.rfft(x)) ** 2, low, high, peak_hz=bpm / 60)
    return bpm, snr


def w5(sel, a, tol=5.0):
    e = np.array([abs(r[a] - r["ppg_bpm"]) for r in sel])
    return 100 * np.mean(e <= tol) if e.size else float("nan")


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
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
                for a in ARMS:
                    row[a], row[a + "_snr"] = estimate(a, st["time_seconds"], st["rgb"], config)
                assert abs(row["POS"] - r.bpm) < 1e-6, (n, cond, r.time_s, row["POS"], r.bpm)
                rows.append(row)
        print(f"s{n} done", flush=True)
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    bad = [r for r in rows if r["condition"] in BAD]
    res = {}
    print("\n+/-5 raw     " + " ".join(f"{c:>7s}" for c in CONDITIONS) + "      bad   +/-3all  MAEall")
    for a in ARMS:
        res[a] = {c: w5(by[c], a) for c in CONDITIONS}
        res[a]["bad"] = w5(bad, a)
        mae = np.mean([abs(r[a] - r["ppg_bpm"]) for r in rows])
        print(f"{a:10s} " + " ".join(f"{res[a][c]:7.1f}" for c in CONDITIONS)
              + f"  {res[a]['bad']:7.1f}  {w5(rows, a, 3):7.1f}  {mae:6.2f}")
    print("\nshown only (SNR >= -2 dB) +/-5 / % shown: clean, bad")
    for a in ARMS:
        out = []
        for sel in (by["clean"], bad):
            sh = [r for r in sel if r[a + "_snr"] >= live.FAIR_SNR_DB]
            out.append(f"{w5(sh, a):5.1f} / {100 * len(sh) / len(sel):5.1f}%")
        print(f"{a:10s} " + "   ".join(out))
    for c in ("clean", "jpeg50", "jpeg20"):
        print(f"\nper subject {c} ({'/'.join(ARMS)}):\n  " + " | ".join(
            f"s{n} " + "/".join(f"{w5([r for r in by[c] if r['subject'] == n], a):.0f}" for a in ARMS)
            for n in SUBJECTS))
    p = res["POS"]
    print()
    for a in list(ARMS)[1:]:
        per = lambda arm, n: w5([r for r in by["clean"] if r["subject"] == n], arm)  # noqa: E731
        drops = [n for n in SUBJECTS if per(a, n) < per("POS", n) - 2 - 1e-9]
        checks = {
            "1 clean": res[a]["clean"] >= p["clean"] - 0.5 - 1e-9 and not drops,
            "2 bad +2": res[a]["bad"] >= p["bad"] + 2 - 1e-9,
            "3 shake/lowres": all(res[a][c] >= p[c] - 1 - 1e-9 for c in ("shake", "lowres")),
        }
        print(f"{a}: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in checks.items())
              + f" -> {'PASS' if all(checks.values()) else 'fail'}; clean drops {drops}")


if __name__ == "__main__":
    main()
