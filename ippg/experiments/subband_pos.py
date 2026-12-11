"""Sub-band POS (Wang et al. 2017, Physiol. Meas. 38(6)) in place of the POS step.

    py ippg/experiments/subband_pos.py --synthetic < /dev/null   # self-check first
    py ippg/experiments/subband_pos.py < /dev/null               # dev 11 x all conditions
Plan: docs/plans/SUBBAND_POS_PLAN.md · criteria: docs/plans/subband_pos_criteria.md
Needs outputs/webcam_sim_full/frames (webcam_sim_extract.py, incl. --conditions h264_*).
Outputs: outputs/subband_pos/
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from fft_s14 import read_bpm  # noqa: E402
from h264_encode import H264_CONDITIONS  # noqa: E402
from webcam_sim_extract import CONDITIONS, FORBIDDEN, OUT as FRAMES_OUT, SUBJECTS  # noqa: E402

WINDOW_S = 8.0
FPS = web.WEB_FPS
EPS = 1e-12
# name -> (sub-window seconds or None = whole 8 s window once, weight w, Hann before FFT). Main arm: SB8w.
ARMS = {"POS": None, "SB8w": (None, True, False), "SB8": (None, False, False),
        "SB4w": (4.0, True, False), "SB8wH": (None, True, True),
        "SB8wN": (None, "norm", False)}  # added after the first run (diagnostic, not a pre-registered arm)
MAIN_ARM = "SB8w"
BAD = ("jpeg50", "jpeg20", "mp4v", "dark", "combo")
ALL_CONDITIONS = CONDITIONS + tuple(H264_CONDITIONS)
OUT = web.OUTPUT.parent / "subband_pos"


def sb_window(rgb, fps, low, high, weight=True, hann=False):
    """Sub-band POS on one window. rgb: (N, 3) in R, G, B order. Returns a zero-mean, unit-std pulse."""

    n = len(rgb)
    c = rgb / rgb.mean(axis=0) - 1.0                         # one constant per channel per window
    if hann:
        c = c * np.hanning(n)[:, None]
    f = np.fft.fft(c, axis=0)
    freqs = np.arange(n) * fps / n
    band = (freqs >= low) & (freqs <= high)                  # positive half only
    r, g, b = f[band, 0], f[band, 1], f[band, 2]
    s1 = g - b
    s2 = g + b - 2 * r
    z = s1 + np.abs(s1) / (np.abs(s2) + EPS) * s2            # one alpha per bin
    if weight == "norm":                                    # |Z| over total colour energy (cannot approach 0)
        z = z * np.abs(z) / (np.sqrt(np.abs(r) ** 2 + np.abs(g) ** 2 + np.abs(b) ** 2) + EPS)
    elif weight:
        z = z * np.abs(z) / (np.abs(r + g + b) + EPS)        # damp bins where total brightness moves
    full = np.zeros(n, dtype=complex)
    full[band] = z
    p = np.real(np.fft.ifft(full))
    p = p - p.mean()
    sd = p.std()
    return p / sd if sd > EPS else p


def sb_pos(rgb, fps, low, high, window_s=None, weight=True, hann=False):
    """Whole window once (window_s None) or sliding sub-windows with overlap-add, like POS."""

    if window_s is None:
        return sb_window(rgb, fps, low, high, weight, hann)
    w = int(round(window_s * fps))
    out = np.zeros(len(rgb))
    for s in range(len(rgb) - w + 1):
        out[s:s + w] += sb_window(rgb[s:s + w], fps, low, high, weight, hann)
    return out


def pulse_for(arm, rgb, config):
    if ARMS[arm] is None:
        return core.calculate_pos(rgb, FPS, config.pos_window_seconds, config.pos_epsilon)
    window_s, weight, hann = ARMS[arm]
    return sb_pos(rgb, FPS, config.forehead_low_hz, config.forehead_high_hz, window_s, weight, hann)


def estimate(arm, grid, rgb, config):
    """(bpm, snr_db) with the same band-pass, read-out and SNR as LiveEstimator."""

    low, high = config.forehead_low_hz, config.forehead_high_hz
    filtered = core.process_pulse(pulse_for(arm, rgb, config), FPS, "pos", config).filtered
    bpm = read_bpm(grid, filtered, FPS, low, high)
    x = filtered - filtered.mean()
    f = np.fft.rfftfreq(x.size, 1.0 / FPS)
    snr, _ = live.self_snr_db(f, np.abs(np.fft.rfft(x)) ** 2, low, high, peak_hz=bpm / 60)
    return bpm, snr


# ---------------------------------------------------------------- synthetic self-check
def _rgb_from(s1, s2, lum=0.0):
    """RGB change with given S1/S2 projections plus an equal-in-all-channels part."""

    return np.stack([-s2 / 3 + lum, s1 / 2 + s2 / 6 + lum, -s1 / 2 + s2 / 6 + lum], axis=1)


def synthetic() -> bool:
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    t = np.arange(int(WINDOW_S * FPS)) / FPS
    base = np.array([180.0, 140.0, 120.0])
    pulse = _rgb_from(.24 * np.sin(2 * np.pi * 1.25 * t), .64 * np.sin(2 * np.pi * 1.25 * t))   # 75 BPM
    # two noises at different frequencies, pointing different ways in the S1/S2 plane, both larger than the pulse
    n1 = _rgb_from(1.0 * np.sin(2 * np.pi * 0.7 * t), -2.0 * np.sin(2 * np.pi * 0.7 * t))
    n2 = _rgb_from(1.0 * np.sin(2 * np.pi * 2.5 * t + 1), -0.4 * np.sin(2 * np.pi * 2.5 * t + 1))
    drift = 0.03 * (t / t[-1])[:, None]                                                     # light +3 % over 8 s
    cases = {
        "clean": base * (1 + 1e-3 * pulse),
        "two noises": base * (1 + 1e-3 * (pulse + 1.5 * n1 + 1.5 * n2)),
        "light drift": base * (1 + 1e-3 * pulse + drift),
    }
    ok = True
    for name, rgb in cases.items():
        res = {a: estimate(a, t, rgb, config)[0] for a in ARMS}
        print(f"{name:12s} " + " ".join(f"{a} {v:5.1f}" for a, v in res.items()))
        if name == "two noises":
            ok &= abs(res[MAIN_ARM] - 75) <= 1
            print(f"{'':12s} POS {'wrong' if abs(res['POS'] - 75) > 5 else 'right'} (expected wrong)")
        else:
            ok &= all(abs(v - 75) <= 1 for v in res.values())
    print("synthetic check", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------- dev run
def main(conditions) -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    rows, cost = [], {a: 0.0 for a in ARMS}
    for n in SUBJECTS:
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        for cond in conditions:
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
    part = OUT / "parts" / "_".join(conditions)
    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part.with_suffix(".csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # total seconds per arm and the reading count, so parts can be merged
    part.with_suffix(".cost").write_text(" ".join([f"rows={len(rows)}"] + [f"{a}={cost[a]:.6f}" for a in ARMS]))


def run_parallel(conditions) -> None:
    """One process per condition (the machine has many cores); each writes its own part."""

    import subprocess
    procs = [subprocess.Popen([sys.executable, __file__, "--no-report", "--conditions", c], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for c in conditions]
    for c, p in zip(conditions, procs):
        _, err = p.communicate()
        if p.returncode:
            raise RuntimeError(f"{c} failed:\n{err.decode(errors='replace')[-2000:]}")
        print(f"{c} done", flush=True)


# ---------------------------------------------------------------- report from the part files
def report() -> None:
    rows, total, count = [], {a: 0.0 for a in ARMS}, 0
    for part in sorted((OUT / "parts").glob("*.csv")):
        rows += list(csv.DictReader(open(part, encoding="utf-8")))
        info = dict(x.split("=") for x in part.with_suffix(".cost").read_text().split())
        count += int(info["rows"])
        for a in ARMS:
            total[a] += float(info[a])
    for r in rows:
        for k in r:
            if k not in ("condition",):
                r[k] = float(r[k])
    # time per reading in ms (parallel processes share the CPU, so compare arms with each other, not across runs)
    cost = {a: 1000 * total[a] / count for a in ARMS}
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    conds = [c for c in ALL_CONDITIONS if any(r["condition"] == c for r in rows)]
    by = {c: [r for r in rows if r["condition"] == c] for c in conds}

    def w5(sel, a, tol=5.0):
        e = np.array([abs(r[a] - r["ppg_bpm"]) for r in sel])
        return 100 * np.mean(e <= tol) if e.size else float("nan")

    clean_pos = w5(by["clean"], "POS")
    damaged = [c for c in H264_CONDITIONS if c in by and w5(by[c], "POS") < clean_pos - 2]
    groups = {"bad": [r for r in rows if r["condition"] in BAD],
              "h264dmg": [r for r in rows if r["condition"] in damaged]}
    print("H.264 damaged (POS > 2 points below clean):", damaged)
    print("\n+/-5 raw  " + " ".join(f"{c.replace('h264_', ''):>7s}" for c in conds) + "      bad  h264dmg   MAEall")
    res = {}
    for a in ARMS:
        res[a] = {c: w5(by[c], a) for c in conds}
        res[a] |= {g: w5(sel, a) for g, sel in groups.items()}
        mae = np.mean([abs(r[a] - r["ppg_bpm"]) for r in rows])
        print(f"{a:7s} " + " ".join(f"{res[a][c]:7.1f}" for c in conds)
              + f"  {res[a]['bad']:7.1f}  {res[a]['h264dmg']:7.1f}  {mae:7.2f}")
    print("\nquality light (all conditions): +/-5 among good / fair / poor, and share poor")
    quality = {}
    for a in ARMS:
        snr = np.array([r[a + "_snr"] for r in rows])
        ok = np.array([abs(r[a] - r["ppg_bpm"]) <= 5 for r in rows])
        g, p = snr >= 0, snr < -2
        f = ~g & ~p
        quality[a] = (100 * ok[g].mean(), 100 * ok[p].mean() if p.any() else float("nan"))
        print(f"{a:7s} good {quality[a][0]:5.1f}  fair {100 * ok[f].mean():5.1f}  poor {quality[a][1]:5.1f}"
              f"  (poor {100 * p.mean():4.1f}% of readings)")
    for c in ("clean", "jpeg20", "h264_crf28", "dark"):
        if c in by:
            print(f"\nper subject {c} ({'/'.join(ARMS)}): " + " | ".join(
                f"s{int(n)} " + "/".join(f"{w5([r for r in by[c] if r['subject'] == n], a):.0f}" for a in ARMS)
                for n in SUBJECTS))
    print("\ntime per reading (ms): " + " ".join(f"{a} {float(v):.1f}" for a, v in cost.items()))
    p = res["POS"]
    print()
    for a in list(ARMS)[1:]:
        per = lambda arm, n: w5([r for r in by["clean"] if r["subject"] == n], arm)  # noqa: E731
        drops = [n for n in SUBJECTS if per(a, n) < per("POS", n) - 2 - 1e-9]
        gain_bad = res[a]["bad"] - p["bad"]
        gain_h = res[a]["h264dmg"] - p["h264dmg"] if damaged else float("nan")
        rule2 = ((gain_bad >= 3 - 1e-9 and (not damaged or gain_h >= -1 - 1e-9))
                 or (damaged and gain_h >= 3 - 1e-9 and gain_bad >= -1 - 1e-9))
        checks = {
            "1 clean": res[a]["clean"] >= p["clean"] - 0.5 - 1e-9 and not drops,
            f"2 gain bad {gain_bad:+.1f} / h264 {gain_h:+.1f}": rule2,
            "3 shake/lowres": all(res[a][c] >= p[c] - 1 - 1e-9 for c in ("shake", "lowres")),
            "4 time": float(cost[a]) <= 2 * float(cost["POS"]),
            "5 quality": quality[a][0] >= 95 and quality[a][1] < 60,
        }
        core_ok = all(list(checks.values())[:4])
        verdict = "PASS" if core_ok and checks["5 quality"] else ("conditional" if core_ok else "fail")
        print(f"{a}: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in checks.items())
              + f" -> {verdict}; clean drops {drops}")




if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--report", action="store_true", help="only print the report from the part files")
    ap.add_argument("--parallel", action="store_true", help="one process per condition, then report")
    ap.add_argument("--no-report", action="store_true", help="used by --parallel children")
    ap.add_argument("--conditions", nargs="*", default=list(ALL_CONDITIONS))
    args = ap.parse_args()
    if args.report:
        report()
        sys.exit(0)
    if args.synthetic:
        sys.exit(0 if synthetic() else 1)
    if args.parallel:
        run_parallel(args.conditions)
    else:
        main(args.conditions)
    if args.no_report:
        sys.exit(0)
    report()
