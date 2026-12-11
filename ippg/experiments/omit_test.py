"""OMIT (Álvarez Casado & Bordallo López, Face2PPG, arXiv 2202.04101) in place of the POS step.

    py ippg/experiments/omit_test.py --synthetic < /dev/null
    py ippg/experiments/omit_test.py --parallel < /dev/null      # dev 11 x all conditions, one process each
Criteria: docs/plans/omit_criteria.md. OMIT follows pyVHR's cpu_OMIT (phuselab/pyVHR, BVP/methods.py):
raw RGB window X (3 x frames), Q = qr(X), s = Q[:, 0] (= first frame's colour direction), P = I - s sᵀ,
pulse = (P X)[green]. No normalisation, no parameters.
Outputs: outputs/omit_test/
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
EPS = 1e-12
# OMIT = as in pyVHR (direction from frame 0) on the whole 8 s window; OMITm = same with the window's mean colour
# as the removed direction (pre-registered variant: less dependent on one frame).
ARMS = {"POS": None, "OMIT": "first", "OMITm": "mean"}
MAIN_ARM = "OMIT"
BAD = ("jpeg50", "jpeg20", "mp4v", "dark", "combo")
ALL_CONDITIONS = CONDITIONS + tuple(H264_CONDITIONS)
OUT = web.OUTPUT.parent / "omit_test"


def omit(rgb, direction="first"):
    """rgb: (N, 3). Remove one colour direction from the raw RGB and return the green row."""

    x = np.asarray(rgb, dtype=float).T
    if direction == "first":
        q, _ = np.linalg.qr(x)
        s = q[:, 0]
    else:
        s = x.mean(axis=1)
        s = s / (np.linalg.norm(s) + EPS)
    y = (np.eye(3) - np.outer(s, s)) @ x
    return y[1]


def pulse_for(arm, rgb, config):
    if ARMS[arm] is None:
        return core.calculate_pos(rgb, FPS, config.pos_window_seconds, config.pos_epsilon)
    return omit(rgb, ARMS[arm])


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
def synthetic() -> bool:
    """Pulse (blood colour) + slow brightness change along the skin colour: OMIT removes the skin-colour direction."""

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    t = np.arange(int(WINDOW_S * FPS)) / FPS
    base = np.array([180.0, 140.0, 120.0])
    pulse = np.outer(np.sin(2 * np.pi * 1.25 * t), [0.35, 0.79, 0.51]) * 0.3      # 75 BPM, ~0.3 grey levels
    light = base * (0.05 * np.sin(2 * np.pi * 0.9 * t))[:, None]                    # 54 BPM brightness flicker
    cases = {"clean": base + pulse, "brightness flicker": base + pulse + light}
    ok = True
    for name, rgb in cases.items():
        res = {a: estimate(a, t, rgb, config)[0] for a in ARMS}
        print(f"{name:20s} " + " ".join(f"{a} {v:5.1f}" for a, v in res.items()))
        ok &= all(abs(v - 75) <= 1 for v in res.values())
    # pyVHR equivalence: Q[:, 0] is the first frame's colour direction (up to sign)
    x = (base + pulse).T
    q, _ = np.linalg.qr(x)
    ok &= abs(abs(q[:, 0] @ (x[:, 0] / np.linalg.norm(x[:, 0]))) - 1) < 1e-9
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
    # "uploaded-file mode": OMIT only for compressed uploads (decided once per file, not per window)
    files = [r for r in rows if r["condition"] in ("h264_crf18", "h264_crf23", "h264_crf28")]
    print()
    for a in list(ARMS)[1:]:
        shown = lambda arm: [r for r in files if r[arm + "_snr"] >= live.FAIR_SNR_DB]  # noqa: E731
        gain = w5(files, a) - w5(files, "POS")
        s_a, s_p = w5(shown(a), a), w5(shown("POS"), "POS")
        ok = gain >= 5 - 1e-9 and s_a >= s_p - 2 - 1e-9
        print(f"file mode {a}: H.264 CRF18-28 raw {w5(files, a):.1f} vs POS {w5(files, 'POS'):.1f} ({gain:+.1f}); "
              f"shown {s_a:.1f} ({100 * len(shown(a)) / len(files):.0f}% shown) vs POS {s_p:.1f} "
              f"({100 * len(shown('POS')) / len(files):.0f}%) -> {'PASS' if ok else 'fail'}")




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
