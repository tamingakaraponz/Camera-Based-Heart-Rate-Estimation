"""Held-out v2 (Subjects 4, 17, 20, 23, 25): the ONE run of the frozen method on people never used before.

    py ippg/experiments/heldout_v2.py --extract < /dev/null   # build per-frame RGB (clean + H.264 copies)
    py ippg/experiments/heldout_v2.py --score < /dev/null     # score ONCE; refuses if a result already exists

Frozen method: docs/FINAL_METHOD.md · criteria (written before running): docs/plans/heldout_v2_criteria.md
Clean video uses the same path as ippg/accuracy_check.py (web_prep RGB cache -> LiveEstimator with the live
settings). H.264 copies use webcam_sim_extract.extract (same skin pipeline) and the same LiveEstimator.
Set IPPG_ROOT to the repo's ippg folder if this file is run from outside the repo.
Outputs: outputs/heldout_v2/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
IPPG = Path(os.environ.get("IPPG_ROOT", HERE.parent)).resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(IPPG))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402

HELDOUT_V2 = (4, 17, 20, 23, 25)
NEVER = {3, 9, 10, 11}                      # excluded / old held-out: never touched here
CONDITIONS = ("clean", "h264_crf18", "h264_crf23", "h264_crf28")
OUT = web.OUTPUT.parent / "heldout_v2"
RESULT = OUT / "RESULT.json"
DEV = {"clean": 97.4, "h264_crf18": 69.7, "h264_crf23": 56.7, "h264_crf28": 12.7}   # dev 11, raw +/-5


# ---------------------------------------------------------------- frames
def frames_for(subject: int, condition: str) -> dict:
    assert subject in HELDOUT_V2 and subject not in NEVER
    if condition == "clean":
        return dict(web.extract_frames(subject, core.IPPGConfig(show_preview=False, max_duration_seconds=None)))
    path = OUT / "frames" / f"s{subject}_{condition}.npz"
    if not path.exists():
        import webcam_sim_extract as wse
        wse.OUT = OUT                       # keep held-out frames apart from the dev ones
        wse.extract(subject, condition, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
    return dict(np.load(path))


def extract_all(jobs: int) -> None:
    todo = [(n, c) for n in HELDOUT_V2 for c in CONDITIONS]
    running = []
    while todo or running:
        while todo and len(running) < jobs:
            n, c = todo.pop(0)
            p = subprocess.Popen([sys.executable, __file__, "--one", str(n), c], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ.copy())
            running.append((n, c, p, time.perf_counter()))
        time.sleep(2)
        for item in running[:]:
            n, c, p, t0 = item
            if p.poll() is not None:
                running.remove(item)
                tail = p.stdout.read().decode(errors="replace").strip().splitlines()[-1:]
                print(f"s{n} {c}: {'ok' if p.returncode == 0 else 'FAILED'} {time.perf_counter() - t0:.0f} s {tail}",
                      flush=True)


# ---------------------------------------------------------------- scoring (same loop as accuracy_check)
def replay(subject: int, condition: str) -> list[dict]:
    frames = frames_for(subject, condition)
    ref = load_reference(web.subject_folder(subject) / "ground_truth.txt")
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(config, window_s=live.WINDOW_SECONDS, fixed_fps=web.WEB_FPS, pad_factor=live.PAD_FACTOR,
                             tracking=getattr(live, "TRACKING", False), display_alpha=live.DISPLAY_EMA_ALPHA,
                             hide_poor=live.HIDE_POOR)
    rows = []
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        r = est.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if r is None or r.status != "estimated":
            continue
        hz = window_reference_hz(ref, r.time_s - live.WINDOW_SECONDS, r.time_s)
        if hz is None:
            continue
        ppg = 60 * hz
        rows.append({"subject": subject, "condition": condition, "time_s": r.time_s, "ppg_bpm": ppg, "bpm": r.bpm,
                     "display_bpm": r.display_bpm, "error": abs(r.bpm - ppg),
                     "display_error": None if r.display_bpm is None else abs(r.display_bpm - ppg),
                     "snr_db": r.snr_db, "quality": r.quality})
    return rows


def w5(rows, key="error"):
    e = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
    return float(100 * np.mean(e <= 5)) if e.size else float("nan")


def score() -> None:
    if RESULT.exists():
        sys.exit(f"{RESULT} exists: held-out v2 has already been scored once. Not running again.")
    OUT.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps({"status": "started", "time": time.ctime()}))   # lock before any number is seen
    rows = []
    for c in CONDITIONS:
        for n in HELDOUT_V2:
            rows += replay(n, c)
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    res = {}
    for c in CONDITIONS:
        sel = [r for r in rows if r["condition"] == c]
        shown = [r for r in sel if r["display_bpm"] is not None]
        res[c] = {"n": len(sel), "raw_w5": w5(sel), "mae": float(np.mean([r["error"] for r in sel])),
                  "display_w5": w5(shown, "display_error"), "shown_pct": 100 * len(shown) / len(sel),
                  "per_subject": {n: w5([r for r in sel if r["subject"] == n]) for n in HELDOUT_V2},
                  **{f"w5_{q}": w5([r for r in sel if r["quality"] == q]) for q in ("good", "fair", "poor")},
                  **{f"n_{q}": sum(r["quality"] == q for r in sel) for q in ("good", "fair", "poor")}}
    c = res["clean"]
    low = [n for n, v in c["per_subject"].items() if v < 85]
    verdict = {"primary clean raw >= 90": c["raw_w5"] >= 90,
               "S1 display >= 95 and shown >= 70": c["display_w5"] >= 95 and c["shown_pct"] >= 70,
               "S2 at most 1 subject < 85": len(low) <= 1,
               "S3 MAE <= 3": c["mae"] <= 3}
    RESULT.write_text(json.dumps({"status": "done", "time": time.ctime(), "results": res,
                                  "verdict": verdict}, indent=1, default=str))

    print("held-out v2 (S4, 17, 20, 23, 25), frozen method, PPG reference\n")
    print(f"{'condition':11s} {'n':>4s} {'raw+/-5':>8s} {'dev':>6s} {'MAE':>6s} {'display':>8s} {'shown%':>7s}   per subject")
    for k, v in res.items():
        print(f"{k:11s} {v['n']:4d} {v['raw_w5']:8.1f} {DEV[k]:6.1f} {v['mae']:6.2f} {v['display_w5']:8.1f} "
              f"{v['shown_pct']:7.0f}   " + " ".join(f"s{n}={p:.0f}" for n, p in v["per_subject"].items()))
    print("\nquality light (all conditions):", " ".join(
        f"{q} {w5([r for r in rows if r['quality'] == q]):.1f} (n={sum(r['quality'] == q for r in rows)})"
        for q in ("good", "fair", "poor")))
    print("\nverdict:", json.dumps(verdict, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--one", nargs=2, metavar=("SUBJECT", "CONDITION"))
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.one:
        frames_for(int(a.one[0]), a.one[1])
        print("done")
    elif a.extract:
        extract_all(a.jobs)
    elif a.score:
        score()
