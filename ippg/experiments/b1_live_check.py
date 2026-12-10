"""B1 now inside LiveEstimator: dev accuracy, and the per-frame streams for the JS parity check.

    py ippg/experiments/b1_live_check.py            # accuracy + export
    node ippg/web_tools/b1_parity.mjs               # JS replays the same streams
    py ippg/experiments/b1_live_check.py --compare  # JS vs Python, reading by reading

Web settings (fixed 30 FPS, no DWT), windows 10 s (the chosen setting) and 8 s (the window of
the B1 quick check, 96.5% within 5 BPM).  pad_factor 1 is run too as the before-B1 baseline.
Scored against the contact PPG only.  Development subjects 5 8 12 13 14 15 only.
Outputs: outputs/b1_live/
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference  # noqa: E402

SUBJECTS = (5, 8, 12, 13, 14, 15)
WINDOWS = (10.0, 8.0)
OUT = web.OUTPUT.parent / "b1_live"


def replay(frames: dict, window_s: float, pad_factor: int) -> tuple[list, float]:
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(config, window_s=window_s, fixed_fps=web.WEB_FPS, pad_factor=pad_factor)
    readings, update_s = [], []
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        start = time.perf_counter()
        r = est.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if r is not None:
            update_s.append(time.perf_counter() - start)
            readings.append(r)
    return readings, float(np.median(update_s)) * 1000


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for n in SUBJECTS:
        frames = web.extract_frames(n, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
        stream = [[float(t), None if np.any(np.isnan(v)) else [float(x) for x in v]]
                  for t, v in zip(frames["time_s"], frames["rgb"])]
        (OUT / f"frames_s{n}.json").write_text(json.dumps(stream), encoding="utf-8")
    for window_s in WINDOWS:
        for pad in (1, 8):
            rows, ms = [], []
            for n in SUBJECTS:
                frames = web.extract_frames(n, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
                readings, update_ms = replay(frames, window_s, pad)
                ms.append(update_ms)
                reference = load_reference(web.subject_folder(n) / "ground_truth.txt")
                rows += [{"subject": n, **row} for row in web.score(readings, reference, window_s)]
                if pad == 8:
                    with open(OUT / f"python_s{n}_w{int(window_s)}.csv", "w", newline="", encoding="utf-8") as h:
                        w = csv.writer(h)
                        w.writerow(["time_s", "status", "bpm", "display_bpm"])
                        w.writerows([[r.time_s, r.status, r.bpm, r.display_bpm] for r in readings])
            err = np.array([r["error"] for r in rows])
            per = {f"within5_s{n}": 100 * np.mean([r["error"] <= 5 for r in rows if r["subject"] == n]) for n in SUBJECTS}
            summary.append({"window_s": window_s, "pad_factor": pad, "n": err.size,
                            "within5": 100 * np.mean(err <= 5), "within3": 100 * np.mean(err <= 3),
                            "mae": err.mean(), "median_update_ms": float(np.median(ms)), **per})
            s = summary[-1]
            print(f"w{window_s:.0f} pad{pad}: n={s['n']} within5={s['within5']:.1f} within3={s['within3']:.1f} "
                  f"mae={s['mae']:.2f} update={s['median_update_ms']:.2f} ms", flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


def compare() -> None:
    worst, total, mismatched_status = 0.0, 0, 0
    for window_s in WINDOWS:
        for n in SUBJECTS:
            py = list(csv.DictReader(open(OUT / f"python_s{n}_w{int(window_s)}.csv", encoding="utf-8")))
            js = json.loads((OUT / f"js_s{n}_w{int(window_s)}.json").read_text(encoding="utf-8"))
            assert len(py) == len(js), (n, window_s, len(py), len(js))
            diffs = []
            for p, j in zip(py, js):
                assert abs(float(p["time_s"]) - j["timeS"]) < 1e-9
                if p["status"] != j["status"]:
                    mismatched_status += 1
                    continue
                if p["status"] == "estimated":
                    diffs.append(max(abs(float(p["bpm"]) - j["bpm"]), abs(float(p["display_bpm"]) - j["displayBpm"])))
            total += len(diffs)
            worst = max(worst, max(diffs, default=0.0))
            print(f"w{window_s:.0f} s{n}: {len(diffs)} readings, max |JS-Python| {max(diffs, default=0):.2e} BPM")
    print(f"ALL: {total} readings, status mismatches {mismatched_status}, worst {worst:.2e} BPM "
          f"-> {'PASS' if worst <= 0.1 and mismatched_status == 0 else 'FAIL'} (limit 0.1)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    compare() if parser.parse_args().compare else run()
