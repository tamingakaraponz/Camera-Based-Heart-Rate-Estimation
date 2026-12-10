"""B1 (pad 8) vs baseline (pad 1) at 8 s and 10 s on the 11 dev subjects. Criteria: docs/plans/b1_dev11_criteria.md

    py ippg/experiments/b1_dev11.py           # builds missing RGB caches, then scores
Scores against the contact PPG waveform only.  Outputs: outputs/b1_dev11/
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import web_reference as web  # noqa: E402
from b1_live_check import replay  # noqa: E402
from skin_select.reference import load_reference  # noqa: E402

SUBJECTS = (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24)
FORBIDDEN = {3, 9, 10, 11, 4, 17, 20, 23, 25}
WINDOWS = (8.0, 10.0)
OUT = web.OUTPUT.parent / "b1_dev11"


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {}
    for n in SUBJECTS:
        frames[n] = web.extract_frames(n, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
        print(f"s{n}: {len(frames[n]['time_s'])} frames", flush=True)
    refs = {n: load_reference(web.subject_folder(n) / "ground_truth.txt") for n in SUBJECTS}
    summary, all_rows = [], []
    for window_s in WINDOWS:
        for pad in (1, 8):
            rows = []
            for n in SUBJECTS:
                readings, _ = replay(frames[n], window_s, pad)
                rows += [{"subject": n, "window_s": window_s, "pad": pad, **r}
                         for r in web.score(readings, refs[n], window_s)]
            all_rows += rows
            err = np.array([r["error"] for r in rows])
            per = {n: 100 * np.mean([r["error"] <= 5 for r in rows if r["subject"] == n]) for n in SUBJECTS}
            summary.append({"window_s": window_s, "pad": pad, "n": err.size,
                            "within5": 100 * np.mean(err <= 5), "within3": 100 * np.mean(err <= 3),
                            "mae": err.mean(), "median_subject_w5": float(np.median(list(per.values()))),
                            "worst_subject_w5": min(per.values()), "below90": sum(v < 90 for v in per.values()),
                            **{f"w5_s{n}": v for n, v in per.items()}})
            s = summary[-1]
            print(f"w{window_s:.0f} pad{pad}: n={s['n']} w5={s['within5']:.1f} w3={s['within3']:.1f} "
                  f"mae={s['mae']:.2f} worst={s['worst_subject_w5']:.1f} below90={s['below90']}", flush=True)
            print("   " + " ".join(f"s{n}={v:.1f}" for n, v in per.items()), flush=True)
    for name, data in (("summary.csv", summary), ("readings.csv", all_rows)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
