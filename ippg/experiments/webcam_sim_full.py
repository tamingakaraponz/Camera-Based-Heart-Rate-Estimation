"""Score the degraded-video frames from webcam_sim_extract.py: breakage, B2 on/off, quality light.

    py ippg/experiments/webcam_sim_full.py < /dev/null
Criteria: docs/plans/webcam_sim_full_criteria.md. Outputs: outputs/webcam_sim_full/
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from webcam_sim_cheap import replay, WINDOW_S  # noqa: E402
from webcam_sim_extract import CONDITIONS, FORBIDDEN, OUT, SUBJECTS  # noqa: E402


def w5(sel):
    e = np.array([r["error"] for r in sel])
    return (100 * np.mean(e <= 5)) if e.size else float("nan")


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    rows = []
    for n in SUBJECTS:
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        for cond in CONDITIONS:
            path = OUT / "frames" / f"s{n}_{cond}.npz"
            if not path.exists():
                print(f"missing {path.name}", flush=True)
                continue
            d = np.load(path)
            for tracking in (False, True):
                for r in replay(d["time_s"], d["rgb"], d["status"], tracking):
                    hz = window_reference_hz(ref, r.time_s - WINDOW_S, r.time_s)
                    if hz is None:
                        continue
                    rows.append({"subject": n, "condition": cond, "tracking": int(tracking), "time_s": r.time_s,
                                 "bpm": r.bpm, "ppg_bpm": 60 * hz, "error": abs(r.bpm - 60 * hz),
                                 "snr_db": r.snr_db, "quality": r.quality})
        print(f"s{n} scored", flush=True)
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n_clean = sum(r["condition"] == "clean" and not r["tracking"] for r in rows)
    summary = []
    for cond in CONDITIONS:
        off = [r for r in rows if r["condition"] == cond and not r["tracking"]]
        on = [r for r in rows if r["condition"] == cond and r["tracking"]]
        if not off:
            continue
        shown = [r for r in off if r["quality"] != "poor"]
        per = {n: w5([r for r in off if r["subject"] == n]) for n in SUBJECTS}
        s = {"condition": cond, "n": len(off), "coverage_vs_clean": 100 * len(off) / n_clean,
             "w5_off": w5(off), "w5_on": w5(on), "mae_off": np.mean([r["error"] for r in off]),
             "w5_shown": w5(shown), "shown_pct": 100 * len(shown) / len(off),
             "worst_subject": min(per, key=lambda k: np.nan_to_num(per[k], nan=999)),
             **{f"w5_q_{q}": w5([r for r in off if r["quality"] == q]) for q in ("good", "fair", "poor")},
             **{f"n_q_{q}": sum(r["quality"] == q for r in off) for q in ("good", "fair", "poor")},
             **{f"s{n}": v for n, v in per.items()}}
        summary.append(s)
        print(f"{cond:7s} n={s['n']} cov={s['coverage_vs_clean']:.0f}% off={s['w5_off']:.1f} "
              f"on={s['w5_on']:.1f} (B2 {s['w5_on'] - s['w5_off']:+.1f}) mae={s['mae_off']:.2f} | "
              f"shown={s['w5_shown']:.1f} ({s['shown_pct']:.0f}%) | good {s['w5_q_good']:.0f}({s['n_q_good']}) "
              f"fair {s['w5_q_fair']:.0f}({s['n_q_fair']}) poor {s['w5_q_poor']:.0f}({s['n_q_poor']})", flush=True)
        print("   " + " ".join(f"s{n}={s[f's{n}']:.0f}" for n in SUBJECTS), flush=True)
    off_all = [r for r in rows if not r["tracking"]]
    print("pooled quality: " + " ".join(f"{q}={w5([r for r in off_all if r['quality'] == q]):.1f}"
                                        for q in ("good", "fair", "poor")), flush=True)
    for thr in (-6, -4, -3, -2, -1, 0, 1, 2):
        sel = [r for r in off_all if r["snr_db"] is not None and r["snr_db"] >= thr]
        print(f"  hide below {thr:+d} dB: shown {100 * len(sel) / len(off_all):.0f}%  w5 {w5(sel):.1f}", flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
