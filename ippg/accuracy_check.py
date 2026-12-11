"""Standard accuracy check on the dev subjects (contact PPG waveform reference only).

    python ippg/accuracy_check.py                    # 11 dev subjects, current live settings
    python ippg/accuracy_check.py --quick            # Subjects 5 and 14 only (~30 s)
    python ippg/accuracy_check.py --window 10 --pad 1 --tracking --csv out.csv

Replays the cached per-frame RGB (outputs/web_prep/frames, built from the videos on first use)
through LiveEstimator with the web settings (30 FPS grid, no DWT) and scores every reading against
the PPG of the same window. Reports three views of the same readings:
  raw      - the estimator's BPM (what all earlier reports scored)
  display  - the EMA-smoothed BPM the screen shows (only readings actually on screen; with
             hide-poor on, "poor" readings show "--" and are left out)
  shown    - raw BPM of readings whose quality light is not "poor", with the share kept
Held-out and excluded subjects (3, 4, 9, 10, 11, 17, 20, 23, 25) are refused.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402

DEV_SUBJECTS = (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24)
QUICK_SUBJECTS = (5, 14)
FORBIDDEN = frozenset({3, 4, 9, 10, 11, 17, 20, 23, 25})


def replay_subject(subject: int, window_s: float, pad: int, tracking: bool, alpha: float,
                   hide_poor: bool = live.HIDE_POOR) -> list[dict]:
    """Score one subject; one row per estimated reading that has a usable PPG window."""

    if subject in FORBIDDEN:
        raise ValueError(f"Subject {subject} is held-out or excluded")
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    frames = web.extract_frames(subject, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
    ref = load_reference(web.subject_folder(subject) / "ground_truth.txt")
    est = live.LiveEstimator(config, window_s=window_s, fixed_fps=web.WEB_FPS, pad_factor=pad,
                             tracking=tracking, display_alpha=alpha, hide_poor=hide_poor)
    rows = []
    for t, status, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        r = est.push(float(t), None if np.any(np.isnan(rgb)) else rgb, str(status))
        if r is None or r.status != "estimated":
            continue
        hz = window_reference_hz(ref, r.time_s - window_s, r.time_s)
        if hz is None:
            continue
        ppg = 60 * hz
        rows.append({"subject": subject, "time_s": r.time_s, "ppg_bpm": ppg, "bpm": r.bpm,
                     "display_bpm": r.display_bpm, "error": abs(r.bpm - ppg),
                     "display_error": None if r.display_bpm is None else abs(r.display_bpm - ppg),
                     "snr_db": r.snr_db, "quality": r.quality, "hidden": r.hidden})
    return rows


def summarise(rows: list[dict], key: str = "error") -> dict:
    e = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
    if e.size == 0:
        return {"n": 0, "within5": float("nan"), "within3": float("nan"), "mae": float("nan")}
    return {"n": int(e.size), "within5": float(100 * np.mean(e <= 5)),
            "within3": float(100 * np.mean(e <= 3)), "mae": float(e.mean())}


def report(rows: list[dict], subjects) -> dict:
    shown = [r for r in rows if r["quality"] != "poor"]
    out = {"raw": summarise(rows), "display": summarise(rows, "display_error"), "shown": summarise(shown),
           "shown_pct": 100 * len(shown) / max(len(rows), 1),
           "per_subject": {n: summarise([r for r in rows if r["subject"] == n]) for n in subjects}}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="Subjects 5 and 14 only")
    p.add_argument("--subjects", type=int, nargs="*", default=None)
    p.add_argument("--window", type=float, default=live.WINDOW_SECONDS)
    p.add_argument("--pad", type=int, default=live.PAD_FACTOR, help="B1 zero-padding (1 = off)")
    p.add_argument("--tracking", action=argparse.BooleanOptionalAction, default=getattr(live, "TRACKING", False),
                   help="B2 peak tracker")
    p.add_argument("--alpha", type=float, default=live.DISPLAY_EMA_ALPHA, help="display EMA (1 = off)")
    p.add_argument("--hide-poor", action=argparse.BooleanOptionalAction, default=live.HIDE_POOR,
                   help="screen hides the number while quality is poor")
    p.add_argument("--csv", type=Path, default=None, help="write one row per reading")
    a = p.parse_args()
    subjects = tuple(a.subjects) if a.subjects else (QUICK_SUBJECTS if a.quick else DEV_SUBJECTS)
    bad = FORBIDDEN & set(subjects)
    if bad:
        p.error(f"held-out / excluded subjects refused: {sorted(bad)}")
    rows = []
    for n in subjects:
        rows += replay_subject(n, a.window, a.pad, a.tracking, a.alpha, a.hide_poor)
    r = report(rows, subjects)
    print(f"settings: window {a.window:g} s, pad {a.pad}, tracking {'on' if a.tracking else 'off'}, "
          f"EMA {a.alpha:g}, hide poor {'on' if a.hide_poor else 'off'}, subjects {' '.join(map(str, subjects))}")
    for view in ("raw", "display", "shown"):
        s = r[view]
        extra = f"  (kept {r['shown_pct']:.0f}% of readings)" if view == "shown" else ""
        print(f"{view:8s} n={s['n']:4d}  within5 {s['within5']:5.1f}%  within3 {s['within3']:5.1f}%  "
              f"MAE {s['mae']:.2f}{extra}")
    print("per subject within5 (raw): " + "  ".join(
        f"S{n} {s['within5']:.1f}" for n, s in r["per_subject"].items()))
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
