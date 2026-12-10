"""Why are some dev subjects weak? Per-reading HR change, motion proxy and lighting drift (rules in
docs/plans/b1_dev11_criteria.md).  Reads outputs/b1_dev11/readings.csv (B1, pad 8 only).

    py ippg/experiments/b1_dev11_diagnose.py
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference  # noqa: E402

OUT = web.OUTPUT.parent / "b1_dev11"


def beat_hr(ref) -> tuple[np.ndarray, np.ndarray]:
    """Instantaneous HR (BPM) at each PPG beat, 3-beat median to drop single bad peaks."""
    peaks, _ = find_peaks(ref.filtered, distance=int(0.33 * ref.fs), prominence=0.3 * np.std(ref.filtered))
    t = ref.time[peaks]
    hr = 60.0 / np.diff(t)
    hr = np.array([np.median(hr[max(0, i - 1):i + 2]) for i in range(hr.size)])
    return t[1:], hr


def features(frames: dict, beats: tuple, t_end: float, window_s: float) -> dict:
    t0 = t_end - window_s
    bt, bh = beats
    inside = (bt >= t0) & (bt <= t_end)
    hr_range = float(np.ptp(bh[inside])) if inside.sum() >= 2 else np.nan
    sel = (frames["time_s"] > t0) & (frames["time_s"] <= t_end)
    rgb = frames["rgb"][sel]
    ok = ~np.any(np.isnan(rgb), axis=1)
    lost = 1 - ok.mean() if ok.size else 1.0
    rgb = rgb[ok]
    if len(rgb) < 30:
        return {"hr_range": hr_range, "motion": np.nan, "light": np.nan, "lost": lost}
    bright = rgb.sum(axis=1)
    motion = float(np.median(np.abs(np.diff(rgb, axis=0)).sum(axis=1)) / bright.mean() * 100)
    light = float(abs(bright[-30:].mean() - bright[:30].mean()) / bright.mean() * 100)
    return {"hr_range": hr_range, "motion": motion, "light": light, "lost": float(lost)}


def main() -> None:
    rows = [r for r in csv.DictReader(open(OUT / "readings.csv", encoding="utf-8")) if r["pad"] == "8"]
    subjects = sorted({int(r["subject"]) for r in rows})
    out = []
    for n in subjects:
        frames = web.extract_frames(n, core.IPPGConfig(show_preview=False, max_duration_seconds=None))
        beats = beat_hr(load_reference(web.subject_folder(n) / "ground_truth.txt"))
        for r in rows:
            if int(r["subject"]) == n:
                w = float(r["window_s"])
                out.append({"subject": n, "window_s": w, "time_s": float(r["time_s"]), "error": float(r["error"]),
                            "ppg_bpm": float(r["ppg_bpm"]), **features(frames, beats, float(r["time_s"]), w)})
    with open(OUT / "diagnose.csv", "w", newline="", encoding="utf-8") as h:
        wr = csv.DictWriter(h, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    keys = ("hr_range", "motion", "light", "lost")
    for w in (8.0, 10.0):
        print(f"\n== window {w:.0f} s (B1) ==")
        print("subj  w5%   meanHR  " + "  ".join(f"{k:>9}" for k in keys) + "   bad-in-topQ (hr/motion/light)")
        for n in subjects:
            d = [o for o in out if o["subject"] == n and o["window_s"] == w]
            err = np.array([o["error"] for o in d])
            bad = err > 5
            med = [np.nanmedian([o[k] for o in d]) for k in keys]
            share = []
            for k in ("hr_range", "motion", "light"):
                v = np.array([o[k] for o in d])
                q = np.nanpercentile(v, 75)
                share.append(100 * np.mean(v[bad] > q) if bad.any() else np.nan)
            print(f"s{n:<3} {100 * np.mean(~bad):5.1f}  {np.mean([o['ppg_bpm'] for o in d]):6.1f}  "
                  + "  ".join(f"{m:9.3f}" for m in med)
                  + f"   {bad.sum():3d} bad: " + "/".join(f"{s:.0f}%" for s in share))


if __name__ == "__main__":
    main()
