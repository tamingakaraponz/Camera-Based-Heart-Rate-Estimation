"""Quality-weighted fusion of forehead / left cheek / right cheek. Criteria: docs/plans/roi_weighting_criteria.md

    py ippg/experiments/roi_weighting.py < /dev/null
Needs outputs/webcam_sim_full/frames/s{n}_{condition}.npz from webcam_sim_extract.py.
Outputs: outputs/roi_weighting/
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
OUT = web.OUTPUT.parent / "roi_weighting"
ARMS = ("R0_base", "R1_snr_pulse", "R2_best_roi", "R3_snr_spectrum", "D_forehead", "D_cheeks")
CANDIDATES = ("R1_snr_pulse", "R2_best_roi", "R3_snr_spectrum")


def stages_by_time(t, rgb, status) -> dict:
    """{reading time: stages} from one LiveEstimator run (only estimated readings)."""

    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=web.WEB_FPS)
    out = {}
    for ti, v, s in zip(t, rgb, status):
        r = est.push(float(ti), None if np.any(np.isnan(v)) else v, str(s))
        if r is not None and r.status == "estimated":
            out[round(r.time_s, 6)] = (r.bpm, est.last_stages)
    return out


def unit(x):
    x = x - x.mean()
    return x / max(np.std(x), 1e-12)


def fuse(base_bpm, rois, low, high) -> dict:
    """rois: list of 3 stages dicts (forehead, left, right) for the same reading."""

    fps = web.WEB_FPS
    t = rois[0]["time_seconds"]
    snr_db = np.array([live.self_snr_db(s["frequencies_hz"], s["power"], low, high)[0] for s in rois])
    lin = 10 ** (np.nan_to_num(snr_db, nan=-30) / 10)
    sig = [unit(s["filtered"]) for s in rois]
    r1 = np.sum([w * x for w, x in zip(lin, sig)], axis=0)
    out = {"R0_base": base_bpm,
           "R1_snr_pulse": read_bpm(t, r1, fps, low, high),
           "R2_best_roi": read_bpm(t, sig[int(np.argmax(lin))], fps, low, high),
           "D_forehead": read_bpm(t, sig[0], fps, low, high),
           "D_cheeks": read_bpm(t, sig[1] + sig[2], fps, low, high)}
    f = rois[0]["frequencies_hz"]
    band = (f >= low) & (f <= high)
    spec = np.zeros(band.sum())
    for w, s in zip(lin, rois):
        p = s["power"][band]
        spec += w * p / max(p.sum(), 1e-12)
    peak = float(f[band][np.argmax(spec)])
    out["R3_snr_spectrum"] = 60 * live.refine_peak_zeropad(t, r1, fps, f, peak, low, high)
    out.update({f"snr_{k}": v for k, v in zip(("fh", "lc", "rc"), snr_db)})
    return out


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = core.IPPGConfig(show_preview=False, max_duration_seconds=None)
    low, high = cfg.forehead_low_hz, cfg.forehead_high_hz
    rows = []
    for n in SUBJECTS:
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        for cond in CONDITIONS:
            path = FRAMES_OUT / "frames" / f"s{n}_{cond}.npz"
            if not path.exists():
                continue
            d = np.load(path)
            valid = ~np.any(np.isnan(d["rgb"]), axis=1)
            base = stages_by_time(d["time_s"], d["rgb"], d["status"])
            per_roi = []
            for k in range(3):
                rgb_k = np.where(valid[:, None], d["roi_rgb"][:, k], np.nan)
                per_roi.append(stages_by_time(d["time_s"], rgb_k, d["status"]))
            for key, (bpm, _) in base.items():
                if not all(key in p for p in per_roi):
                    continue
                hz = window_reference_hz(ref, key - WINDOW_S, key)
                if hz is None:
                    continue
                vals = fuse(bpm, [p[key][1] for p in per_roi], low, high)
                rows.append({"subject": n, "condition": cond, "time_s": key, "ppg_bpm": 60 * hz, **vals})
        print(f"s{n} done", flush=True)
    with open(OUT / "readings.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stats(sel, arm):
        e = np.array([abs(r[arm] - r["ppg_bpm"]) for r in sel])
        return (100 * np.mean(e <= 5), e.mean()) if e.size else (np.nan, np.nan)

    clean = [r for r in rows if r["condition"] == "clean"]
    degraded = [r for r in rows if r["condition"] != "clean"]
    summary = []
    for arm in ARMS:
        w5c, maec = stats(clean, arm)
        per = {n: stats([r for r in clean if r["subject"] == n], arm)[0] for n in SUBJECTS}
        s = {"arm": arm, "clean_w5": w5c, "clean_mae": maec, "degraded_w5": stats(degraded, arm)[0],
             **{f"{c}_w5": stats([r for r in rows if r["condition"] == c], arm)[0] for c in CONDITIONS},
             **{f"s{n}": v for n, v in per.items()}}
        summary.append(s)
    b = summary[0]
    for s in summary:
        drops = [n for n in SUBJECTS if s[f"s{n}"] < b[f"s{n}"] - 2 - 1e-9]
        s["drops"] = " ".join(f"s{n}" for n in drops)
        s["pass"] = (s["clean_w5"] >= b["clean_w5"] - 1e-9 and s["clean_mae"] <= b["clean_mae"] + 1e-9
                     and max(s["s14"] - b["s14"], s["s15"] - b["s15"]) >= 3.5 and not drops
                     and s["degraded_w5"] >= b["degraded_w5"] - 1e-9) if s["arm"] in CANDIDATES else ""
        print(f"{s['arm']:16s} clean w5={s['clean_w5']:.1f} mae={s['clean_mae']:.2f} s14={s['s14']:.1f} "
              f"s15={s['s15']:.1f} degraded w5={s['degraded_w5']:.1f} drops=[{s['drops']}] pass={s['pass']}",
              flush=True)
        print("   " + " ".join(f"{c}={s[f'{c}_w5']:.1f}" for c in CONDITIONS), flush=True)
        print("   " + " ".join(f"s{n}={s[f's{n}']:.1f}" for n in SUBJECTS), flush=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
