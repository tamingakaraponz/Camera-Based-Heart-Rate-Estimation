"""Compare browser A1 output against cached Python ground truth (Subjects 5 and 8)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
from skin_select.reference import load_reference  # noqa: E402
from web_reference import OUTPUT, WEB_FPS, score, subject_folder, summarise  # noqa: E402

STATUSES = ("face_missing", "calibrating", "valid", "invalid_skin")
QUALITIES = ("good", "fair", "poor", "unknown")
WINDOW_S = 8.0


def load_pair(subject: int, pilot: bool = False) -> tuple[dict, dict]:
    npz_path = OUTPUT / "frames" / f"subject{subject}.npz"
    json_path = OUTPUT / "a1" / f"browser_subject{subject}.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing Python cache: {npz_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing browser output: {json_path}")

    npz = np.load(npz_path, allow_pickle=False)
    browser = json.loads(json_path.read_text(encoding="utf-8"))
    b_frames = browser["frames"]
    n_web = len(b_frames)
    n_py = len(npz["time_s"])

    if not pilot and n_web != n_py:
        raise ValueError(f"Subject {subject}: frame count mismatch (web={n_web}, python={n_py})")
    if pilot and n_web > n_py:
        raise ValueError(f"Subject {subject}: pilot web frames ({n_web}) > python frames ({n_py})")

    py = {
        "time_s": npz["time_s"][:n_web].astype(float),
        "status": npz["status"][:n_web].astype(str),
        "rgb": npz["rgb"][:n_web].astype(float),
        "video_fps": float(npz["video_fps"]),
    }

    t_web = np.array([f["t"] for f in b_frames], dtype=float)
    max_dt = float(np.max(np.abs(t_web - py["time_s"])))
    if max_dt >= 1e-9:
        raise ValueError(f"Subject {subject}: timestamp mismatch max |t_web - t_py| = {max_dt:.3e} >= 1e-9")

    return py, browser


def find_runs(mask: np.ndarray, times: np.ndarray, min_len: int = 1) -> list[dict]:
    runs = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= min_len:
                runs.append({"start_k": start, "end_k": i - 1, "length": i - start,
                             "t_start": float(times[start]), "t_end": float(times[i - 1])})
            start = None
    if start is not None and len(mask) - start >= min_len:
        runs.append({"start_k": start, "end_k": len(mask) - 1, "length": len(mask) - start,
                     "t_start": float(times[start]), "t_end": float(times[-1])})
    return runs


def replay_estimator(times: np.ndarray, statuses: list[str], rgbs: list[np.ndarray | None]) -> list[live.Reading]:
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=WEB_FPS)
    readings = []
    for t, st, rgb in zip(times, statuses, rgbs):
        r = est.push(float(t), rgb, str(st))
        if r is not None:
            readings.append(r)
    return readings


def compare_subject(subject: int, pilot: bool = False) -> dict:
    py, browser = load_pair(subject, pilot=pilot)
    b_frames = browser["frames"]
    n = len(b_frames)
    times = py["time_s"]

    py_status = list(py["status"])
    web_status = [f["status"] for f in b_frames]
    py_rgb = [None if np.any(np.isnan(r)) else r for r in py["rgb"]]
    web_rgb = [None if f["rgb"] is None else np.array(f["rgb"], dtype=float) for f in b_frames]

    # Layer 1: Status parity + confusion
    status_match = np.array([p == w for p, w in zip(py_status, web_status)], dtype=bool)
    status_acc = float(np.mean(status_match)) * 100.0
    confusion = {ps: {ws: 0 for ws in STATUSES} for ps in STATUSES}
    for p, w in zip(py_status, web_status):
        confusion.setdefault(p, {ws: 0 for ws in STATUSES})
        confusion[p][w] = confusion[p].get(w, 0) + 1
    mismatch_runs = find_runs(~status_match, times, min_len=1)
    long_mismatch_runs = [r for r in mismatch_runs if r["length"] > 5]

    # Layer 3: Skin RGB parity (both valid)
    both_valid_idx = [i for i in range(n) if py_status[i] == "valid" and web_status[i] == "valid"]
    rgb_diffs = []
    rgb_frame_max = []
    for i in both_valid_idx:
        d = np.abs(web_rgb[i] - py_rgb[i])
        rgb_diffs.append(d)
        rgb_frame_max.append((i, float(times[i]), float(np.max(d)), d.tolist()))
    if rgb_diffs:
        all_diffs = np.concatenate(rgb_diffs)
        rgb_median = float(np.median(all_diffs))
        rgb_p95 = float(np.percentile(all_diffs, 95))
        rgb_max = float(np.max(all_diffs))
        per_ch_median = [float(np.median([d[c] for d in rgb_diffs])) for c in range(3)]
        per_ch_p95 = [float(np.percentile([d[c] for d in rgb_diffs], 95)) for c in range(3)]
        per_ch_max = [float(np.max([d[c] for d in rgb_diffs])) for c in range(3)]
    else:
        rgb_median = rgb_p95 = rgb_max = float("nan")
        per_ch_median = per_ch_p95 = per_ch_max = [float("nan")] * 3
    rgb_gt5 = [row for row in rgb_frame_max if row[2] > 5.0]
    rgb_gt5_sorted = sorted(rgb_gt5, key=lambda x: -x[2])

    out_dir = OUTPUT / "a1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write per-frame CSV
    csv_suffix = "_pilot" if pilot else ""
    with open(out_dir / f"compare_subject{subject}{csv_suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k", "time_s", "py_status", "web_status", "py_r", "py_g", "py_b", "web_r", "web_g", "web_b", "max_abs_diff"])
        for i in range(n):
            pr = ["" if py_rgb[i] is None else f"{v:.4f}" for v in (py_rgb[i] if py_rgb[i] is not None else [None]*3)]
            wr = ["" if web_rgb[i] is None else f"{v:.4f}" for v in (web_rgb[i] if web_rgb[i] is not None else [None]*3)]
            md = f"{float(np.max(np.abs(web_rgb[i] - py_rgb[i]))):.4f}" if (py_rgb[i] is not None and web_rgb[i] is not None) else ""
            w.writerow([i, f"{times[i]:.6f}", py_status[i], web_status[i], *pr, *wr, md])

    result = {
        "subject": subject,
        "pilot": pilot,
        "n_frames": n,
        "elapsed_ms": browser.get("elapsedMs"),
        "layer1": {
            "match_count": int(np.sum(status_match)),
            "total": n,
            "pct": status_acc,
            "pass": status_acc >= 99.0,
            "confusion": confusion,
            "mismatch_runs": mismatch_runs,
            "long_mismatch_runs": long_mismatch_runs,
        },
        "layer3": {
            "both_valid": len(both_valid_idx),
            "median": rgb_median,
            "p95": rgb_p95,
            "max": rgb_max,
            "per_ch_median": per_ch_median,
            "per_ch_p95": per_ch_p95,
            "per_ch_max": per_ch_max,
            "pass": bool(rgb_median <= 1.0) if both_valid_idx else False,
            "gt5_frames": rgb_gt5_sorted,
        },
    }

    if pilot:
        return result

    # Layers 3b, 4, 5, 6 (full run)
    py_readings = replay_estimator(times, py_status, py_rgb)
    web_readings = replay_estimator(times, web_status, web_rgb)
    if len(py_readings) != len(web_readings):
        raise ValueError(f"Subject {subject}: reading count mismatch ({len(py_readings)} vs {len(web_readings)})")

    both_est = [(pr, wr) for pr, wr in zip(py_readings, web_readings)
                if pr.status == "estimated" and wr.status == "estimated"]

    # Layer 3b: Pulse correlation
    corrs = []
    for pr, wr in both_est:
        if pr.pulse is not None and wr.pulse is not None and len(pr.pulse) == len(wr.pulse):
            c = float(np.corrcoef(pr.pulse, wr.pulse)[0, 1])
            corrs.append(c)
    corr_median = float(np.median(corrs)) if corrs else float("nan")
    corr_min = float(np.min(corrs)) if corrs else float("nan")

    # Layer 4: BPM parity
    bpm_diffs = [abs(wr.bpm - pr.bpm) for pr, wr in both_est]
    within_1bpm = [d <= 1.0 for d in bpm_diffs]
    bpm_pct = float(np.mean(within_1bpm)) * 100.0 if bpm_diffs else float("nan")
    bpm_gt1 = [(pr.time_s, pr.bpm, wr.bpm, wr.bpm - pr.bpm) for pr, wr in both_est if abs(wr.bpm - pr.bpm) > 1.0]
    bpm_gt3 = [(pr.time_s, pr.bpm, wr.bpm, wr.bpm - pr.bpm) for pr, wr in both_est if abs(wr.bpm - pr.bpm) > 3.0]

    # Layer 5: Quality light parity
    qual_match = [pr.quality == wr.quality for pr, wr in zip(py_readings, web_readings)]
    qual_pct = float(np.mean(qual_match)) * 100.0 if qual_match else float("nan")
    qual_transitions: dict[tuple[str, str], int] = {}
    for pr, wr in zip(py_readings, web_readings):
        if pr.quality != wr.quality:
            key = (pr.quality, wr.quality)
            qual_transitions[key] = qual_transitions.get(key, 0) + 1

    # Layer 6: PPG comparison
    ref = load_reference(subject_folder(subject) / "ground_truth.txt")
    py_scores = score(py_readings, ref, WINDOW_S)
    web_scores = score(web_readings, ref, WINDOW_S)
    py_sum = summarise(py_scores)
    web_sum = summarise(web_scores)

    py_by_t = {round(r["time_s"], 6): r for r in py_scores}
    web_by_t = {round(r["time_s"], 6): r for r in web_scores}
    common_t = sorted(set(py_by_t) & set(web_by_t))
    py_only_within5 = sum(1 for t in common_t if py_by_t[t]["error"] <= 5.0 and web_by_t[t]["error"] > 5.0)
    web_only_within5 = sum(1 for t in common_t if web_by_t[t]["error"] <= 5.0 and py_by_t[t]["error"] > 5.0)

    # Plot BPM comparison
    fig, ax = plt.subplots(figsize=(10, 4.5))
    t_py = [r["time_s"] for r in py_scores]
    ax.plot(t_py, [r["ppg_bpm"] for r in py_scores], label="PPG reference", color="#222222", linewidth=1.8)
    ax.plot([r.time_s for r in py_readings if r.status == "estimated"],
            [r.bpm for r in py_readings if r.status == "estimated"],
            label="Python (cached RGB)", color="#1f77b4", linestyle="--", linewidth=1.5)
    ax.plot([r.time_s for r in web_readings if r.status == "estimated"],
            [r.bpm for r in web_readings if r.status == "estimated"],
            label="Web (MediaPipe JS + S3+F2 JS)", color="#d62728", alpha=0.85, linewidth=1.5)
    ax.set_title(f"Subject {subject}: BPM over time (window {WINDOW_S:.0f} s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("BPM")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"bpm_subject{subject}.png", dpi=150)
    plt.close(fig)

    result.update({
        "n_readings": len(py_readings),
        "n_both_estimated": len(both_est),
        "layer3b": {
            "median_corr": corr_median,
            "min_corr": corr_min,
            "pass": bool(corr_median >= 0.95) if corrs else False,
        },
        "layer4": {
            "within1_count": sum(within_1bpm),
            "total_est": len(both_est),
            "pct": bpm_pct,
            "pass": bool(bpm_pct >= 95.0) if both_est else False,
            "gt1": bpm_gt1,
            "gt3": bpm_gt3,
            "bpm_diffs": bpm_diffs,
        },
        "layer5": {
            "match_count": sum(qual_match),
            "total_readings": len(py_readings),
            "pct": qual_pct,
            "pass": bool(qual_pct >= 90.0) if py_readings else False,
            "transitions": {f"{k[0]}->{k[1]}": v for k, v in qual_transitions.items()},
        },
        "layer6": {
            "python": py_sum,
            "web": web_sum,
            "py_only_within5": py_only_within5,
            "web_only_within5": web_only_within5,
        },
        "raw": {
            "rgb_diffs": rgb_diffs,
            "corrs": corrs,
            "bpm_diffs": bpm_diffs,
            "qual_match": qual_match,
        },
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="+", default=[5, 8])
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    results = []
    for s in args.subjects:
        res = compare_subject(s, pilot=args.pilot)
        results.append(res)
        print(f"=== Subject {s} ({'PILOT' if args.pilot else 'FULL'}, {res['n_frames']} frames) ===")
        l1 = res["layer1"]
        l3 = res["layer3"]
        print(f"Layer 1 Status: {l1['match_count']}/{l1['total']} ({l1['pct']:.2f}%) -> {'PASS' if l1['pass'] else 'FAIL'}")
        if l1["mismatch_runs"]:
            print(f"  Mismatch runs: {l1['mismatch_runs'][:10]}")
        print(f"Layer 3 RGB (n={l3['both_valid']}): median={l3['median']:.3f}, p95={l3['p95']:.3f}, max={l3['max']:.3f} -> {'PASS' if l3['pass'] else 'FAIL'}")
        if l3["gt5_frames"]:
            print(f"  Frames with |diff| > 5 ({len(l3['gt5_frames'])}): top={l3['gt5_frames'][:5]}")
        if not args.pilot:
            l3b = res["layer3b"]
            l4 = res["layer4"]
            l5 = res["layer5"]
            l6 = res["layer6"]
            print(f"Layer 3b Pulse corr: median={l3b['median_corr']:.4f}, min={l3b['min_corr']:.4f} -> {'PASS' if l3b['pass'] else 'FAIL'}")
            print(f"Layer 4 BPM (n={l4['total_est']}): |dBPM|<=1 {l4['within1_count']}/{l4['total_est']} ({l4['pct']:.2f}%) -> {'PASS' if l4['pass'] else 'FAIL'}")
            if l4["gt3"]:
                print(f"  |dBPM| > 3 ({len(l4['gt3'])}): {l4['gt3'][:5]}")
            print(f"Layer 5 Quality: {l5['match_count']}/{l5['total_readings']} ({l5['pct']:.2f}%) -> {'PASS' if l5['pass'] else 'FAIL'}")
            print(f"  Transitions: {l5['transitions']}")
            print(f"Layer 6 PPG: Python={l6['python']} | Web={l6['web']} | py_only_w5={l6['py_only_within5']}, web_only_w5={l6['web_only_within5']}")

    summary_path = OUTPUT / "a1" / ("pilot_summary.json" if args.pilot else "full_summary.json")
    clean = [{k: v for k, v in r.items() if k != "raw"} for r in results]
    summary_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
