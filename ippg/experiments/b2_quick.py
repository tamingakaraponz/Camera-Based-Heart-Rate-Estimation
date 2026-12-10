"""B2 quick check: evaluate PeakTracker (8 s and 6 s) on cached 6 development subjects."""

from __future__ import annotations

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
from web_reference import DEVELOPMENT, HELD_OUT, OUTPUT, PROJECT, WEB_FPS, extract_frames, score, subject_folder  # noqa: E402

B2_DIR = PROJECT / "outputs" / "b2"

RUNS = [
    ("A", 8.0, False, None, "A"),
    ("B", 8.0, True, {"close_ratio": 0.80}, "A"),
    ("C", 8.0, True, {"close_ratio": 0.90}, "A"),
    ("D0", 6.0, False, None, "D0"),
    ("D", 6.0, True, {"close_ratio": 0.80}, "D0"),
]


def run_stream(frames: dict, window_s: float, tracking: bool, tracker_settings: dict | None):
    cfg = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    est = live.LiveEstimator(
        cfg,
        window_s=window_s,
        fixed_fps=WEB_FPS,
        tracking=tracking,
        tracker_settings=tracker_settings,
        pad_factor=1,
    )
    readings = []
    infos = []
    for t, st, rgb in zip(frames["time_s"], frames["status"], frames["rgb"]):
        val = None if np.any(np.isnan(rgb)) else rgb
        r = est.push(float(t), val, str(st))
        if r is not None:
            readings.append(r)
            infos.append(dict(est.last_tracking))
    return readings, infos


def eval_run(subject: int, run_name: str, readings: list, infos: list,
             base_readings: list, reference, window_s: float) -> dict:
    sc_run = {round(r["time_s"], 6): r for r in score(readings, reference, window_s)}
    sc_base = {round(r["time_s"], 6): r for r in score(base_readings, reference, window_s)}
    info_by_t = {round(r.time_s, 6): info for r, info in zip(readings, infos)}

    common_t = sorted(set(sc_run) & set(sc_base))
    if len(sc_run) != len(sc_base):
        raise AssertionError(f"Subject {subject} run {run_name}: reading count mismatch ({len(sc_run)} vs {len(sc_base)})")

    errs = np.array([sc_run[t]["error"] for t in common_t])
    bpms = np.array([sc_run[t]["bpm"] for t in common_t])
    ppgs = np.array([sc_run[t]["ppg_bpm"] for t in common_t])
    base_errs = np.array([sc_base[t]["error"] for t in common_t])

    big_jumps = 0
    ppg_big_jumps = 0
    for i in range(1, len(common_t)):
        if common_t[i] - common_t[i - 1] <= 1.5:
            if abs(bpms[i] - bpms[i - 1]) > 5.0:
                big_jumps += 1
            if abs(ppgs[i] - ppgs[i - 1]) > 5.0:
                ppg_big_jumps += 1

    helped = []
    hurt = []
    modes = {"init": 0, "track": 0, "escape": 0}
    for t in common_t:
        info = info_by_t[t]
        m = info.get("mode")
        if m in modes:
            modes[m] += 1
        be = sc_base[t]["error"]
        re = sc_run[t]["error"]
        if be > 5.0 and re <= 5.0:
            helped.append({
                "subject": subject,
                "time_s": t,
                "ppg_bpm": sc_run[t]["ppg_bpm"],
                "base_bpm": sc_base[t]["bpm"],
                "tracker_bpm": sc_run[t]["bpm"],
                "mode": m or "",
            })
        elif be <= 5.0 and re > 5.0:
            hurt.append({
                "subject": subject,
                "time_s": t,
                "ppg_bpm": sc_run[t]["ppg_bpm"],
                "base_bpm": sc_base[t]["bpm"],
                "tracker_bpm": sc_run[t]["bpm"],
                "mode": m or "",
            })

    return {
        "subject": subject,
        "run": run_name,
        "n": len(common_t),
        "within5": float(100.0 * np.mean(errs <= 5.0)),
        "within3": float(100.0 * np.mean(errs <= 3.0)),
        "mae": float(np.mean(errs)),
        "big_jumps": big_jumps,
        "ppg_big_jumps": ppg_big_jumps,
        "helped_count": len(helped),
        "hurt_count": len(hurt),
        "helped": helped,
        "hurt": hurt,
        "modes": modes,
        "errors": errs.tolist(),
    }


def main() -> None:
    B2_DIR.mkdir(parents=True, exist_ok=True)
    subjects = [s for s in DEVELOPMENT if s not in HELD_OUT and s != 3]
    cfg = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")

    all_evals: dict[str, list[dict]] = {r[0]: [] for r in RUNS}

    for s in subjects:
        cache = OUTPUT / "frames" / f"subject{s}.npz"
        if not cache.is_file():
            raise FileNotFoundError(f"Missing cached npz (refusing to decode video): {cache}")
        frames = extract_frames(s, cfg)
        ref = load_reference(subject_folder(s) / "ground_truth.txt")

        run_outputs = {}
        for name, win, trk, tset, _ in RUNS:
            run_outputs[name] = run_stream(frames, win, trk, tset)

        for name, win, _, _, base_name in RUNS:
            rd, inf = run_outputs[name]
            brd, _ = run_outputs[base_name]
            ev = eval_run(s, name, rd, inf, brd, ref, win)
            all_evals[name].append(ev)

        # Save per-subject readings CSV (aligned on 8 s and 6 s timestamps)
        sc = {name: {round(r["time_s"], 6): r for r in score(run_outputs[name][0], ref, win)}
              for name, win, _, _, _ in RUNS}
        inf_map = {name: {round(r.time_s, 6): info for r, info in zip(*run_outputs[name])}
                   for name, _, _, _, _ in RUNS}
        all_times = sorted(set().union(*(sc[name].keys() for name, *_ in RUNS)))
        with open(B2_DIR / f"quick_readings_subject{s}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "ppg_bpm", "A_bpm", "B_bpm", "B_raw_bpm", "B_mode",
                        "C_bpm", "C_mode", "D0_bpm", "D_bpm", "D_mode"])
            for t in all_times:
                ppg = next((sc[n][t]["ppg_bpm"] for n in ("A", "D0") if t in sc[n]), None)
                row = [
                    f"{t:.6f}",
                    "" if ppg is None else f"{ppg:.4f}",
                    "" if t not in sc["A"] else f"{sc['A'][t]['bpm']:.4f}",
                    "" if t not in sc["B"] else f"{sc['B'][t]['bpm']:.4f}",
                    "" if t not in sc["B"] else f"{inf_map['B'][t]['raw_bpm']:.4f}",
                    "" if t not in sc["B"] else inf_map["B"][t].get("mode", ""),
                    "" if t not in sc["C"] else f"{sc['C'][t]['bpm']:.4f}",
                    "" if t not in sc["C"] else inf_map["C"][t].get("mode", ""),
                    "" if t not in sc["D0"] else f"{sc['D0'][t]['bpm']:.4f}",
                    "" if t not in sc["D"] else f"{sc['D'][t]['bpm']:.4f}",
                    "" if t not in sc["D"] else inf_map["D"][t].get("mode", ""),
                ]
                w.writerow(row)

        if s == 5:
            print("=== Subject 5 around t = 34.4 s ===")
            for t in sorted(sc["A"]):
                if 32.0 <= t <= 37.0:
                    print(f"  t={t:.3f}s: PPG={sc['A'][t]['ppg_bpm']:.2f} | "
                          f"A={sc['A'][t]['bpm']:.2f} | "
                          f"B={sc['B'][t]['bpm']:.2f} ({inf_map['B'][t].get('mode')}) | "
                          f"C={sc['C'][t]['bpm']:.2f} ({inf_map['C'][t].get('mode')})")

        # Plot PPG, A, B over time (8 s)
        ts = sorted(sc["A"])
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(ts, [sc["A"][t]["ppg_bpm"] for t in ts], label="PPG", color="#222222", linewidth=1.6)
        ax.plot(ts, [sc["A"][t]["bpm"] for t in ts], label="A (8s baseline)", color="#1f77b4", linestyle="--", linewidth=1.4)
        ax.plot(ts, [sc["B"][t]["bpm"] for t in ts], label="B (8s tracker 0.80)", color="#d62728", linewidth=1.5)
        ax.set_title(f"Subject {s}: 8s Baseline (A) vs Peak Tracker (B)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("BPM")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(B2_DIR / f"quick_subject{s}.png", dpi=140)
        plt.close(fig)

    # Pooled summary
    pooled = []
    for name, *_ in RUNS:
        evs = all_evals[name]
        errs = np.concatenate([np.array(e["errors"]) for e in evs])
        row = {
            "run": name,
            "n": int(errs.size),
            "within5": float(100.0 * np.mean(errs <= 5.0)),
            "within3": float(100.0 * np.mean(errs <= 3.0)),
            "mae": float(np.mean(errs)),
            "big_jumps": sum(e["big_jumps"] for e in evs),
            "ppg_big_jumps": sum(e["ppg_big_jumps"] for e in evs),
            "helped": sum(e["helped_count"] for e in evs),
            "hurt": sum(e["hurt_count"] for e in evs),
            "init": sum(e["modes"]["init"] for e in evs),
            "track": sum(e["modes"]["track"] for e in evs),
            "escape": sum(e["modes"]["escape"] for e in evs),
        }
        pooled.append(row)

    with open(B2_DIR / "quick_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled[0].keys()))
        w.writeheader()
        w.writerows(pooled)

    print("\n=== POOLED SUMMARY (6 subjects) ===")
    for r in pooled:
        print(f"Run {r['run']:2s}: n={r['n']}, w5={r['within5']:.2f}%, w3={r['within3']:.2f}%, "
              f"MAE={r['mae']:.3f}, jumps={r['big_jumps']} (ppg={r['ppg_big_jumps']}), "
              f"helped={r['helped']}, hurt={r['hurt']}, modes={r['init']}/{r['track']}/{r['escape']}")

    clean_evals = {
        k: [{kk: vv for kk, vv in e.items() if kk != "errors"} for e in v]
        for k, v in all_evals.items()
    }
    (B2_DIR / "quick_results.json").write_text(
        json.dumps({"pooled": pooled, "per_subject": clean_evals}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
