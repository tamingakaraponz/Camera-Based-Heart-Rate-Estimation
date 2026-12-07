"""One-shot held-out test: S3+F2 against S1 on Subjects 9, 10, 11.

    python ippg/skin_select/heldout_s3f2.py

Rules are fixed in docs/plans/SKIN_SELECT_HELDOUT_PREREG.md.  The script refuses to run a
second time (lock file), compares only S1 and S3+F2, and scores against the PPG.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import hashlib
import json
from pathlib import Path
import sys
import time as clock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skin_select import baseline_s1, methods, oracle  # noqa: E402
from skin_select.cache import ROI_NAMES, build_cache, load_cache  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from skin_select.reference import window_peak_bpm as ref_peak_bpm  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT.parent / "dataset for ipph"
HELDOUT = (9, 10, 11)
WIN_S, STEP_S, MIN_START_S = 10.0, 5.0, 3.0
MIN_FOUND_FRACTION = 0.95
PASS_DELTA_DB = 1.0  # criterion 1: median delta SNR at least this, in >= 2 of 3 people
FLOOR_DELTA_DB = -1.0  # criterion 2: nobody worse than this
TIME_BUDGET_MS = 10.0  # criterion 4
MIN_KEPT_FRACTION = 0.40  # criterion 4
CHALLENGER = "S3+F2"
BASELINE = "S1"


def locate(dataset_root: Path, subject: int) -> tuple[Path, Path]:
    folders = glob.glob(str(dataset_root / f"subject{subject}-*" / f"subject{subject}"))
    if len(folders) != 1:
        raise FileNotFoundError(f"Expected one folder for subject {subject}, found {len(folders)}.")
    return Path(folders[0]) / "vid.avi", Path(folders[0]) / "ground_truth.txt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_check(cache: dict, data: oracle.PatchData) -> float:
    worst = 0.0
    for k, _name in enumerate(ROI_NAMES):
        rgb, _ = oracle.combine(data.sum_rgb, data.counts, (data.roi_index == k).astype(float))
        difference = np.abs(rgb[data.found] - cache["native_mean_rgb"][data.found, k, :])
        worst = max(worst, float(np.nanmedian(difference)))
    return worst


def challenger_masks(cache: dict, feats: dict) -> dict:
    base = methods.s3_cheek_chroma(cache, feats)
    return methods.build_candidate(base, [methods.f2_hair_shadow(cache, feats)])


def evaluate_subject(subject: int, args, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    video, truth = locate(args.dataset_root, subject)
    cache_path = args.cache_dir / f"subject{subject}.npz"
    if not cache_path.is_file():
        print(f"[subject{subject}] building cache ...", flush=True)
        build_cache(video, cache_path)
    cache = load_cache(cache_path)
    data = oracle.build_patches(cache, ROI_NAMES)
    worst = cache_check(cache, data)
    print(f"[subject{subject}] cache check worst median RGB difference {worst:.2f} levels", flush=True)

    reference = load_reference(truth)
    windows = oracle.make_windows(data.time, data.fps, WIN_S, STEP_S, MIN_START_S)
    f_ref = [window_reference_hz(reference, w[2], w[3])
             if np.mean(data.found[w[0]:w[1]]) >= MIN_FOUND_FRACTION else None for w in windows]
    ref_peak = [ref_peak_bpm(reference, w[2], w[3]) if f is not None else None
                for w, f in zip(windows, f_ref)]
    usable = [i for i, f in enumerate(f_ref) if f is not None]
    print(f"[subject{subject}] {len(usable)}/{len(windows)} windows usable", flush=True)

    feats = {n: methods.features(cache[f"{n}_crops"]) for n in ROI_NAMES}
    total_pixels = sum((cache[f"{n}_geom"] > 0).sum(axis=(1, 2)) for n in ROI_NAMES).astype(float)

    start = clock.perf_counter()
    masks = challenger_masks(cache, feats)
    ms_challenger = (clock.perf_counter() - start) * 1000 / cache["time"].size
    start = clock.perf_counter()
    for n in ROI_NAMES:
        methods.features(cache[f"{n}_crops"][:300])
    ms_features = (clock.perf_counter() - start) * 1000 / min(300, cache["time"].size)
    ms_challenger += ms_features

    rgb_c, count_c = methods.masked_rgb(cache, masks)
    rgb_s1, count_s1 = baseline_s1.s1_rgb(cache)
    series = {BASELINE: (oracle.fill_gaps(rgb_s1), count_s1 / total_pixels, float("nan")),
              CHALLENGER: (oracle.fill_gaps(rgb_c), count_c / total_pixels, ms_challenger)}

    rows = []
    for name, (rgb, kept, ms) in series.items():
        for w in usable:
            i0, i1, t0, _t1 = windows[w]
            snr, fft_err = oracle.window_metrics(rgb, i0, i1, data.fps, f_ref[w])
            peak = oracle.window_peak_bpm(rgb, i0, i1, data.fps)
            peak_err = abs(peak - ref_peak[w]) if np.isfinite(peak) and np.isfinite(ref_peak[w]) else float("nan")
            corr = oracle.window_correlation(rgb, i0, i1, data.fps, cache["time"],
                                             reference.time, reference.uniform_ppg)
            rows.append({"subject": subject, "method": name, "window": w, "start_s": round(t0, 1),
                         "snr_db": snr, "fft_error": fft_err, "peak_error": peak_err, "corr_r": corr,
                         "kept_fraction": float(np.median(kept[i0:i1])), "ms_per_frame": ms})
    frame = pd.DataFrame(rows)
    draw_gallery(subject, cache, methods.s0_all(cache, feats), masks, out_dir / f"mask_gallery_subject{subject}.png")
    found_share = float(np.mean(cache["found"]))
    return frame, {"subject": subject, "windows_total": len(windows), "windows_usable": len(usable),
                   "face_found_share": found_share, "cache_worst_rgb_diff": worst}


def draw_gallery(subject: int, cache: dict, s0: dict, masks: dict, path: Path) -> None:
    idx = np.flatnonzero(cache["found"])
    frame_i = int(idx[idx.size // 2])
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.5))
    for j, name in enumerate(ROI_NAMES):
        crop = cache[f"{name}_crops"][frame_i][..., ::-1]
        geom = cache[f"{name}_geom"][frame_i] > 0
        kept = masks[name][frame_i]
        axes[0, j].imshow(np.where(geom[..., None], crop, 0))
        axes[0, j].set_title(f"{name} (original)", fontsize=8)
        overlay = np.zeros(crop.shape, np.uint8)
        overlay[geom & kept] = (60, 170, 60)
        overlay[geom & ~kept] = (200, 60, 60)
        axes[1, j].imshow(np.where(geom[..., None], (0.5 * crop + 0.5 * overlay).astype(np.uint8), 0))
        axes[1, j].set_title("S3+F2: green = kept, red = cut", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Subject {subject} (frame {frame_i})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate_rules(windows_df: pd.DataFrame, info: list[dict]) -> dict:
    per_subject = []
    for entry in info:
        s = entry["subject"]
        a = windows_df[(windows_df.subject == s) & (windows_df.method == BASELINE)].set_index("window")
        b = windows_df[(windows_df.subject == s) & (windows_df.method == CHALLENGER)].set_index("window")
        common = a.index.intersection(b.index)
        delta = (b.loc[common, "snr_db"] - a.loc[common, "snr_db"]).dropna()
        per_subject.append({
            "subject": s, "n_windows": int(delta.size),
            "median_delta_db": float(delta.median()) if delta.size else float("nan"),
            "wins_windows": int((delta > 0).sum()),
            "s1_median_snr": float(a.loc[common, "snr_db"].median()) if delta.size else float("nan"),
            "s3f2_median_snr": float(b.loc[common, "snr_db"].median()) if delta.size else float("nan"),
            "s1_fft_err": float(a.loc[common, "fft_error"].median()) if delta.size else float("nan"),
            "s3f2_fft_err": float(b.loc[common, "fft_error"].median()) if delta.size else float("nan"),
            "s1_within5": float((a.loc[common, "fft_error"] <= 5).mean() * 100) if delta.size else float("nan"),
            "s3f2_within5": float((b.loc[common, "fft_error"] <= 5).mean() * 100) if delta.size else float("nan"),
            "s1_corr": float(a.loc[common, "corr_r"].median()) if delta.size else float("nan"),
            "s3f2_corr": float(b.loc[common, "corr_r"].median()) if delta.size else float("nan"),
            "kept_s1": float(a.loc[common, "kept_fraction"].median()) if delta.size else float("nan"),
            "kept_s3f2": float(b.loc[common, "kept_fraction"].median()) if delta.size else float("nan"),
        })
    measured = [p for p in per_subject if p["n_windows"] > 0]
    n_pass = sum(p["median_delta_db"] >= PASS_DELTA_DB for p in measured)
    need = 2 if len(measured) >= 3 else len(measured)
    c1 = len(measured) >= 2 and n_pass >= need
    c2 = bool(measured) and all(p["median_delta_db"] >= FLOOR_DELTA_DB for p in measured)
    s1_err = windows_df[windows_df.method == BASELINE]["fft_error"].median()
    c_err = windows_df[windows_df.method == CHALLENGER]["fft_error"].median()
    c3 = bool(c_err <= s1_err)
    ms = float(windows_df[windows_df.method == CHALLENGER]["ms_per_frame"].median())
    kept = float(windows_df[windows_df.method == CHALLENGER]["kept_fraction"].mean())
    c4 = bool(ms <= TIME_BUDGET_MS and kept >= MIN_KEPT_FRACTION)
    all_positive = bool(measured) and all(p["median_delta_db"] > 0 for p in measured)
    return {"per_subject": per_subject, "n_pass_1db": n_pass, "need": need, "c1": c1, "c2": c2,
            "c3": c3, "c4": c4, "s1_median_fft_error": float(s1_err),
            "s3f2_median_fft_error": float(c_err), "ms": ms, "kept": kept,
            "all_positive": all_positive, "passed": bool(c1 and c2 and c3 and c4)}


def thai_report(result: dict, info: list[dict], meta: dict) -> str:
    def mark(ok: bool) -> str:
        return "ผ่าน" if ok else "ไม่ผ่าน"

    if result["passed"]:
        verdict = "**ผ่านเกณฑ์ครบทุกข้อ** S3+F2 ช่วยจริงบนคนใหม่ → เสนอใส่ใน pipeline หลักเป็นตัวเลือก"
    elif result["all_positive"] and result["c2"]:
        verdict = ("**ไม่ผ่านเกณฑ์** แม้ ΔSNR เป็นบวกทุกคน แต่ไม่ถึง +1 dB ตามที่ตกลงไว้ → ใช้ S1 ต่อ จบเรื่องเลือกผิว")
    else:
        verdict = "**ไม่ผ่านเกณฑ์** ไม่มีหลักฐานว่า S3+F2 ช่วย → ใช้ S1 ต่อ จบเรื่องเลือกผิว"
    lines = [
        "# ผลทดสอบชุดกันไว้: S3+F2 เทียบ S1 (Subject 9, 10, 11)",
        "",
        f"**สรุป:** {verdict}",
        f"**ΔSNR ≥ +1 dB:** {result['n_pass_1db']} จาก {len(result['per_subject'])} คน (ต้องการ {result['need']})",
        f"**ความเร็ว:** {result['ms']:.2f} ms/เฟรม · **พิกเซลที่เก็บเฉลี่ย:** {result['kept'] * 100:.0f}%",
        "",
        f"วันที่รัน {meta['when']} · รันครั้งเดียวตาม SKIN_SELECT_HELDOUT_PREREG.md · เทียบ PPG เท่านั้น",
        f"SHA-256 ของ methods.py: `{meta['methods_sha256']}`",
        "",
        "## 1. ตัดสินตามเกณฑ์ที่ประกาศไว้ก่อนรัน",
        "",
        "| ข้อ | เกณฑ์ | ผล |",
        "|---|---|---|",
        f"| 1 | ΔSNR ≥ +1 dB ในอย่างน้อย 2 จาก 3 คน | {mark(result['c1'])} ({result['n_pass_1db']} คน) |",
        f"| 2 | ไม่มีใครแย่กว่า S1 เกิน 1 dB | {mark(result['c2'])} |",
        f"| 3 | ความผิด BPM (FFT) มัธยฐานรวมไม่แย่กว่า S1 | {mark(result['c3'])} "
        f"(S1 {result['s1_median_fft_error']:.2f} / S3+F2 {result['s3f2_median_fft_error']:.2f} BPM) |",
        f"| 4 | ≤ 10 ms/เฟรม และพิกเซลเฉลี่ย ≥ 40% | {mark(result['c4'])} |",
        "",
        "## 2. รายคน",
        "",
        "| คน | หน้าต่าง | SNR S1 | SNR S3+F2 | ΔSNR มัธยฐาน | S3+F2 ชนะกี่หน้าต่าง | ผิด ≤5 BPM S1 → S3+F2 | r S1 → S3+F2 | พิกเซลที่เก็บ S1 → S3+F2 |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for p in result["per_subject"]:
        lines.append(
            f"| {p['subject']} | {p['n_windows']} | {p['s1_median_snr']:.2f} | {p['s3f2_median_snr']:.2f} | "
            f"{p['median_delta_db']:+.2f} | {p['wins_windows']}/{p['n_windows']} | "
            f"{p['s1_within5']:.0f}% → {p['s3f2_within5']:.0f}% | {p['s1_corr']:.3f} → {p['s3f2_corr']:.3f} | "
            f"{p['kept_s1'] * 100:.0f}% → {p['kept_s3f2'] * 100:.0f}% |")
    lines += ["", "## 3. ข้อมูลประกอบ", "",
              "| คน | หน้าต่างทั้งหมด | ใช้ได้ | เจอใบหน้า | cache ต่างจาก native (ระดับสี) |", "|---|---:|---:|---:|---:|"]
    for e in info:
        lines.append(f"| {e['subject']} | {e['windows_total']} | {e['windows_usable']} | "
                     f"{e['face_found_share'] * 100:.0f}% | {e['cache_worst_rgb_diff']:.2f} |")
    lines += ["", "## 4. ข้อจำกัด",
              "- มีแค่ 3 คน ผลบอกแนวโน้ม ไม่ใช่ข้อสรุปทางสถิติ หน้าต่างต่อคนไม่มากและซ้อนกันบางส่วน",
              "- ห้ามปรับ S3+F2 แล้วรันซ้ำบนชุดนี้ ชุดกันไว้ถูกใช้แล้ว",
              "- ภาพมาสก์ `mask_gallery_subject{9,10,11}.png` ต้องดูด้วยตาก่อนเชื่อตัวเลข"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select" / "cache")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select")
    parser.add_argument("--dry-run-subjects", type=int, nargs="+", default=None,
                        help="Smoke test on DEVELOPMENT subjects only; no lock, separate folder.")
    args = parser.parse_args()

    dry = args.dry_run_subjects is not None
    subjects = tuple(args.dry_run_subjects) if dry else HELDOUT
    if dry and set(subjects) & set(HELDOUT):
        raise SystemExit("Dry run is for development subjects only; 9, 10, 11 go through the real run.")
    args.out_root.mkdir(parents=True, exist_ok=True)
    methods_hash = sha256(Path(methods.__file__))
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    lock = args.out_root / "heldout_lock.json"
    if not dry:
        if lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("status") == "complete":
            raise SystemExit(f"Held-out test already run ({lock}). It may be run once only.")
        lock.write_text(json.dumps({"started": when, "status": "started", "methods_sha256": methods_hash,
                                    "subjects": list(HELDOUT)}, indent=2), encoding="utf-8")

    prefix = "heldout_dryrun" if dry else "heldout"
    out_dir = args.out_root / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)
    frames, info = [], []
    for subject in subjects:
        frame, entry = evaluate_subject(subject, args, out_dir)
        frames.append(frame)
        info.append(entry)
    windows_df = pd.concat(frames, ignore_index=True)
    windows_df.to_csv(out_dir / "windows.csv", index=False)
    result = evaluate_rules(windows_df, info)
    meta = {"when": when, "methods_sha256": methods_hash}
    (out_dir / "summary.json").write_text(json.dumps({"result": result, "info": info, **meta}, indent=2, default=float),
                                          encoding="utf-8")
    (out_dir / "RESULT.md").write_text(thai_report(result, info, meta), encoding="utf-8")
    if not dry:
        lock.write_text(json.dumps({"started": when, "status": "complete", "methods_sha256": methods_hash,
                                    "subjects": list(HELDOUT), "results": str(out_dir)}, indent=2),
                        encoding="utf-8")
    print(f"\nResults: {out_dir}")


if __name__ == "__main__":
    main()
