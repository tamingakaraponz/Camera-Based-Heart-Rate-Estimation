"""Steps 1-2: build the cache, then measure floor, S1 and ceiling.

    python ippg/skin_select/run_step2.py --subjects 3
    python ippg/skin_select/run_step2.py --subjects 3 5 8

Only the development subjects (3, 5, 8) are accepted.  Subjects 9, 10 and 11
are held out until a method has been chosen.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import glob
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skin_select import baseline_s1, oracle  # noqa: E402
from skin_select.cache import ROI_NAMES, build_cache, load_cache  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from skin_select.reference import window_peak_bpm as ref_peak_bpm  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT.parent / "dataset for ipph"
DEVELOPMENT = {3, 5, 8, 12, 13, 14, 15}
MIN_FOUND_FRACTION = 0.95
GAP_FLOOR_DB = 1.0  # smaller ceiling-floor gap means selection is not the bottleneck
WITHIN_BPM = 5.0  # a window counts as "right" when the rate is this close to the PPG
AGREE_BPM = 5.0  # PPG FFT rate and PPG peak-count rate must be this close to be trusted


def locate(dataset_root: Path, subject: int) -> tuple[Path, Path]:
    pattern = str(dataset_root / f"subject{subject}-*" / f"subject{subject}")
    folders = glob.glob(pattern)
    if len(folders) != 1:
        raise FileNotFoundError(f"Expected one folder for {pattern}, found {len(folders)}.")
    folder = Path(folders[0])
    return folder / "vid.avi", folder / "ground_truth.txt"


def cache_check(cache: dict, data: oracle.PatchData) -> dict:
    """Patch sums should reproduce the native-resolution ROI means."""

    found = data.found
    worst = 0.0
    per_roi = {}
    for k, name in enumerate(ROI_NAMES):
        rgb, _ = oracle.combine(data.sum_rgb, data.counts, (data.roi_index == k).astype(float))
        difference = np.abs(rgb[found] - cache["native_mean_rgb"][found, k, :])
        per_roi[name] = float(np.nanmedian(difference))
        worst = max(worst, per_roi[name])
    return {"median_abs_difference_rgb_levels": per_roi, "worst": worst, "passed": worst < 2.0}


def evaluate_subject(subject: int, args, out_dir: Path) -> dict:
    video, truth = locate(args.dataset_root, subject)
    cache_path = args.cache_dir / f"subject{subject}.npz"
    if args.rebuild_cache or not cache_path.is_file():
        print(f"[subject{subject}] building cache from {video.name} ...", flush=True)
        build_cache(video, cache_path)
    cache = load_cache(cache_path)
    data = oracle.build_patches(cache, ROI_NAMES)
    check = cache_check(cache, data)
    print(f"[subject{subject}] cache check: worst median RGB difference "
          f"{check['worst']:.2f} levels -> {'OK' if check['passed'] else 'FAIL'}")

    reference = load_reference(truth)
    windows = oracle.make_windows(data.time, data.fps, args.window, args.step, args.min_start)
    f_ref: list[float | None] = []
    for i0, i1, t0, t1 in windows:
        if np.mean(data.found[i0:i1]) < MIN_FOUND_FRACTION:
            f_ref.append(None)
        else:
            f_ref.append(window_reference_hz(reference, t0, t1))
    usable = [i for i, f in enumerate(f_ref) if f is not None]
    print(f"[subject{subject}] {len(usable)}/{len(windows)} windows usable "
          f"(face found and PPG without gaps)")

    print(f"[subject{subject}] scoring every patch in every window ...", flush=True)
    table = oracle.patch_snr_table(data, windows, f_ref)

    floor_rgb, floor_count = oracle.combine(data.sum_rgb, data.counts, np.ones(table.shape[1]))
    floor_rgb = oracle.fill_gaps(floor_rgb)
    s1_rgb, s1_count = baseline_s1.s1_rgb(cache)
    s1_rgb = oracle.fill_gaps(s1_rgb)

    first, second, straddle = oracle.split_halves(windows, args.min_start, float(data.time[-1]))
    first = [i for i in first if i in usable]
    second = [i for i in second if i in usable]
    selection = {}
    for target, source in ((second, first), (first, second)):
        if not source:
            continue
        weights = oracle.top_patches(table[source], data.valid, args.top_fraction)
        for w in target:
            selection[w] = weights
    chosen = np.mean([w for w in selection.values()], axis=0) if selection else np.zeros(table.shape[1])

    rows = []
    for w in range(len(windows)):
        i0, i1, t0, t1 = windows[w]
        row = {"window": w, "start_s": round(t0, 2), "end_s": round(t1, 2),
               "ref_bpm": None if f_ref[w] is None else round(60 * f_ref[w], 1),
               "in_fold": w in selection}
        if f_ref[w] is not None:
            # Second ruler: count peaks in time. Independent of the FFT, so it
            # also tells us whether the PPG's own FFT peak can be trusted.
            ref_peak = ref_peak_bpm(reference, t0, t1)
            row["ref_fft_bpm"] = round(60 * f_ref[w], 1)
            row["ref_peak_bpm"] = round(ref_peak, 1) if np.isfinite(ref_peak) else None
            row["ref_methods_agree"] = bool(
                np.isfinite(ref_peak) and abs(ref_peak - 60 * f_ref[w]) <= AGREE_BPM)
            for label, rgb in (("floor", floor_rgb), ("s1", s1_rgb)):
                row[f"{label}_snr_db"], row[f"{label}_bpm_error"] = oracle.window_metrics(
                    rgb, i0, i1, data.fps, f_ref[w])
                row[f"{label}_peak_error"] = abs(
                    oracle.window_peak_bpm(rgb, i0, i1, data.fps) - ref_peak)
            if w in selection:
                ceil_rgb, ceil_count = oracle.combine(data.sum_rgb, data.counts, selection[w])
                ceil_rgb = oracle.fill_gaps(ceil_rgb)
                row["ceil_snr_db"], row["ceil_bpm_error"] = oracle.window_metrics(
                    ceil_rgb, i0, i1, data.fps, f_ref[w])
                row["ceil_peak_error"] = abs(
                    oracle.window_peak_bpm(ceil_rgb, i0, i1, data.fps) - ref_peak)
                row["ceil_pixels"] = int(np.nanmedian(ceil_count[i0:i1]))
            row["floor_pixels"] = int(np.nanmedian(floor_count[i0:i1]))
            row["s1_pixels"] = int(np.nanmedian(s1_count[i0:i1]))
        rows.append(row)

    def column(key, only_fold=True):
        return np.array([r.get(key, np.nan) for r in rows if (r["in_fold"] or not only_fold)],
                        dtype=float)

    comparable = np.array([r["in_fold"] and all(
        np.isfinite(r.get(k, np.nan)) for k in ("floor_snr_db", "s1_snr_db", "ceil_snr_db"))
        for r in rows])
    pick = lambda key: np.array([r.get(key, np.nan) for r in rows], dtype=float)[comparable]
    med = {k: float(np.median(pick(f"{k}_snr_db"))) if comparable.any() else float("nan")
           for k in ("floor", "s1", "ceil")}
    gap = med["ceil"] - med["floor"]
    closed = {k: (med[k] - med["floor"]) / gap if gap > 0 else float("nan") for k in ("s1",)}

    def within(key: str) -> dict:
        """Share of windows whose rate is within 5 BPM, and how many were measurable."""
        out = {}
        for k in ("floor", "s1", "ceil"):
            values = pick(f"{k}_{key}")
            measurable = values[np.isfinite(values)]
            out[k] = {"within_5": float(np.mean(measurable <= WITHIN_BPM)) if measurable.size else None,
                      "measurable": int(measurable.size), "of": int(values.size)}
        return out

    usable_rows = [r for r in rows if "ref_methods_agree" in r]
    agreement = float(np.mean([r["ref_methods_agree"] for r in usable_rows])) if usable_rows else None
    summary = {
        "subject": subject,
        "windows_total": len(windows),
        "windows_usable": len(usable),
        "windows_scored": int(comparable.sum()),
        "straddling_windows_left_out": len(straddle),
        "median_snr_db": med,
        "ceiling_minus_floor_db": gap,
        "s1_gap_closed": closed["s1"],
        "median_bpm_error": {k: float(np.median(pick(f"{k}_bpm_error"))) if comparable.any()
                             else float("nan") for k in ("floor", "s1", "ceil")},
        "within_5_bpm_fft": within("bpm_error"),
        "within_5_bpm_peak_count": within("peak_error"),
        "ppg_fft_vs_peak_count_agree_fraction": agreement,
        "median_peak_error": {k: float(np.nanmedian(pick(f"{k}_peak_error"))) if comparable.any()
                              else float("nan") for k in ("floor", "s1", "ceil")},
        "median_pixels": {"floor": float(np.median(pick("floor_pixels"))) if comparable.any() else None,
                          "s1": float(np.median(pick("s1_pixels"))) if comparable.any() else None,
                          "ceil": float(np.median(pick("ceil_pixels"))) if comparable.any() else None},
        "cache_check": check,
        "case_c": bool(np.isfinite(gap) and gap < GAP_FLOOR_DB),
    }

    subject_dir = out_dir / f"subject{subject}"
    subject_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(subject_dir / "windows.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(subject_dir / "patch_snr.npz", table=table, chosen=chosen,
                        roi_index=data.roi_index, row=data.row, col=data.col, valid=data.valid)
    (subject_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    draw_maps(subject, cache, data, table, chosen, subject_dir / "patch_map.png")
    return summary


def draw_maps(subject, cache, data, table, chosen, path):
    mean_snr = np.where(data.valid, np.nanmean(table, axis=0), np.nan) if np.isfinite(table).any() \
        else np.full(table.shape[1], np.nan)
    finite = mean_snr[np.isfinite(mean_snr)]
    vmin, vmax = (np.percentile(finite, 2), np.percentile(finite, 98)) if finite.size else (-10, 5)
    found_index = np.flatnonzero(cache["found"])
    middle = found_index[len(found_index) // 2]

    figure, axes = plt.subplots(3, len(ROI_NAMES), figsize=(11, 8.5),
                                gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for k, name in enumerate(ROI_NAMES):
        rows_, cols_ = data.roi_grid[k]
        member = data.roi_index == k

        def to_grid(values):
            grid = np.full((rows_, cols_), np.nan)
            grid[data.row[member], data.col[member]] = values[member]
            return grid

        crop = cache[f"{name}_crops"][middle][..., ::-1]
        axes[0, k].imshow(crop, interpolation="nearest")
        axes[0, k].set_title(f"{name}\n(middle frame)", fontsize=10)
        image = axes[1, k].imshow(to_grid(mean_snr), cmap="viridis", vmin=vmin, vmax=vmax,
                                  interpolation="nearest")
        axes[1, k].set_title("mean patch SNR (dB)", fontsize=10)
        axes[2, k].imshow(to_grid(chosen), cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
        axes[2, k].set_title("picked as top 30%", fontsize=10)
        for row in (0, 1, 2):
            axes[row, k].set_xticks([])
            axes[row, k].set_yticks([])
    figure.colorbar(image, ax=axes[1, :], shrink=0.8, label="SNR (dB)")
    figure.suptitle(f"Subject {subject}: where the pulse is (dark = weak, bright = strong)")
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)


def thai_report(summaries: list[dict], args) -> str:
    lines = [
        "# ผลขั้น 1–2: พื้นและเพดาน",
        "",
        f"วันที่รัน: {datetime.now():%Y-%m-%d %H:%M} · หน้าต่าง {args.window:.0f} วินาที เลื่อนทีละ "
        f"{args.step:.0f} วินาที · เลือกช่องจากครึ่งหนึ่งของคลิป วัดผลบนอีกครึ่ง",
        "",
        "**อ่านอย่างไร:** SNR (เดซิเบล) ยิ่งสูงแปลว่าชีพจรชัดกว่าสิ่งรบกวน · พื้น = ใช้ทุกพิกเซลในกรอบ · "
        "เพดาน = ใช้ 30% ของช่องที่ดีที่สุด · S1 = เกณฑ์สีเดิมของระบบ",
        "",
        "| คน | หน้าต่างที่วัดได้ | พื้น | S1 (เดิม) | เพดาน | เพดาน−พื้น | S1 ปิดช่องว่าง | ผล |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        m = s["median_snr_db"]
        closed = s["s1_gap_closed"]
        verdict = "แบบ C: ช่องว่างแคบ" if s["case_c"] else "มีที่ให้พัฒนา"
        lines.append(
            f"| {s['subject']} | {s['windows_scored']} | {m['floor']:.1f} | {m['s1']:.1f} | "
            f"{m['ceil']:.1f} | {s['ceiling_minus_floor_db']:.1f} | "
            f"{'-' if not np.isfinite(closed) else f'{closed*100:.0f}%'} | {verdict} |")
    lines += [
        "",
        "ค่าในตารางเป็นค่ามัธยฐานของ SNR (dB) ข้ามหน้าต่างของคนนั้น "
        f"ถ้าเพดาน−พื้นน้อยกว่า {GAP_FLOOR_DB:.0f} dB ถือว่าการเลือกพิกเซลไม่ใช่คอขวด "
        "SNR เป็นไม้บรรทัดหลัก ไม้บรรทัดด้านล่างเป็นตัวประกอบ ไม่รวมเป็นคะแนนเดียว",
        "",
        "## ไม้บรรทัดประกอบ (เทียบกับ PPG เท่านั้น)",
        "",
        f"แต่ละช่องคือ **เปอร์เซ็นต์ของหน้าต่างที่อัตราผิดไม่เกิน {WITHIN_BPM:.0f} BPM** "
        "(ตัวเลขในวงเล็บคือจำนวนที่วัดได้/จำนวนหน้าต่าง)",
        "",
        "| คน | วิธี | FFT เทียบ PPG-FFT | นับยอดเทียบ PPG-นับยอด | PPG: FFT กับนับยอดตรงกัน |",
        "|---|---|---:|---:|---:|",
    ]

    def cell(entry):
        if entry["within_5"] is None:
            return "-"
        return f"{entry['within_5']*100:.0f}% ({entry['measurable']}/{entry['of']})"

    names = {"floor": "พื้น", "s1": "S1", "ceil": "เพดาน"}
    for s in summaries:
        agree = s["ppg_fft_vs_peak_count_agree_fraction"]
        for k in ("floor", "s1", "ceil"):
            lines.append(
                f"| {s['subject']} | {names[k]} | {cell(s['within_5_bpm_fft'][k])} | "
                f"{cell(s['within_5_bpm_peak_count'][k])} | "
                f"{'' if k != 'floor' or agree is None else f'{agree*100:.0f}%'} |")
    lines += [
        "",
        "คอลัมน์สุดท้ายบอกว่า PPG เองเชื่อถือได้แค่ไหน: ถ้า FFT กับการนับยอดของ PPG ตรงกันน้อย "
        "แปลว่ารูปคลื่น PPG ของคนนั้นกำกวม ผลของทุกวิธีในคนนั้นต้องอ่านอย่างระวัง",
        "",
        "## ข้อจำกัด",
        "- หน้าต่างต่อคนมีไม่มาก (ต่ำกว่า 10) และซ้อนกันบางส่วน ตัวเลขรายคนจึงหยาบ",
        "- เวลาของวิดีโอกับ PPG ยังไม่ยืนยันว่าตรงกันเป๊ะ SNR ดูความถี่จึงไม่ไวต่อเรื่องนี้เท่ารูปคลื่น",
        "- crop ถูกย่อ/ขยายให้ขนาดคงที่ จุดเดียวกันในกริดอาจเหลื่อมเล็กน้อยเมื่อหน้าขยับ",
        "- S1 รันบน crop ที่ย่อแล้ว ใกล้เคียงแต่ไม่ตรงกับ run_ippg.py เป๊ะ",
        "- เพดานใช้ mask คงที่ และต้องรู้ PPG จึงเอาไปใช้งานจริงไม่ได้",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", default=[5, 8, 12, 13, 14, 15])
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select" / "cache")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select")
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--step", type=float, default=5.0)
    parser.add_argument("--min-start", type=float, default=3.0)
    parser.add_argument("--top-fraction", type=float, default=0.30)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    blocked = set(args.subjects) - DEVELOPMENT
    if blocked:
        raise SystemExit(f"Subjects {sorted(blocked)} are held out; use only {sorted(DEVELOPMENT)}.")

    out_dir = args.out_root / f"step2_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path(__file__).resolve().parent.glob("*.py"))
    config = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    summaries = [evaluate_subject(s, args, out_dir) for s in args.subjects]
    (out_dir / "RESULT.md").write_text(thai_report(summaries, args), encoding="utf-8")
    print(f"\nResults: {out_dir}")
    for s in summaries:
        m = s["median_snr_db"]
        print(f"subject{s['subject']}: floor {m['floor']:.1f}  S1 {m['s1']:.1f}  "
              f"ceiling {m['ceil']:.1f} dB  (gap {s['ceiling_minus_floor_db']:.1f} dB, "
              f"{s['windows_scored']} windows)")


if __name__ == "__main__":
    main()
