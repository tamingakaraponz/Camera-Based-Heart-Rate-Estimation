"""Quick, rough race of skin-selection candidates on the development subjects.

    python ippg/skin_select/quick_race.py              # subjects 5 and 8
    python ippg/skin_select/quick_race.py --subjects 5

Needs the caches built by run_step2.py.  Scores are against the PPG only.
Thresholds are first guesses.  This is a screening round, not a final test.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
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
from skin_select import methods, oracle  # noqa: E402
from skin_select.cache import ROI_NAMES, load_cache  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from skin_select.reference import window_peak_bpm as ref_peak_bpm  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT.parent / "dataset for ipph"
DEVELOPMENT = {3, 5, 8, 12, 13, 14, 15}
FILTER_SETS = [(), ("F1",), ("F2",), ("F1", "F2"), ("F4", "F1", "F2")]
WIN_S, STEP_S, MIN_START_S = 10.0, 5.0, 3.0
WIN_DELTA_DB = 1.0
TIME_BUDGET_MS = 10.0
W1_KEEP_FRACTION = 0.5


def candidate_name(base: str, filters: tuple) -> str:
    return base + "".join("+" + f for f in filters)


def self_quality(rgb: np.ndarray, fps: float) -> float:
    """How pulse-like a trace looks on its own, without any reference: the share
    of in-band power sitting within 0.1 Hz of its own strongest frequency."""
    try:
        pulse = oracle.pulse_from_rgb(rgb, fps)
    except ValueError:
        return float("nan")
    frequencies, power = oracle.spectrum_of(pulse, fps)
    band = (frequencies >= oracle.LOW_HZ) & (frequencies <= oracle.HIGH_HZ)
    if power[band].sum() <= 0:
        return float("nan")
    peak = frequencies[band][np.argmax(power[band])]
    near = band & (np.abs(frequencies - peak) <= 0.1)
    return float(power[near].sum() / power[band].sum())


def w1_weights(data: oracle.PatchData, i0: int, i1: int) -> np.ndarray | None:
    """Weights from the PREVIOUS window only, so nothing from the future leaks in."""
    shift = int(round(STEP_S * data.fps))
    if i0 - shift < 0:
        return None
    quality = np.full(data.sum_rgb.shape[1], np.nan)
    for p in np.flatnonzero(data.valid):
        single = np.zeros(data.sum_rgb.shape[1])
        single[p] = 1.0
        rgb, _ = oracle.combine(data.sum_rgb[i0 - shift:i1 - shift],
                                data.counts[i0 - shift:i1 - shift], single)
        quality[p] = self_quality(oracle.fill_gaps(rgb), data.fps)
    ranked = np.flatnonzero(np.isfinite(quality))
    if ranked.size < 4:
        return None
    keep = max(1, int(round(W1_KEEP_FRACTION * ranked.size)))
    weights = np.zeros_like(quality)
    weights[ranked[np.argsort(quality[ranked])[::-1][:keep]]] = 1.0
    return weights


def time_components(cache: dict, frames: int = 300) -> dict:
    """Rough milliseconds per frame of each building block (this CPU, one run)."""
    sub = {k: (v[:frames] if isinstance(v, np.ndarray) and v.shape[:1] == cache["time"].shape else v)
           for k, v in cache.items()}
    start = clock.perf_counter()
    feats = {n: methods.features(sub[f"{n}_crops"]) for n in ROI_NAMES}
    out = {"features": (clock.perf_counter() - start) * 1000 / frames}
    for name, fn in {**methods.CLASSIFIERS, **methods.FILTERS}.items():
        start = clock.perf_counter()
        fn(sub, feats)
        out[name] = (clock.perf_counter() - start) * 1000 / frames
    return out


def run_subject(subject: int, args, out_dir: Path) -> pd.DataFrame:
    cache = load_cache(args.cache_dir / f"subject{subject}.npz")
    data = oracle.build_patches(cache, ROI_NAMES)
    folder = Path(glob.glob(str(args.dataset_root / f"subject{subject}-*" / f"subject{subject}"))[0])
    reference = load_reference(folder / "ground_truth.txt")

    windows = oracle.make_windows(data.time, data.fps, WIN_S, STEP_S, MIN_START_S)
    f_ref = [window_reference_hz(reference, w[2], w[3]) if np.mean(data.found[w[0]:w[1]]) >= 0.95
             else None for w in windows]
    ref_peak = [ref_peak_bpm(reference, w[2], w[3]) if f is not None else None
                for w, f in zip(windows, f_ref)]
    usable = [i for i, f in enumerate(f_ref) if f is not None]
    print(f"[subject{subject}] {len(usable)}/{len(windows)} windows usable", flush=True)

    feats = {n: methods.features(cache[f"{n}_crops"]) for n in ROI_NAMES}
    base = {k: fn(cache, feats) for k, fn in methods.CLASSIFIERS.items()}
    removal = {k: fn(cache, feats) for k, fn in methods.FILTERS.items()}
    total_pixels = sum((cache[f"{n}_geom"] > 0).sum(axis=(1, 2)) for n in ROI_NAMES).astype(float)
    timing = time_components(cache)

    series = {}
    for b in methods.CLASSIFIERS:
        for filters in FILTER_SETS:
            masks = methods.build_candidate(base[b], [removal[f] for f in filters])
            rgb, count = methods.masked_rgb(cache, masks)
            series[candidate_name(b, filters)] = (oracle.fill_gaps(rgb), count / total_pixels,
                                                  timing["features"] + timing[b] + sum(timing[f] for f in filters))

    rows = []
    for name, (rgb, kept, ms) in series.items():
        for w in usable:
            i0, i1, t0, t1 = windows[w]
            snr, err = oracle.window_metrics(rgb, i0, i1, data.fps, f_ref[w])
            peak = abs(oracle.window_peak_bpm(rgb, i0, i1, data.fps) - ref_peak[w])
            rows.append({"subject": subject, "method": name, "window": w, "start_s": round(t0, 1),
                         "snr_db": snr, "fft_error": err, "peak_error": peak,
                         "kept_fraction": float(np.median(kept[i0:i1])), "ms_per_frame": ms})

    print(f"[subject{subject}] W1 (weights from previous window) ...", flush=True)
    for w in usable:
        i0, i1, t0, t1 = windows[w]
        weights = w1_weights(data, i0, i1)
        if weights is None:
            continue
        rgb, count = oracle.combine(data.sum_rgb[i0:i1], data.counts[i0:i1], weights)
        full = np.full((data.time.size, 3), np.nan)
        full[i0:i1] = oracle.fill_gaps(rgb)
        snr, err = oracle.window_metrics(full, i0, i1, data.fps, f_ref[w])
        peak = abs(oracle.window_peak_bpm(full, i0, i1, data.fps) - ref_peak[w])
        rows.append({"subject": subject, "method": "W1 (S0 patches, top 50%)", "window": w,
                     "start_s": round(t0, 1), "snr_db": snr, "fft_error": err, "peak_error": peak,
                     # combine() already returned counts for just this window
                     "kept_fraction": float(np.median(count / total_pixels[i0:i1])),
                     "ms_per_frame": float("nan")})

    frame = pd.DataFrame(rows)
    sub_dir = out_dir / f"subject{subject}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(sub_dir / "race_windows.csv", index=False)
    draw_gallery(subject, cache, base, removal, sub_dir / "mask_gallery.png")
    return frame


def draw_gallery(subject, cache, base, removal, path):
    middle = int(np.flatnonzero(cache["found"])[np.flatnonzero(cache["found"]).size // 2])
    panels = [("crop", None), ("S0 all", base["S0"]), ("S1 adaptive", base["S1"]),
              ("S2 fixed box", base["S2"]), ("S3 cheek colour", base["S3"]),
              ("F1 glare (removed)", removal["F1"]), ("F2 hair/shadow (removed)", removal["F2"]),
              ("F4-lite edge (removed)", removal["F4"])]
    fig, axes = plt.subplots(len(ROI_NAMES), len(panels), figsize=(15, 5.6))
    for r, roi in enumerate(ROI_NAMES):
        crop = cache[f"{roi}_crops"][middle][..., ::-1]
        for c, (title, masks) in enumerate(panels):
            ax = axes[r, c]
            if masks is None:
                ax.imshow(crop, interpolation="nearest")
            else:
                shown = crop.copy()
                inside = cache[f"{roi}_geom"][middle] > 0
                flagged = masks[roi][middle]
                dim = ~flagged if title.endswith("(removed)") else flagged
                shown[~dim & inside] = (shown[~dim & inside] * 0.25).astype(np.uint8)
                shown[~inside] = 0
                ax.imshow(shown, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
    fig.suptitle(f"Subject {subject}: bright = kept, dark = dropped (middle frame)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarise(frames: pd.DataFrame) -> pd.DataFrame:
    """Per subject and method: paired change in SNR against S1, plus the side rulers."""
    pieces = []
    for subject, group in frames.groupby("subject"):
        baseline = group[group.method == "S1"].set_index("window")["snr_db"]
        for method, g in group.groupby("method"):
            g = g.set_index("window")
            both = g.join(baseline.rename("s1_snr"), how="inner").dropna(subset=["snr_db", "s1_snr"])
            pieces.append({
                "subject": subject, "method": method, "windows": len(both),
                "median_snr_db": g.snr_db.median(),
                "median_delta_vs_S1_db": float((both.snr_db - both.s1_snr).median()) if len(both) else np.nan,
                "windows_better_than_S1": int((both.snr_db > both.s1_snr).sum()),
                "within5_fft_pct": 100 * float((g.fft_error.dropna() <= 5).mean()),
                "within5_peak_pct": 100 * float((g.peak_error.dropna() <= 5).mean()),
                "kept_pixels_pct": 100 * g.kept_fraction.median(),
                "ms_per_frame": g.ms_per_frame.median(),
            })
    return pd.DataFrame(pieces)


def draw_chart(summary: pd.DataFrame, path):
    subjects = sorted(summary.subject.unique())
    order = (summary.groupby("method").median_delta_vs_S1_db.mean().sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(10, 0.34 * len(order) + 1.8))
    height = 0.8 / len(subjects)
    colours = ["#2a78d6", "#eb6834", "#1baf7a"]
    for k, s in enumerate(subjects):
        values = [summary[(summary.subject == s) & (summary.method == m)].median_delta_vs_S1_db.iloc[0]
                  for m in order]
        ax.barh(np.arange(len(order)) + k * height, values, height=height * 0.9,
                color=colours[k % 3], label=f"Subject {s}")
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.axvline(WIN_DELTA_DB, color="#1baf7a", lw=0.8, ls="--")
    ax.text(WIN_DELTA_DB, len(order) + 0.2, "+1 dB bar", fontsize=8, color="#1baf7a")
    ax.set_yticks(np.arange(len(order)) + height * (len(subjects) - 1) / 2)
    ax.set_yticklabels(order, fontsize=8)
    ax.set_xlabel("median SNR change vs S1 (dB); right of 0 = better than current")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def thai_report(summary: pd.DataFrame, timing_note: str) -> str:
    subjects = sorted(summary.subject.unique())
    combined = summary.groupby("method").agg(
        mean_delta=("median_delta_vs_S1_db", "mean"),
        min_delta=("median_delta_vs_S1_db", "min"),
        ms=("ms_per_frame", "max"), kept=("kept_pixels_pct", "mean")).sort_values("mean_delta", ascending=False)
    lines = ["# ผลแข่งเร็ว (คัดกรองหยาบ)", "",
             f"วันที่รัน {datetime.now():%Y-%m-%d %H:%M} · กลุ่มพัฒนา: Subject {', '.join(map(str, subjects))} · "
             "เทียบกับ PPG เท่านั้น · เกณฑ์ชนะ: SNR มัธยฐานดีกว่า S1 อย่างน้อย +1 dB ในทุกคน และเวลา ≤ 10 ms ต่อเฟรม", "",
             "| อันดับ | วิธี | ΔSNR เฉลี่ย (dB) | แย่สุดในแต่ละคน | พิกเซลที่เก็บ | ms/เฟรม | ผ่านเกณฑ์ |",
             "|---:|---|---:|---:|---:|---:|---|"]
    for rank, (method, row) in enumerate(combined.iterrows(), 1):
        passed = row.min_delta >= WIN_DELTA_DB and (np.isnan(row.ms) or row.ms <= TIME_BUDGET_MS)
        ms = "-" if np.isnan(row.ms) else f"{row.ms:.1f}"
        lines.append(f"| {rank} | {method} | {row.mean_delta:+.1f} | {row.min_delta:+.1f} | "
                     f"{row.kept:.0f}% | {ms} | {'ผ่าน' if passed else '-'} |")
    lines += ["", "ΔSNR คือค่ามัธยฐานของผลต่างรายหน้าต่างเทียบ S1 (วิธีเดิมของระบบ) ค่าบวกคือดีกว่า",
              "", "## ตัวประกอบ (รายคน)", "",
              "| คน | วิธี | หน้าต่าง | SNR มัธยฐาน | ดีกว่า S1 กี่หน้าต่าง | ผิด ≤5 BPM (FFT) | ผิด ≤5 BPM (นับยอด) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    top = list(combined.index[:6]) + ["S0", "S1"]
    for s in subjects:
        for m in dict.fromkeys(top):
            r = summary[(summary.subject == s) & (summary.method == m)].iloc[0]
            lines.append(f"| {s} | {m} | {r.windows} | {r.median_snr_db:.1f} | {r.windows_better_than_S1} | "
                         f"{r.within5_fft_pct:.0f}% | {r.within5_peak_pct:.0f}% |")
    lines += ["", "## ข้อจำกัด",
              "- คัดกรองหยาบ: เกณฑ์ทุกตัวเป็นค่าเดาครั้งแรก ไม่ได้ปรับ และใช้ได้กับสองคนที่แทบไม่มีผมบัง",
              "- F4 ในที่นี้คือ F4-lite (หดขอบ polygon 5 พิกเซล) ไม่ใช่วิธีของ Wong ที่ใช้มุมจาก landmark",
              "- ยังไม่ได้ทดสอบ BiSeNet (S5) และ MediaPipe Multiclass (S4) เพราะต้องรันบนภาพเต็ม ไม่ใช่ crop ที่ cache ไว้",
              "- W1 ใช้เฉพาะหน้าต่างก่อนหน้า (ไม่ใช้ PPG) จึงข้ามหน้าต่างแรก",
              f"- เวลา: {timing_note}",
              "- กับสองคน หน้าต่างต่อคนไม่ถึง 12 และซ้อนกันบางส่วน อย่าอ่านทศนิยมเกินจริง"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", default=[5, 8, 12, 13, 14, 15])
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select" / "cache")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select")
    args = parser.parse_args()
    blocked = set(args.subjects) - DEVELOPMENT
    if blocked:
        raise SystemExit(f"Subjects {sorted(blocked)} are held out.")

    out_dir = args.out_root / f"quick_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = pd.concat([run_subject(s, args, out_dir) for s in args.subjects], ignore_index=True)
    summary = summarise(frames)
    summary.to_csv(out_dir / "summary.csv", index=False)
    draw_chart(summary, out_dir / "delta_vs_S1.png")
    note = ("ms/เฟรมวัดครั้งเดียวบนเครื่องนี้ รวมคำนวณ feature + classifier + filter บนเฟรมละ 3 ROI "
            "ไม่รวมการหา POS/FFT")
    (out_dir / "RESULT.md").write_text(thai_report(summary, note), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        "subjects": args.subjects, "filter_sets": FILTER_SETS, "window_s": WIN_S, "step_s": STEP_S,
        "thresholds": {k: getattr(methods, k) for k in (
            "GLARE_SATURATION_MAX", "GLARE_VALUE_MIN", "DARK_VALUE_MAX", "TEXTURE_LAPLACIAN_MIN",
            "EDGE_ERODE_PIXELS", "CHEEK_CHROMA_HALF_WIDTH")}}, indent=2), encoding="utf-8")
    print(f"\nResults: {out_dir}")


if __name__ == "__main__":
    main()
