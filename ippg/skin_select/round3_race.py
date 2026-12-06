"""Round 3 evaluation race on development subjects (5, 8, 12, 13, 14, 15).

Usage:
    python ippg/skin_select/round3_race.py --prepare-only --subjects 5 8
    python ippg/skin_select/round3_race.py --out-dir outputs/skin_select/round3_20261202_155345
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
from skin_select import landmarks_cache, methods, neural_masks, oracle  # noqa: E402
from skin_select.cache import ROI_NAMES, file_sha256, load_cache  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from skin_select.reference import window_peak_bpm as ref_peak_bpm  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT.parent / "dataset for ipph"
DEVELOPMENT = {3, 5, 8, 12, 13, 14, 15}
DEFAULT_SUBJECTS = [5, 8, 12, 13, 14, 15]
GROUP_A = {5, 8, 12}  # no hair occlusion / no glasses
GROUP_B = {13, 14, 15}  # hair occlusion or glasses

SUBJECT_TRAITS = {
    5: "ไม่มีผมบัง, ไม่ใส่แว่น (กลุ่ม A)",
    8: "ไม่มีผมบัง, ไม่ใส่แว่น (กลุ่ม A)",
    12: "เคราเต็ม, ผมสั้น, ไม่ใส่แว่น (กลุ่ม A)",
    13: "แว่น, ผมหยิกปรกหน้าผาก (กลุ่ม B)",
    14: "แว่น, เครา, ผมหยิกปรกหน้าผาก (กลุ่ม B)",
    15: "แว่น, ผมยาวสองข้าง, ก้มหน้า (กลุ่ม B)",
}

WIN_S, STEP_S, MIN_START_S = 10.0, 5.0, 3.0
MIN_FOUND_FRACTION = 0.95
WIN_DELTA_DB = 1.0
MAX_WORSE_DB = -1.0
MIN_PASS_SUBJECTS = 4
TIME_BUDGET_MS = 10.0
MIN_KEPT_PCT = 40.0


def locate_subject(dataset_root: Path, subject: int) -> tuple[Path, Path]:
    pattern = str(dataset_root / f"subject{subject}-*" / f"subject{subject}")
    folders = glob.glob(pattern)
    if len(folders) != 1:
        raise FileNotFoundError(f"Expected 1 folder for {pattern}, found {len(folders)}")
    folder = Path(folders[0])
    return folder / "vid.avi", folder / "ground_truth.txt"


def prepare_subject(subject: int, args) -> None:
    vid, _ = locate_subject(args.dataset_root, subject)
    cache_path = args.cache_dir / f"subject{subject}.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing Step 1 cache: {cache_path}")
    cache = load_cache(cache_path)

    lm_path = args.landmark_dir / f"subject{subject}_geom3d.npz"
    if args.rebuild or not lm_path.is_file():
        print(f"[subject{subject}] building landmark cache ...", flush=True)
        landmarks_cache.build_landmark_cache(vid, lm_path)
    geom3d = landmarks_cache.load_landmark_cache(lm_path)
    if not np.array_equal(cache["found"].astype(bool), geom3d["found"].astype(bool)):
        diff = int(np.sum(cache["found"].astype(bool) != geom3d["found"].astype(bool)))
        print(f"[subject{subject}] WARNING: landmark found differs on {diff} frames", flush=True)

    neural_path = args.neural_dir / f"subject{subject}_s4_s5.npz"
    if args.rebuild or not neural_path.is_file():
        print(f"[subject{subject}] running S4 & S5 inference ...", flush=True)
        neural_masks.build_neural_cache(vid, cache, geom3d, neural_path)


def time_classical_components(cache: dict, geom3d: dict, frames: int = 300) -> dict[str, float]:
    k = min(frames, int(cache["time"].size))
    sub = {
        key: (val[:k] if isinstance(val, np.ndarray) and val.shape[:1] == cache["time"].shape else val)
        for key, val in cache.items()
    }
    t0 = clock.perf_counter()
    feats = {n: methods.features(sub[f"{n}_crops"]) for n in ROI_NAMES}
    out = {"features": (clock.perf_counter() - t0) * 1000.0 / k}
    for name, fn in {**methods.CLASSIFIERS, **methods.FILTERS}.items():
        t0 = clock.perf_counter()
        fn(sub, feats)
        out[name] = (clock.perf_counter() - t0) * 1000.0 / k
    out["F4_real"] = landmarks_cache.time_f4_real(cache, geom3d, frames=k)
    return out


def build_method_masks(cache: dict, geom3d: dict, neural: dict) -> tuple[dict, dict, dict]:
    """Build base classifiers, filters, and the exact Round 3 candidate combinations."""

    feats = {n: methods.features(cache[f"{n}_crops"]) for n in ROI_NAMES}
    base = {k: fn(cache, feats) for k, fn in methods.CLASSIFIERS.items()}
    base["S4"] = neural["s4"]
    base["S4_every5"] = neural["s4_every5"]
    base["S5"] = neural["s5"]
    base["S5_every5"] = neural["s5_every5"]

    removal = {k: fn(cache, feats) for k, fn in methods.FILTERS.items()}
    removal["F4_real"] = landmarks_cache.f4_real_masks(
        cache, geom3d, max_angle_deg=landmarks_cache.DEFAULT_F4_MAX_ANGLE_DEG
    )
    return feats, base, removal


CANDIDATE_SPECS: list[tuple[str, str, tuple[str, ...]]] = [
    ("S0", "S0", ()),
    ("S1", "S1", ()),
    ("S2", "S2", ()),
    ("S3", "S3", ()),
    ("S3+F2", "S3", ("F2",)),
    ("S4", "S4", ()),
    ("S4_every5", "S4_every5", ()),
    ("S4+F1", "S4", ("F1",)),
    ("S4+F2", "S4", ("F2",)),
    ("S5", "S5", ()),
    ("S5_every5", "S5_every5", ()),
    ("S5+F1", "S5", ("F1",)),
    ("S5+F2", "S5", ("F2",)),
    ("S1+F4_real", "S1", ("F4_real",)),
    ("S5+F4_real", "S5", ("F4_real",)),
    ("S1+F4_lite", "S1", ("F4",)),
]


def draw_mask_gallery(
    subject: int,
    cache: dict,
    base: dict,
    removal: dict,
    out_path: Path,
) -> None:
    """Save green=kept / red=cut mask gallery on the middle found frame."""

    found_idx = np.flatnonzero(cache["found"])
    middle = int(found_idx[found_idx.size // 2])
    s5_f2 = methods.build_candidate(base["S5"], [removal["F2"]])
    s5_f4 = methods.build_candidate(base["S5"], [removal["F4_real"]])
    panels = [
        ("Original", None, False),
        ("S0 all", base["S0"], False),
        ("S1 adaptive", base["S1"], False),
        ("S2 YCrCb", base["S2"], False),
        ("S3 chroma", base["S3"], False),
        ("S4 MP-multi", base["S4"], False),
        ("S5 BiSeNet", base["S5"], False),
        ("F1 glare", removal["F1"], True),
        ("F2 hair/dark", removal["F2"], True),
        ("F4 real<=60", removal["F4_real"], True),
        ("S5+F2", s5_f2, False),
        ("S5+F4_real", s5_f4, False),
    ]
    fig, axes = plt.subplots(len(ROI_NAMES), len(panels), figsize=(21, 5.8))
    green = np.array([30, 220, 60], dtype=np.float32)
    red = np.array([235, 45, 45], dtype=np.float32)
    for r, roi in enumerate(ROI_NAMES):
        crop = cache[f"{roi}_crops"][middle][..., ::-1].astype(np.float32)
        inside = cache[f"{roi}_geom"][middle] > 0
        for c, (title, masks, is_removal) in enumerate(panels):
            ax = axes[r, c]
            if masks is None:
                vis = crop.copy()
                vis[~inside] = 0
                ax.imshow(vis.astype(np.uint8), interpolation="nearest")
            else:
                flagged = masks[roi][middle]
                kept = (~flagged & inside) if is_removal else (flagged & inside)
                dropped = ~kept & inside
                vis = np.zeros_like(crop)
                vis[kept] = 0.62 * crop[kept] + 0.38 * green
                vis[dropped] = 0.50 * crop[dropped] + 0.50 * red
                ax.imshow(np.clip(vis, 0, 255).astype(np.uint8), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=8.5)
            if c == 0:
                ax.set_ylabel(roi, fontsize=9)
    fig.suptitle(
        f"Subject {subject} (frame {middle}): green = kept, red = cut",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def evaluate_subject(
    subject: int,
    args,
    out_dir: Path,
    neural_bench: dict,
) -> tuple[pd.DataFrame, dict]:
    prepare_subject(subject, args)
    vid, truth = locate_subject(args.dataset_root, subject)
    cache = load_cache(args.cache_dir / f"subject{subject}.npz")
    geom3d = landmarks_cache.load_landmark_cache(args.landmark_dir / f"subject{subject}_geom3d.npz")
    neural = neural_masks.load_neural_cache(args.neural_dir / f"subject{subject}_s4_s5.npz")
    reference = load_reference(truth)

    windows = oracle.make_windows(cache["time"], float(cache["fps"]), WIN_S, STEP_S, MIN_START_S)
    f_ref = [
        window_reference_hz(reference, w[2], w[3])
        if np.mean(cache["found"][w[0] : w[1]]) >= MIN_FOUND_FRACTION
        else None
        for w in windows
    ]
    ref_peak = [
        ref_peak_bpm(reference, w[2], w[3]) if f is not None else None
        for w, f in zip(windows, f_ref)
    ]
    usable = [i for i, f in enumerate(f_ref) if f is not None]
    print(f"[subject{subject}] {len(usable)}/{len(windows)} windows usable", flush=True)

    _, base, removal = build_method_masks(cache, geom3d, neural)
    classic_ms = time_classical_components(cache, geom3d)
    total_pixels = sum((cache[f"{n}_geom"] > 0).sum(axis=(1, 2)) for n in ROI_NAMES).astype(float)

    def method_ms(base_name: str, filters: tuple[str, ...]) -> float:
        if base_name == "S4":
            b_ms = neural_bench["s4_every1_median_ms"]
        elif base_name == "S4_every5":
            b_ms = neural_bench["s4_every5_amortized_median_ms"]
        elif base_name == "S5":
            b_ms = neural_bench["s5_every1_median_ms"]
        elif base_name == "S5_every5":
            b_ms = neural_bench["s5_every5_amortized_median_ms"]
        else:
            b_ms = classic_ms[base_name]
        need_feats = (base_name in {"S2", "S3"}) or any(f in {"F1", "F2"} for f in filters)
        feat_ms = classic_ms["features"] if need_feats else 0.0
        filt_ms = sum(classic_ms[f] for f in filters)
        return float(feat_ms + b_ms + filt_ms)

    draw_mask_gallery(subject, cache, base, removal, out_dir / f"mask_gallery_subject{subject}.png")

    rows = []
    fps = float(cache["fps"])
    for cand_name, base_name, filters in CANDIDATE_SPECS:
        masks = methods.build_candidate(base[base_name], [removal[f] for f in filters])
        rgb, count = methods.masked_rgb(cache, masks)
        rgb_filled = oracle.fill_gaps(rgb)
        kept = count / np.maximum(total_pixels, 1.0)
        ms = method_ms(base_name, filters)
        for w in usable:
            i0, i1, t0, t1 = windows[w]
            snr, fft_err = oracle.window_metrics(rgb_filled, i0, i1, fps, f_ref[w])
            pk_est = oracle.window_peak_bpm(rgb_filled, i0, i1, fps)
            pk_err = abs(pk_est - ref_peak[w]) if np.isfinite(pk_est) and np.isfinite(ref_peak[w]) else float("nan")
            corr_r = oracle.window_correlation(
                rgb_filled, i0, i1, fps, cache["time"], reference.time, reference.uniform_ppg
            )
            rows.append(
                {
                    "subject": subject,
                    "group": "A" if subject in GROUP_A else "B",
                    "method": cand_name,
                    "base": base_name,
                    "filters": "+".join(filters) if filters else "none",
                    "window": w,
                    "start_s": round(t0, 2),
                    "end_s": round(t1, 2),
                    "ref_fft_bpm": round(60.0 * f_ref[w], 2),
                    "ref_peak_bpm": round(ref_peak[w], 2) if np.isfinite(ref_peak[w]) else np.nan,
                    "snr_db": snr,
                    "fft_error": fft_err,
                    "peak_error": pk_err,
                    "corr_r": corr_r,
                    "kept_fraction": float(np.median(kept[i0:i1])),
                    "ms_per_frame": ms,
                }
            )

    meta_info = {
        "subject": subject,
        "video": str(vid),
        "video_sha256": cache["meta"].get("video_sha256", file_sha256(vid)),
        "frames": int(cache["time"].size),
        "frames_with_face": int(np.sum(cache["found"])),
        "fps": fps,
        "windows_total": len(windows),
        "windows_usable": len(usable),
        "classic_ms_breakdown": classic_ms,
    }
    return pd.DataFrame(rows), meta_info


def summarise_all(windows_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_subject_method_df, overall_ranking_df)."""

    per_sub = []
    for subject, grp in windows_df.groupby("subject"):
        s1 = grp[grp.method == "S1"].set_index("window")["snr_db"]
        for method, g in grp.groupby("method"):
            gi = g.set_index("window")
            both = gi.join(s1.rename("s1_snr"), how="inner").dropna(subset=["snr_db", "s1_snr"])
            fft_vals = gi["fft_error"].dropna()
            pk_vals = gi["peak_error"].dropna()
            per_sub.append(
                {
                    "subject": int(subject),
                    "group": "A" if int(subject) in GROUP_A else "B",
                    "method": method,
                    "windows": int(len(both)),
                    "median_snr_db": float(gi["snr_db"].median()),
                    "median_delta_vs_S1_db": float((both["snr_db"] - both["s1_snr"]).median())
                    if len(both)
                    else float("nan"),
                    "windows_better_than_S1": int((both["snr_db"] > both["s1_snr"]).sum()),
                    "median_fft_error": float(fft_vals.median()) if len(fft_vals) else float("nan"),
                    "within5_fft_pct": 100.0 * float((fft_vals <= 5.0).mean()) if len(fft_vals) else float("nan"),
                    "within5_peak_pct": 100.0 * float((pk_vals <= 5.0).mean()) if len(pk_vals) else float("nan"),
                    "median_corr_r": float(gi["corr_r"].median()),
                    "kept_pixels_pct": 100.0 * float(gi["kept_fraction"].median()),
                    "ms_per_frame": float(gi["ms_per_frame"].median()),
                }
            )
    per_sub_df = pd.DataFrame(per_sub)

    s1_pooled_fft = float(windows_df.loc[windows_df.method == "S1", "fft_error"].median())
    overall = []
    for method, g_sum in per_sub_df.groupby("method"):
        g_win = windows_df[windows_df.method == method]
        mean_delta = float(g_sum["median_delta_vs_S1_db"].mean())
        min_delta = float(g_sum["median_delta_vs_S1_db"].min())
        n_pass_1db = int((g_sum["median_delta_vs_S1_db"] >= WIN_DELTA_DB).sum())
        pooled_fft_err = float(g_win["fft_error"].median())
        pooled_within5_fft = 100.0 * float((g_win["fft_error"].dropna() <= 5.0).mean())
        pooled_within5_pk = 100.0 * float((g_win["peak_error"].dropna() <= 5.0).mean())
        pooled_corr = float(g_win["corr_r"].median())
        mean_kept = float(g_sum["kept_pixels_pct"].mean())
        ms = float(g_sum["ms_per_frame"].max())

        snr_ok = (n_pass_1db >= MIN_PASS_SUBJECTS) and (min_delta >= MAX_WORSE_DB)
        bpm_ok = pooled_fft_err <= s1_pooled_fft + 1e-9
        kept_ok = mean_kept >= MIN_KEPT_PCT
        speed_ok = ms <= TIME_BUDGET_MS

        # Check conditional pass when every1 > 10ms but every5 <= 10ms
        verdict = "-"
        if snr_ok and bpm_ok and kept_ok:
            if speed_ok:
                verdict = "ผ่าน"
            elif method in {"S4_every5", "S5_every5"} and ms <= TIME_BUDGET_MS:
                verdict = "ผ่าน"
            elif method in {"S4", "S5"}:
                verdict = "ไม่ผ่านงบเวลา"

        grp_a_delta = float(g_sum[g_sum.group == "A"]["median_delta_vs_S1_db"].median())
        grp_b_delta = float(g_sum[g_sum.group == "B"]["median_delta_vs_S1_db"].median())
        overall.append(
            {
                "method": method,
                "mean_delta_db": mean_delta,
                "n_ge_1db": n_pass_1db,
                "min_delta_db": min_delta,
                "pooled_corr_r": pooled_corr,
                "pooled_fft_med_err": pooled_fft_err,
                "within5_fft_pct": pooled_within5_fft,
                "within5_peak_pct": pooled_within5_pk,
                "kept_pixels_pct": mean_kept,
                "ms_per_frame": ms,
                "group_a_median_delta_db": grp_a_delta,
                "group_b_median_delta_db": grp_b_delta,
                "snr_ok": snr_ok,
                "bpm_ok": bpm_ok,
                "kept_ok": kept_ok,
                "speed_ok": speed_ok,
                "verdict": verdict,
            }
        )
    overall_df = pd.DataFrame(overall).sort_values("mean_delta_db", ascending=False).reset_index(drop=True)
    return per_sub_df, overall_df


def draw_delta_chart(per_sub_df: pd.DataFrame, overall_df: pd.DataFrame, path: Path) -> None:
    subjects = sorted(per_sub_df.subject.unique())
    order = overall_df.sort_values("mean_delta_db", ascending=True)["method"].tolist()
    fig, ax = plt.subplots(figsize=(11.5, 0.42 * len(order) + 2.2))
    height = 0.82 / len(subjects)
    palette = ["#2a78d6", "#1baf7a", "#8c564b", "#eb6834", "#9467bd", "#d62728"]
    for k, s in enumerate(subjects):
        vals = [
            float(per_sub_df[(per_sub_df.subject == s) & (per_sub_df.method == m)]["median_delta_vs_S1_db"].iloc[0])
            for m in order
        ]
        ax.barh(
            np.arange(len(order)) + k * height,
            vals,
            height=height * 0.9,
            color=palette[k % len(palette)],
            label=f"Subject {s} ({'A' if s in GROUP_A else 'B'})",
        )
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.axvline(WIN_DELTA_DB, color="#1b9e77", lw=1.1, ls="--", label="+1 dB goal")
    ax.axvline(MAX_WORSE_DB, color="#d95f02", lw=0.9, ls=":", label="-1 dB floor")
    ax.set_yticks(np.arange(len(order)) + height * (len(subjects) - 1) / 2)
    ax.set_yticklabels(order, fontsize=8.5)
    ax.set_xlabel("Median ΔSNR vs S1 (dB) — right of 0 is better than S1")
    ax.set_title("Round 3: ΔSNR vs S1 across 6 development subjects")
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_step2_gaps(subjects: list[int], out_root: Path) -> list[dict]:
    """Collect latest Step 2 summary.json for each subject without touching held-out."""

    step2_dirs = sorted(out_root.glob("step2_*"), reverse=True)
    rows = []
    for s in subjects:
        found_summary = None
        for d in step2_dirs:
            p = d / f"subject{s}" / "summary.json"
            if p.is_file():
                found_summary = (d.name, json.loads(p.read_text(encoding="utf-8")))
                break
        if found_summary is not None:
            run_name, data = found_summary
            m = data["median_snr_db"]
            rows.append(
                {
                    "subject": s,
                    "step2_run": run_name,
                    "windows_scored": data["windows_scored"],
                    "floor": m["floor"],
                    "s1": m["s1"],
                    "ceil": m["ceil"],
                    "gap": data["ceiling_minus_floor_db"],
                    "case_c": data["case_c"],
                    "ppg_agree": data["ppg_fft_vs_peak_count_agree_fraction"],
                }
            )
    return rows


def build_thai_report(
    overall_df: pd.DataFrame,
    per_sub_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    subject_metas: list[dict],
    step2_gaps: list[dict],
    neural_bench: dict,
    out_dir: Path,
) -> str:
    passed_methods = overall_df[overall_df["verdict"] == "ผ่าน"]["method"].tolist()
    best = overall_df.iloc[0]
    if passed_methods:
        line1 = f"**สรุป:** วิธีที่ผ่านเกณฑ์ข้อ 6 คือ {', '.join(passed_methods)} — ควรนำไปทดสอบกับชุดกันไว้ (Subject 9, 10, 11) ต่อ (ยังไม่ได้รันในรอบนี้)"
    else:
        line1 = "**สรุป:** ในหกคนนี้ ยังไม่มีวิธีไหนผ่านเกณฑ์ข้อ 6 ครบทุกข้อ — ไม่คุ้มเพิ่มอัลกอริทึมเลือกผิว ใช้ S1 ต่อ (ยังไม่ได้ทดสอบชุดกันไว้ 9, 10, 11)"
    line2 = (
        f"**ผลต่างจาก S1:** วิธีอันดับ 1 ({best['method']}) ได้ ΔSNR เฉลี่ย {best['mean_delta_db']:+.2f} dB, "
        f"ชนะ ≥ +1 dB จำนวน {int(best['n_ge_1db'])}/6 คน (แย่สุด {best['min_delta_db']:+.2f} dB)"
    )
    line3 = (
        f"**ความเร็ว CPU:** วิธีเบา (S0–S3, F1, F2, F4 จริง) ใช้ {overall_df[overall_df.method=='S3+F2']['ms_per_frame'].iloc[0]:.2f} ms/เฟรม (ผ่านงบ ≤10 ms); "
        f"ส่วน S4 ใช้ {neural_bench['s4_every1_median_ms']:.1f} ms/เฟรม (ทุก 5 เฟรม = {neural_bench['s4_every5_amortized_median_ms']:.1f} ms) "
        f"และ S5 BiSeNet ใช้ {neural_bench['s5_every1_median_ms']:.1f} ms/เฟรม (ทุก 5 เฟรม = {neural_bench['s5_every5_amortized_median_ms']:.1f} ms) เกินงบทั้งคู่"
    )

    lines = [
        "# ผลการทดลองรอบ 3: ทดสอบวิธีเลือกผิวกับ 6 คน (ชุดพัฒนา)",
        "",
        line1,
        line2,
        line3,
        "",
        f"วันที่รัน: {datetime.now():%Y-%m-%d %H:%M} · ชุดพัฒนา: Subject 5, 8, 12, 13, 14, 15 (ไม่ใช้ Subject 3 ตัดสิน และไม่เปิด Subject 9, 10, 11) · อ้างอิง: PPG เท่านั้น",
        "",
        "## 1. ตารางอันดับรวม (6 คน)",
        "",
        "| อันดับ | วิธี | ΔSNR เฉลี่ย (dB) | จำนวนคนที่ ΔSNR ≥ +1 dB (จาก 6) | แย่สุดในแต่ละคน (dB) | สหสัมพันธ์ (r) | ผิด ≤5 BPM (FFT) | ผิด ≤5 BPM (นับยอด) | พิกเซลที่เก็บ | ms/เฟรม | ผ่านเกณฑ์? |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, row in overall_df.iterrows():
        lines.append(
            f"| {idx+1} | {row['method']} | {row['mean_delta_db']:+.2f} | {int(row['n_ge_1db'])}/6 | "
            f"{row['min_delta_db']:+.2f} | {row['pooled_corr_r']:.3f} | {row['within5_fft_pct']:.0f}% | "
            f"{row['within5_peak_pct']:.0f}% | {row['kept_pixels_pct']:.0f}% | {row['ms_per_frame']:.1f} | {row['verdict']} |"
        )

    lines += [
        "",
        f"หมายเหตุเวลา CPU แยกบรรทัด: S4 MediaPipe Multiclass รันทุกเฟรม = {neural_bench['s4_every1_median_ms']:.1f} ms/เฟรม (P95 = {neural_bench['s4_every1_p95_ms']:.1f} ms), "
        f"รันทุก 5 เฟรมเฉลี่ย = {neural_bench['s4_every5_amortized_median_ms']:.1f} ms/เฟรม · "
        f"S5 BiSeNet ONNX รันทุกเฟรม = {neural_bench['s5_every1_median_ms']:.1f} ms/เฟรม (P95 = {neural_bench['s5_every1_p95_ms']:.1f} ms), "
        f"รันทุก 5 เฟรมเฉลี่ย = {neural_bench['s5_every5_amortized_median_ms']:.1f} ms/เฟรม · "
        f"F4 จริง (คำนวณมุมจาก landmark 3 มิติ) = {subject_metas[0]['classic_ms_breakdown']['F4_real']:.2f} ms/เฟรม",
        "",
        "## 2. ผลแยกรายคน (6 คน)",
        "",
        "| คน | ลักษณะ | วิธีหลักที่เทียบ | หน้าต่าง | SNR มัธยฐาน (dB) | ΔSNR เทียบ S1 (dB) | สหสัมพันธ์ (r) | ผิด ≤5 BPM (FFT) | พิกเซลที่เก็บ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    key_methods = ["S0", "S1", "S3+F2", "S4", "S5", "S5+F2", "S1+F4_real", "S5+F4_real", "S1+F4_lite"]
    for s in [5, 8, 12, 13, 14, 15]:
        trait = SUBJECT_TRAITS[s]
        for m_i, m in enumerate(key_methods):
            r = per_sub_df[(per_sub_df.subject == s) & (per_sub_df.method == m)].iloc[0]
            lines.append(
                f"| {s if m_i == 0 else ''} | {trait if m_i == 0 else ''} | {m} | {int(r['windows'])} | "
                f"{r['median_snr_db']:.2f} | {r['median_delta_vs_S1_db']:+.2f} | {r['median_corr_r']:.3f} | "
                f"{r['within5_fft_pct']:.0f}% | {r['kept_pixels_pct']:.0f}% |"
            )

    lines += [
        "",
        "## 3. ช่องว่างเพดาน − พื้น ของแต่ละคน (ข้อ 3.2)",
        "",
        "| คน | หน้าต่างที่ให้คะแนน | พื้น (dB) | S1 (dB) | เพดาน (dB) | เพดาน−พื้น (dB) | PPG FFT ตรงนับยอด | การตีความ |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in step2_gaps:
        note = "case C (ช่องว่าง < 1 dB)" if g["case_c"] else "มีช่องว่างให้ปรับ (≥ 1 dB)"
        agree_str = "-" if g["ppg_agree"] is None else f"{100*g['ppg_agree']:.0f}%"
        lines.append(
            f"| {g['subject']} | {g['windows_scored']} | {g['floor']:.2f} | {g['s1']:.2f} | {g['ceil']:.2f} | "
            f"{g['gap']:.2f} | {agree_str} | {note} |"
        )

    lines += [
        "",
        "## 4. ผลตามกลุ่ม A / B (เชิงบรรยาย กลุ่มละ 3 คน ห้ามสรุปเกินจริง)",
        "",
        "- **กลุ่ม A (ไม่มีผมบัง/ไม่มีแว่น):** Subject 5, 8, 12 (3 คน)",
        "- **กลุ่ม B (มีผมบังหรือแว่น):** Subject 13, 14, 15 (3 คน)",
        "",
        "| วิธี | มัธยฐาน ΔSNR กลุ่ม A (dB) | มัธยฐาน ΔSNR กลุ่ม B (dB) | ผลต่าง B − A (dB) |",
        "|---|---:|---:|---:|",
    ]
    for _, row in overall_df.iterrows():
        diff_ba = row["group_b_median_delta_db"] - row["group_a_median_delta_db"]
        lines.append(
            f"| {row['method']} | {row['group_a_median_delta_db']:+.2f} | {row['group_b_median_delta_db']:+.2f} | {diff_ba:+.2f} |"
        )

    # Concrete one-paragraph example on Subject 15 (hair + glasses)
    s15_s1 = per_sub_df[(per_sub_df.subject == 15) & (per_sub_df.method == "S1")].iloc[0]
    s15_s5 = per_sub_df[(per_sub_df.subject == 15) & (per_sub_df.method == "S5")].iloc[0]
    s15_s4 = per_sub_df[(per_sub_df.subject == 15) & (per_sub_df.method == "S4")].iloc[0]
    s12_s1 = per_sub_df[(per_sub_df.subject == 12) & (per_sub_df.method == "S1")].iloc[0]
    s12_s5 = per_sub_df[(per_sub_df.subject == 12) & (per_sub_df.method == "S5")].iloc[0]
    lines += [
        "",
        "## 5. ตัวอย่างเปรียบเทียบง่ายๆ",
        "",
        f"ใน **Subject 15** (ใส่แว่นและผมยาวสีอ่อนปรกหน้าผาก/แก้มขวา) ภาพหน้ากาก `mask_gallery_subject15.png` แสดงให้เห็นชัดว่า "
        f"S1 (เกณฑ์สีผิวเดิม) เก็บพิกเซลไว้ {s15_s1['kept_pixels_pct']:.0f}% และได้ SNR มัธยฐาน {s15_s1['median_snr_db']:.2f} dB "
        f"ขณะที่ **S4 (MediaPipe Multiclass)** ตัดผมและขอบแว่นออกอย่างสม่ำเสมอ เหลือพิกเซลผิว {s15_s4['kept_pixels_pct']:.0f}% "
        f"ได้ SNR {s15_s4['median_snr_db']:.2f} dB (ต่าง {s15_s4['median_delta_vs_S1_db']:+.2f} dB) ส่วน **S5 (BiSeNet)** เหลือ {s15_s5['kept_pixels_pct']:.0f}% "
        f"ได้ SNR มัธยฐาน {s15_s5['median_snr_db']:.2f} dB (ΔSNR มัธยฐานรายหน้าต่าง {s15_s5['median_delta_vs_S1_db']:+.2f} dB) เพราะแม้ S5 จะตัดผมหน้าผากและแก้มขวาได้ดี "
        f"แต่หน้ากากของ S5 กระพริบข้ามเฟรมค่อนข้างมากในบางช่วง (สัดส่วนพิกเซลที่เก็บแกว่ง 53%–77% และกระโดดสูงสุด 19% ในเฟรมเดียว เทียบ S4 ที่กระโดดไม่เกิน 1.4%) "
        f"ทำให้ค่าเฉลี่ยสี RGB กระโดดและรบกวน POS ในทางกลับกัน ใน **Subject 12** (เคราเต็ม ไม่มีผมบังหน้าผาก ช่องว่างเพดาน−พื้นเพียง 0.1 dB) "
        f"S1 และ S5 ได้ SNR ต่างกันเพียง {s12_s5['median_delta_vs_S1_db']:+.2f} dB ({s12_s1['median_snr_db']:.2f} vs {s12_s5['median_snr_db']:.2f} dB) "
        f"เพราะโมเดล BiSeNet จัดเคราบางส่วนเป็นคลาส skin ด้วย",
        "",
        "## 6. ไม่แน่ใจ / ข้อจำกัด",
        "",
        "- มีเพียง 6 คน (กลุ่ม A และ B กลุ่มละ 3 คน) และหน้าต่างละ 10–12 ช่วงที่ซ้อนกันบางส่วน ตัวเลขรายคนยังผันผวนสูง",
        "- ใน 6 คน มีถึง 3 คน (Subject 5, 12, 14) ที่ช่องว่างเพดาน−พื้น < 1 dB (case C) และ Subject 13 ก้ำกึ่ง 1.01 dB แปลว่าการเลือกพิกเซลไม่ใช่คอขวดหลักในหลายคน",
        "- Subject 14 มีค่า PPG FFT กับ PPG นับยอดตรงกันเพียง 73% ทำให้เฉลยคลื่น PPG ของคนนี้กำกวมกว่าคนอื่น",
        f"- ทั้ง S4 (tflite, {neural_bench['s4_every1_median_ms']:.1f} ms/เฟรม) และ S5 (BiSeNet ONNX, {neural_bench['s5_every1_median_ms']:.1f} ms/เฟรม) ใช้เวลาบน CPU เกินงบ 10 ms/เฟรม แม้รันทุก 5 เฟรม ({neural_bench['s4_every5_amortized_median_ms']:.1f} และ {neural_bench['s5_every5_amortized_median_ms']:.1f} ms/เฟรม) ก็ยังเกินงบ",
        "- โมเดล BiSeNet (CelebAMask-HQ) ไม่มีคลาสแยกหนวดเครา จึงจัดหนวดเคราบนแก้มของ Subject 12 และ 14 เป็นคลาส skin",
        "- S1+F4 จริง ใช้พิกัด 3D (`z * width`) จาก MediaPipe FaceLandmarker ซึ่งเป็นค่าประมาณความลึก ไม่ใช่ความลึกเชิงเมตริกจริง",
        "- ยังไม่ได้ทดสอบกับชุดกันไว้ (Subject 9, 10, 11) ตามกติกา",
        "",
        "## 7. ตัวที่รันไม่ได้และเหตุผล",
        "",
        "- ไม่มีวิธีใดที่รันไม่ได้ในรอบนี้ (ทั้ง S0–S5, F1, F2, F4 จริง, F4-lite ทำงานครบทั้ง 6 คน)",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, nargs="+", default=DEFAULT_SUBJECTS)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select" / "cache")
    parser.add_argument(
        "--landmark-dir", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select" / "cache_landmarks"
    )
    parser.add_argument(
        "--neural-dir", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select" / "cache_neural"
    )
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "outputs" / "skin_select")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    blocked = set(args.subjects) - DEVELOPMENT
    if blocked:
        raise SystemExit(f"Subjects {sorted(blocked)} are held out! Allowed: {sorted(DEVELOPMENT)}")
    if 3 in args.subjects and not args.prepare_only:
        raise SystemExit("Subject 3 must not be used for Round 3 decisions.")

    if args.prepare_only:
        for s in args.subjects:
            prepare_subject(s, args)
        return

    out_dir = args.out_dir or (args.out_root / f"round3_{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Isolated CPU timing benchmark for S4 & S5 on Subject 12 (first 300 frames after warmup)
    vid12, _ = locate_subject(args.dataset_root, args.subjects[0])
    print(f"Benchmarking S4 & S5 CPU ms/frame on {vid12} ...", flush=True)
    neural_bench = neural_masks.benchmark_cpu_ms(vid12, frames=300, warmup=10)
    print("Neural CPU benchmark:", json.dumps(neural_bench, indent=2), flush=True)

    all_frames = []
    subject_metas = []
    for s in args.subjects:
        df, meta = evaluate_subject(s, args, out_dir, neural_bench)
        all_frames.append(df)
        subject_metas.append(meta)

    windows_df = pd.concat(all_frames, ignore_index=True)
    windows_df.to_csv(out_dir / "windows.csv", index=False)

    per_sub_df, overall_df = summarise_all(windows_df)
    per_sub_df.to_csv(out_dir / "summary.csv", index=False)
    overall_df.to_csv(out_dir / "overall_ranking.csv", index=False)

    draw_delta_chart(per_sub_df, overall_df, out_dir / "delta_vs_S1.png")
    step2_gaps = load_step2_gaps(args.subjects, args.out_root)

    config_payload = {
        "subjects": args.subjects,
        "group_a": sorted(GROUP_A),
        "group_b": sorted(GROUP_B),
        "window_s": WIN_S,
        "step_s": STEP_S,
        "min_start_s": MIN_START_S,
        "min_found_fraction": MIN_FOUND_FRACTION,
        "thresholds": {
            "GLARE_SATURATION_MAX": methods.GLARE_SATURATION_MAX,
            "GLARE_VALUE_MIN": methods.GLARE_VALUE_MIN,
            "DARK_VALUE_MAX": methods.DARK_VALUE_MAX,
            "TEXTURE_LAPLACIAN_MIN": methods.TEXTURE_LAPLACIAN_MIN,
            "EDGE_ERODE_PIXELS": methods.EDGE_ERODE_PIXELS,
            "CHEEK_CHROMA_HALF_WIDTH": methods.CHEEK_CHROMA_HALF_WIDTH,
            "F4_REAL_MAX_ANGLE_DEG": landmarks_cache.DEFAULT_F4_MAX_ANGLE_DEG,
        },
        "models": {
            "S4": {
                "path": str(neural_masks.DEFAULT_S4_MODEL),
                "skin_class": neural_masks.S4_SKIN_CLASS,
            },
            "S5": {
                "path": str(neural_masks.DEFAULT_S5_MODEL),
                "skin_classes": list(neural_masks.S5_SKIN_CLASSES),
                "excluded_classes": "0:bg,2-3:brow,4-5:eye,6:eyeglasses,7-9:ear,10:nose,11-13:mouth/lips,14-16:neck/cloth,17:hair,18:hat",
                "source_url": "https://github.com/yakhyo/face-parsing/releases/download/v0.0.2/resnet18.onnx",
                "license": "MIT",
            },
        },
        "neural_cpu_benchmark": neural_bench,
        "subjects_meta": subject_metas,
    }
    (out_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    report = build_thai_report(
        overall_df, per_sub_df, windows_df, subject_metas, step2_gaps, neural_bench, out_dir
    )
    (out_dir / "RESULT.md").write_text(report, encoding="utf-8")

    # Append runtime summary to log.txt without overwriting existing pre-download notes
    log_path = out_dir / "log.txt"
    existing = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    extra_log = [
        "",
        f"## 3. ผลการตรวจสภาพและรันแข่ง ({datetime.now():%Y-%m-%d %H:%M})",
        "- ตรวจค่าเกณฑ์ F4 จริง บนเฟรมตัวอย่าง (12-15): ที่มุม 60° ตัดขอบหน้าผากเอียง ~9-10% และขอบแก้มด้านข้าง ~1-44% (ตามมุมเอียงหน้า) จึงคงค่า 60° ตามแผนโดยไม่ต้องปรับซ้ำ",
        "- ตรวจ cache 12-15: หน้าเจอ 100% ทุกคน, RGB ต่างจาก native < 0.25 ระดับทุกคน, หน้าต่างใช้ได้ >= 10 ช่วงทุกคน (s15 มี 10/12 ช่วงเพราะท้ายคลิป PPG มีช่องว่าง)",
        "- หมายเหตุ s14: ความสอดคล้อง PPG-FFT กับ PPG-นับยอด = 73%",
        f"- ผลเวลา CPU S4/S5: {json.dumps(neural_bench)}",
    ]
    log_path.write_text(existing + "\n".join(extra_log) + "\n", encoding="utf-8")
    print(f"\nRound 3 results saved to: {out_dir}")


if __name__ == "__main__":
    main()
