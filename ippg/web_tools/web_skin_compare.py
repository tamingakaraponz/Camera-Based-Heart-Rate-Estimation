"""Layer B check: browser per-frame RGB vs Python, down to the pulse (web/STEP3_PLAN.md).

    python ippg/web_tools/web_skin_compare.py outputs/web_prep/golden/subject5/web_skin_result.json

The JSON is what the page's `ippgDebug.stepVideo` returned (per frame: status, rgb).  Compared
with skin_b.json from `web_skin_golden.py` (same clip.webm read by Python):

  * frames whose status differs,
  * per-frame RGB difference (median, p95),
  * POS pulse from each RGB stream over 10 s windows (step 1 s): correlation of the two pulses
    and the BPM difference.  BPM uses the web recipe: 30 fps resample, no DWT, 0.6-3 Hz band-pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ippg_v2_refactored as core  # noqa: E402

WINDOW_S = 10.0
STEP_S = 1.0
FPS = 30.0
MAX_STATUS_MISMATCH = 0.01
MAX_RGB_MEDIAN = 1.0
MIN_CORRELATION = 0.95
MAX_BPM_DIFF = 1.0


def usable(frames: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    times = np.array([f["time_s"] for f in frames])
    rgb = np.array([f["rgb"] if f["rgb"] is not None else [np.nan] * 3 for f in frames], dtype=float)
    return times, rgb


def pulse_and_bpm(times: np.ndarray, rgb: np.ndarray, config: core.IPPGConfig):
    grid, resampled = core.resample_to_fps(times, rgb, FPS)
    pulse = core.calculate_pos(resampled, FPS, config.pos_window_seconds, config.pos_epsilon)
    processed = core.process_pulse(pulse, FPS, "pos", config)
    f, spectrum = core.calculate_spectrum(grid, processed.filtered, FPS)
    return grid, processed.filtered, core.estimate_heart_rate(f, spectrum, config.forehead_low_hz, config.forehead_high_hz)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", type=Path)
    parser.add_argument("--golden", type=Path, default=None)
    args = parser.parse_args()
    golden_path = args.golden or args.result.parent / "skin_b.json"
    web = json.loads(args.result.read_text(encoding="utf-8"))
    web_frames = web["frames"] if isinstance(web, dict) else web
    py = json.loads(golden_path.read_text(encoding="utf-8"))["frames"]
    n = min(len(web_frames), len(py))
    config = core.IPPGConfig(show_preview=False, denoise="none")

    status_py = np.array([f["status"] for f in py[:n]])
    status_web = np.array([f["status"] for f in web_frames[:n]])
    mismatch = float(np.mean(status_py != status_web))
    both = [i for i in range(n) if py[i]["rgb"] is not None and web_frames[i]["rgb"] is not None]
    diff = np.array([np.abs(np.array(py[i]["rgb"]) - np.array(web_frames[i]["rgb"])).max() for i in both])
    signed = np.array([np.array(web_frames[i]["rgb"]) - np.array(py[i]["rgb"]) for i in both])
    print(f"frames {n}; status mismatch {100*mismatch:.2f} %  (python valid {np.sum(status_py=='valid')}, web valid {np.sum(status_web=='valid')})")
    print(f"RGB |web-python| max over channels: median {np.median(diff):.3f}, p95 {np.percentile(diff, 95):.3f}, max {diff.max():.3f}")
    print(f"RGB mean offset (web - python) per channel: {np.round(signed.mean(0), 3).tolist()}")

    times_py = np.array([f["time_s"] for f in py[:n]])
    rows = []
    start = 0.0
    last = times_py[-1]
    while start + WINDOW_S <= last + 1e-9:
        sel = [i for i in range(n) if start <= times_py[i] < start + WINDOW_S
               and py[i]["rgb"] is not None and web_frames[i]["rgb"] is not None]
        if len(sel) >= 0.9 * WINDOW_S * 30 and times_py[sel[-1]] - times_py[sel[0]] >= WINDOW_S - 0.5:
            t = times_py[sel]
            try:
                _, pulse_py, bpm_py = pulse_and_bpm(t, np.array([py[i]["rgb"] for i in sel]), config)
                _, pulse_web, bpm_web = pulse_and_bpm(t, np.array([web_frames[i]["rgb"] for i in sel]), config)
                size = min(pulse_py.size, pulse_web.size)
                corr = float(np.corrcoef(pulse_py[:size], pulse_web[:size])[0, 1])
                rows.append((start, bpm_py, bpm_web, corr))
            except ValueError as error:
                print(f"  window {start:.0f}s skipped: {error}")
        start += STEP_S
    if not rows:
        raise SystemExit("no usable 10 s window (is the clip long enough?)")
    arr = np.array(rows)
    bpm_diff = np.abs(arr[:, 1] - arr[:, 2])
    print(f"\n{len(rows)} windows of {WINDOW_S:.0f} s: correlation min {arr[:,3].min():.4f}, median {np.median(arr[:,3]):.4f}; "
          f"BPM difference max {bpm_diff.max():.2f}, mean {bpm_diff.mean():.2f}")
    for start_s, a, b, c in rows[:: max(1, len(rows) // 8)]:
        print(f"  t={start_s:5.1f}s  python {a:6.2f}  web {b:6.2f}  corr {c:.4f}")

    checks = {
        f"status mismatch <= {100*MAX_STATUS_MISMATCH:.0f} %": mismatch <= MAX_STATUS_MISMATCH,
        f"RGB median diff <= {MAX_RGB_MEDIAN}": float(np.median(diff)) <= MAX_RGB_MEDIAN,
        f"pulse correlation >= {MIN_CORRELATION} in every window": float(arr[:, 3].min()) >= MIN_CORRELATION,
        f"BPM difference <= {MAX_BPM_DIFF} in every window": float(bpm_diff.max()) <= MAX_BPM_DIFF,
    }
    print()
    for name, ok in checks.items():
        print(("PASS  " if ok else "FAIL  ") + name)
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
