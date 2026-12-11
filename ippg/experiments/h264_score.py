"""Score current POS on the H.264 copies (and the older conditions for comparison).

    py ippg/experiments/h264_score.py < /dev/null
Plan: docs/plans/h264_baseline_criteria.md. Needs webcam_sim_extract.py --conditions h264_* first.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ippg_v2_refactored as core  # noqa: E402
import live_monitor as live  # noqa: E402
import web_reference as web  # noqa: E402
from skin_select.reference import load_reference, window_reference_hz  # noqa: E402
from h264_encode import H264_CONDITIONS  # noqa: E402
from webcam_sim_extract import FORBIDDEN, OUT as FRAMES_OUT, SUBJECTS  # noqa: E402

WINDOW_S = 8.0
CONDS = ("clean",) + tuple(H264_CONDITIONS) + ("jpeg50", "jpeg20", "mp4v")


def readings(n, cond, config, ref):
    d = np.load(FRAMES_OUT / "frames" / f"s{n}_{cond}.npz")
    est = live.LiveEstimator(config, window_s=WINDOW_S, fixed_fps=web.WEB_FPS, hide_poor=False)
    out = []
    for t, v, s in zip(d["time_s"], d["rgb"], d["status"]):
        r = est.push(float(t), None if np.any(np.isnan(v)) else v, str(s))
        if r is None or r.status != "estimated":
            continue
        hz = window_reference_hz(ref, r.time_s - WINDOW_S, r.time_s)
        if hz is not None:
            out.append((abs(r.bpm - 60 * hz), r.snr_db))
    return out


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")
    per = {}
    for n in SUBJECTS:
        ref = load_reference(web.subject_folder(n) / "ground_truth.txt")
        for c in CONDS:
            per[n, c] = readings(n, c, config, ref)
    print(f"{'condition':11s} {'+/-5':>6s} {'+/-3':>6s} {'MAE':>6s} {'shown+/-5':>10s} {'%shown':>7s}")
    for c in CONDS:
        rows = [x for n in SUBJECTS for x in per[n, c]]
        e = np.array([x[0] for x in rows])
        sh = np.array([x[0] for x in rows if x[1] is not None and x[1] >= live.FAIR_SNR_DB])
        print(f"{c:11s} {100 * np.mean(e <= 5):6.1f} {100 * np.mean(e <= 3):6.1f} {e.mean():6.2f}"
              f" {100 * np.mean(sh <= 5):10.1f} {100 * sh.size / e.size:6.1f}%")
    print("\nper subject +/-5 (" + " / ".join(CONDS) + ")")
    for n in SUBJECTS:
        print(f"s{n:<3d} " + " ".join(f"{100 * np.mean(np.array([x[0] for x in per[n, c]]) <= 5):5.0f}" for c in CONDS))


if __name__ == "__main__":
    main()
