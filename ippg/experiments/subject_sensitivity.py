"""P7: which subject features go with a bigger accuracy drop under bad conditions? Criteria:
docs/plans/subject_sensitivity_criteria.md

    py ippg/experiments/subject_sensitivity.py < /dev/null
Needs outputs/webcam_sim_full/frames and outputs/compression_color/readings.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import web_reference as web  # noqa: E402
from webcam_sim_extract import FORBIDDEN, OUT as FRAMES_OUT, SUBJECTS  # noqa: E402

CONDS = ("jpeg50", "jpeg20", "mp4v", "dark", "shake")
SIM = web.OUTPUT.parent / "webcam_sim_full"
READINGS = web.OUTPUT.parent / "compression_color" / "readings.csv"
EXPECT = {"pulse_pct": -1, "skin_px": -1, "luma": -1, "hr": 0, "snr_db": -1}  # sign that makes sense


def features(n, snr_by_subject):
    d = np.load(FRAMES_OUT / "frames" / f"s{n}_clean.npz")
    ok = ~np.any(np.isnan(d["rgb"]), axis=1)
    t, rgb = d["time_s"][ok], d["rgb"][ok]
    grid = np.arange(t[0], t[-1], 1 / 30)
    g = np.interp(grid, t, rgb[:, 1])
    sos = butter(3, [0.6, 3.0], btype="bandpass", fs=30, output="sos")
    pulse_pct = 100 * np.std(sosfiltfilt(sos, g - g.mean())) / g.mean()
    luma = float(np.mean(0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]))
    skin_px = float(np.mean(d["roi_count"][ok].sum(axis=1)))
    return {"pulse_pct": pulse_pct, "skin_px": skin_px, "luma": luma, "snr_db": snr_by_subject[n]}


def main() -> None:
    assert not FORBIDDEN & set(SUBJECTS)
    rows = list(csv.DictReader(open(READINGS, encoding="utf-8")))
    sim = list(csv.DictReader(open(SIM / "readings.csv", encoding="utf-8")))
    snr = {n: float(np.median([float(r["snr_db"]) for r in sim if int(r["subject"]) == n
                               and r["condition"] == "clean" and r["tracking"] == "0"])) for n in SUBJECTS}

    def w5(n, c):
        sel = [r for r in rows if int(r["subject"]) == n and r["condition"] == c]
        return 100 * np.mean([abs(float(r["POS"]) - float(r["ppg_bpm"])) <= 5 for r in sel])

    table = []
    for n in SUBJECTS:
        f = features(n, snr)
        f["hr"] = float(np.mean([float(r["ppg_bpm"]) for r in rows if int(r["subject"]) == n and r["condition"] == "clean"]))
        clean = w5(n, "clean")
        drops = {c: clean - w5(n, c) for c in CONDS}
        drops["mean"] = float(np.mean(list(drops.values())))
        table.append({"subject": n, **f, "clean_w5": clean, **{f"drop_{c}": v for c, v in drops.items()}})
    print("subj  pulse%  skin_px  luma    hr   snr | " + " ".join(f"{c:>6s}" for c in (*CONDS, "mean")))
    for r in sorted(table, key=lambda r: -r["drop_mean"]):
        print(f"s{r['subject']:<3d} {r['pulse_pct']:6.3f} {r['skin_px']:8.0f} {r['luma']:5.1f} {r['hr']:5.1f} "
              f"{r['snr_db']:5.1f} | " + " ".join(f"{r[f'drop_{c}']:6.1f}" for c in (*CONDS, "mean")))
    print("\nSpearman rho (feature vs drop); * = |rho| >= 0.6 with the expected sign")
    print("feature    " + " ".join(f"{c:>7s}" for c in (*CONDS, "mean")))
    for feat, sign in EXPECT.items():
        cells = []
        for c in (*CONDS, "mean"):
            rho = spearmanr([r[feat] for r in table], [r[f"drop_{c}"] for r in table]).statistic
            hit = abs(rho) >= 0.6 and (sign == 0 or np.sign(rho) == sign)
            cells.append(f"{rho:+6.2f}{'*' if hit else ' '}")
        print(f"{feat:10s} " + " ".join(cells))
    out = web.OUTPUT.parent / "subject_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "table.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    main()
