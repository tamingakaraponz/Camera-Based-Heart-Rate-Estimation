"""Display EMA 0.6 vs 0.8 (1.0 reference). Criteria: docs/plans/ema_alpha_criteria.md

    py ippg/experiments/ema_alpha.py < /dev/null
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy_check as ac  # noqa: E402

ALPHAS = (0.6, 0.8, 1.0)
HIDE = "--all" not in sys.argv  # --all: count every window (no hiding of poor)


def jumpiness(rows):
    steps = []
    for n in {r["subject"] for r in rows}:
        sel = sorted((r for r in rows if r["subject"] == n and r["display_bpm"] is not None),
                     key=lambda r: r["time_s"])
        for a, b in zip(sel, sel[1:]):
            if b["time_s"] - a["time_s"] < 1.5:
                steps.append(abs(b["display_bpm"] - a["display_bpm"]))
    s = np.array(steps)
    return s.mean(), np.percentile(s, 95), 100 * np.mean(s > 3)


def main() -> None:
    res = {}
    for alpha in ALPHAS:
        rows = []
        for n in ac.DEV_SUBJECTS:
            rows += ac.replay_subject(n, 8.0, 8, False, alpha, HIDE)
        per = {n: ac.summarise([r for r in rows if r["subject"] == n], "display_error")["within5"]
               for n in ac.DEV_SUBJECTS}
        res[alpha] = (ac.summarise(rows, "display_error"), per, jumpiness(rows))
        s, _, j = res[alpha]
        print(f"alpha {alpha}: n={s['n']} w5={s['within5']:.1f} w3={s['within3']:.1f} mae={s['mae']:.2f} "
              f"| step mean {j[0]:.2f} p95 {j[1]:.2f} >3BPM {j[2]:.1f}%", flush=True)
        print("   " + " ".join(f"s{n}={v:.1f}" for n, v in per.items()), flush=True)
    b, c = res[0.6], res[0.8]
    drops = [n for n in ac.DEV_SUBJECTS if c[1][n] < b[1][n] - 2 - 1e-9]
    ok = (c[0]["within5"] >= b[0]["within5"] - 1e-9 and c[1][14] >= b[1][14] - 2 - 1e-9
          and not drops and c[2][2] <= b[2][2] + 5 + 1e-9)
    print(f"0.8 vs 0.6: drops={drops} pass={ok}")


if __name__ == "__main__":
    main()
