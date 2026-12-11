# Display EMA 0.8 vs 0.6 — result (2026-12-11)

Criteria (written before): `docs/plans/ema_alpha_criteria.md`. Script: `ippg/experiments/ema_alpha.py`.
Dev 11, 8 s, B1 pad 8, hide poor on, B2 off. Scored: the displayed number, shown readings only (n = 474).

| EMA alpha | within 5 | within 3 | MAE | S14 | S24 | step mean | step p95 | steps > 3 BPM |
|---|---|---|---|---|---|---|---|---|
| 0.6 (now) | 98.9 | 91.6 | 1.31 | 97.0 | 93.0 | 0.78 | 2.07 | 0.2% |
| **0.8** | **100.0** | 93.0 | 1.19 | **100.0** | **100.0** | 0.86 | 2.22 | 0.7% |
| 1.0 (no EMA, reference) | 100.0 | 93.7 | 1.13 | 100.0 | 100.0 | 0.90 | 2.39 | 1.2% |

Verdict: **0.8 passes all four rules.** No subject drops; S14 improves (97.0 → 100) because a lighter EMA
follows its breathing-linked HR swings faster. The number gets only slightly jumpier (steps > 3 BPM: 0.2% → 0.7%).
Note: these are lab videos; with real webcam noise a heavier EMA might matter more (unproven).

## Same comparison counting every window (no hiding of poor), `ema_alpha.py --all`
Asked by the user after the run (not part of the pre-written rules; reported, the rules still pass: no drops).
n = 577 readings; "1.0" equals the raw value used in all earlier reports (97.4%, S14 89.3%).

| EMA alpha | within 5 | MAE | S14 | S24 | S8 | steps > 3 BPM |
|---|---|---|---|---|---|---|
| 0.6 | 95.7 | 1.68 | 91.1 | 79.2 | 94.7 | 5.5% |
| **0.8** | **97.6** | 1.60 | **92.9** | 95.8 | 98.2 | 5.9% |
| 1.0 (raw) | 97.4 | 1.59 | 89.3 | 95.8 | 98.2 | 5.7% |

0.8 is the best of the three on all windows too, and for S14 it beats both raw (89.3) and 0.6 (91.1).
