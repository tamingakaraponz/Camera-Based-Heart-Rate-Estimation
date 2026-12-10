# B1 on 11 dev subjects, 8 s vs 10 s (2026-12-11)

Criteria written before the run: `docs/plans/b1_dev11_criteria.md`.
Scripts: `ippg/experiments/b1_dev11.py`, `ippg/experiments/b1_dev11_diagnose.py`. Raw: `outputs/b1_dev11/`.
Subjects 1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24. Reference = contact PPG waveform (window FFT) only.
Web settings: 30 FPS grid, no DWT, update ~1 s. New RGB caches built for 1, 16, 18, 22, 24
(`web_reference.subject_folder` now also looks in `ubfc2_batch2/subject{N}`).

## Pooled results

| Window | Arm | n | within 5 | within 3 | MAE | worst subject | subjects < 90% |
|---|---|---|---|---|---|---|---|
| 8 s | baseline (pad 1) | 577 | 93.6% | 70.2% | 2.54 | 79.2 (S24) | 3 |
| 8 s | **B1 (pad 8)** | 577 | **97.4%** | 90.6% | 1.59 | 89.3 (S14) | 1 |
| 10 s | baseline (pad 1) | 552 | 94.9% | 78.8% | 2.11 | 77.8 (S14) | 2 |
| 10 s | B1 (pad 8) | 552 | 96.6% | 92.4% | 1.54 | 77.8 (S14) | 1 |

## Per subject, within 5 BPM (%)

| | S1 | S5 | S8 | S12 | S13 | S14 | S15 | S16 | S18 | S22 | S24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 s base | 90.2 | 100 | 98.2 | 94.6 | 96.5 | 87.5 | 85.7 | 100 | 100 | 94.7 | 79.2 |
| 8 s B1 | 100 | 100 | 98.2 | 100 | 100 | 89.3 | 91.8 | 100 | 100 | 96.5 | 95.8 |
| 10 s base | 100 | 97.4 | 98.2 | 96.3 | 98.2 | 77.8 | 95.7 | 100 | 100 | 94.5 | 86.4 |
| 10 s B1 | 100 | 100 | 98.2 | 100 | 100 | 77.8 | 93.5 | 100 | 100 | 98.2 | 95.5 |

## Verdicts against the pre-written criteria

- **B1 keeps its place: PASS at 8 s, borderline at 10 s.** Pooled within-5 up (8 s +3.8, 10 s +1.7)
  and MAE down at both. At 8 s no subject drops. At 10 s S15 drops 95.7 → 93.5 (−2.2 points, one
  reading), just over the 2-point line in rule 3, so 10 s strictly fails that rule.
- **8 s vs 10 s: 8 s.** Pooled gap 0.8 points (< 1), so tie-break on worst subject:
  89.3 (8 s) vs 77.8 (10 s). 8 s also gives the first reading 2 s sooner and ~1 s less lag.
- **Weak subjects (< 90% with B1 at 8 s): only S14** (89.3%). S15 sits just above (91.8%).

## Why S14 is weak

Per-reading features over each window (B1):

| | mean HR | HR range inside window (beat-to-beat) | motion proxy | brightness drift |
|---|---|---|---|---|
| S14, 8 s | 74.6 | **15.4 BPM** (highest of 11) | 0.16 (normal) | **1.10%** (3–4× others) |
| others, 8 s (range) | 66–122 | 2.5–14.1 | 0.05–0.18 | 0.10–0.42% |

Errors > 5 BPM that sit in the top quarter of each feature (S14):
- 8 s (6 bad): HR change 67%, motion 0%, light 0% → **fast HR change** (passes the 60% rule).
- 10 s (12 bad): HR change 58%, motion 50%, light 17% → no single cause passes 60%;
  HR change is still the largest share.

Reading: S14's heart rate swings a lot inside each window (breathing-linked RSA), so the FFT peak
smears; a longer window holds more of the swing, which is why 10 s hurts S14 (89 → 78%).
Brightness drift is high for S14 overall but does not line up with the bad readings, so lighting is
not the cause by the rule; it may itself come from deep breathing moving the head slightly.
Motion is normal. S15 (not weak) errors line up with both HR change and motion.

## Recommendation

Keep B1 and use **8 s** as the default window (web default is already 8 s). Update the earlier
"10 s chosen" note in `b1_live_check.py` / live settings.
