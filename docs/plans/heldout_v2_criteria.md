# Criteria: held-out v2 — written before running, 2026-12-11

Method: frozen as in `docs/FINAL_METHOD.md` (no change before or after this run).
Subjects: **S4, 17, 20, 23, 25** (UBFC-rPPG DATASET_2, `ubfc2_batch2`), split before any result was seen and
never used for development. Reference: contact PPG waveform of the same 8 s window only.
Script: `ippg/experiments/heldout_v2.py` (`--extract` builds per-frame RGB, `--score` scores **once** and refuses to
run again once `outputs/heldout_v2/RESULT.json` exists).

## Rules
- The result is reported as it comes out. No setting is changed after seeing it, and these subjects are not used for
  tuning afterwards. If a pure bug (crash, wrong file) is found, both the first and the fixed numbers are reported.
- Readings scored exactly like `ippg/accuracy_check.py` on the dev set (raw, display, shown).

## Pass / fail (clean original videos)
- **Primary — the method generalises to new people:** raw readings within ±5 BPM, pooled over the 5 subjects, **≥ 95%**
  (dev: 97.4%). Threshold raised from 90% to 95% by the user before the run (2026-12-11).
- S1 — number on screen (EMA 0.8, hide poor): within ±5 **≥ 95%** with **≥ 70%** of readings shown (dev: 100% / 82%).
- S2 — per subject raw within ±5: **at most 1 of 5** subjects below 85%.
- S3 — raw MAE **≤ 3 BPM** (dev 1.59).

Reading the outcome: primary + S1–S3 pass → "works on new people at dev level"; primary passes but some S fail →
"works, with weaker spots" (named); primary fails → "does not generalise as well as dev suggests" and the dev number
is reported as optimistic.

## Descriptive only (no pass/fail)
- H.264 copies CRF18 / 23 / 28 (libx264, preset medium): raw and on-screen within ±5, share shown. Compared with dev
  (69.7 / 56.7 / 12.7). Expectation: a similar large drop (known limitation).
- Quality light: within ±5 among good / fair / poor readings.
