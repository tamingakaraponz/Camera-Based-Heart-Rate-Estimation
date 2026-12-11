# Report: OMIT (Face2PPG) — 2026-12-11

Criteria (written before running): `docs/plans/omit_criteria.md` · script `ippg/experiments/omit_test.py`
(OMIT exactly as pyVHR `cpu_OMIT`; synthetic self-check passed). Dev 11 × 13 conditions, PPG reference, raw readings.

**Verdict: OMIT fails both as a POS replacement and as an "uploaded-file mode". Keep POS everywhere.**

## ±5 BPM raw (%)
| arm | clean | jpeg50 | jpeg20 | mp4v | dark | lowres | shake | combo | CRF13 | CRF18 | CRF23 | CRF28 | CRF33 | bad | H.264 | MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **POS** | **97.4** | 85.6 | 63.8 | 23.9 | 93.6 | 96.2 | 96.9 | 31.5 | 84.1 | 69.7 | 56.7 | 12.7 | 4.5 | **59.7** | **45.5** | 17.3 |
| OMIT (pyVHR) | 93.4 | 80.9 | 57.5 | 23.6 | 90.1 | 91.9 | 92.0 | 25.0 | 76.1 | 61.9 | 52.5 | 12.0 | 4.0 | 55.4 | 41.3 | 19.1 |
| OMITm (mean colour) | 93.4 | 80.6 | 57.7 | 23.6 | 90.1 | 91.7 | 92.2 | 25.0 | 76.3 | 61.5 | 52.5 | 12.1 | 4.0 | 55.4 | 41.3 | 19.1 |

Clean per subject (POS / OMIT): S12 100/91 · S14 89/75 · S22 96/79 · S1 100/98 · S15 92/94; others equal.
Quality light ±5 good / poor: POS 90.6 / 40.9 · OMIT 88.6 / 40.2.

**Uploaded-file mode (rule B):** H.264 CRF18–28 pooled raw ±5: OMIT 42.1 vs POS 46.3 (−4.2, needed +5);
accuracy of shown readings OMIT 42.8 vs POS 53.0 → fail.

## What it means
- Matches the paper's own basic-pipeline numbers: without their multi-region face pipeline, OMIT is no better than
  POS on compressed video and worse on UBFC. Its MAHNOB win most likely came from the region selection.
- OMIT removes one colour direction (the skin colour) and reads green; it keeps less of the colour-difference
  information that cancels noise, so it loses on clean video (S14, S22, S12) and does not recover compressed pulses.
- With A, B, C, Sub-band POS, Pbv weights and OMIT all failing, the evidence that the remaining error is in the input
  (compression) rather than in the colour-combining step is now strong.
