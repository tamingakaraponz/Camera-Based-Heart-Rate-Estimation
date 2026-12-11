# Report: Sub-band POS with pulse-colour (Pbv) weights — stage 1 — 2026-12-11

Criteria (written before running): `docs/plans/sb_weight_criteria.md` · plan v2 + reference code in the project
library (`research/SB_WEIGHT_PLAN.md`, `research/sb_pos_weight_ref.py`) · script `ippg/experiments/sb_pos_weight.py`
· raw output `outputs/sb_pos_weight/stage1.md`. Dev 11, PPG reference, raw readings. Held-out and S3 untouched.

**Verdict: W1, W2 and W3 all fail the clean-video gate (≥ 96.4). Sub-band POS is stopped. Keep POS.**
Degraded conditions were not run for any W arm (as agreed).

## Checks before the result
- Port = reference code: max |difference| 0 on 50 random windows × 5 weightings.
- Code check: new SB0 clean ±5 = 93.9 = earlier SB8 (within 0.5) ✓
- Synthetic (pulse along Pbv + specular 0.7 Hz + red 2.5 Hz + 2 Hz noise with R/B opposite and G 90° off):
  POS / SB0 / SBp2 119.6 (wrong) · **W1 75.3, W3 75.3 (right)** · W2 119.6 (wrong — it keeps the |Z|/energy factor,
  which favours that noise; the plan expected 75 with the research thread's own synthetic). W1/W3 work as designed.

## Clean video ±5 BPM (leave-one-subject-out Pbv)
| arm | clean ±5 | gate ≥ 96.4 |
|---|---|---|
| POS | 97.4 | — |
| SB0 (no weight) | 93.9 | — |
| W1 (cos² to Pbv) | 93.4 | fail |
| W2 (W1 × paper weight, fixed) | 80.4 | fail |
| W3 (Gaussian of angle × coh²) | 87.3 | fail |
| SBp2 (known, earlier run) | 78.0 | fail |

Per subject (POS / SB0 / W1 / W2 / W3): S1 100/95/95/85/88 · S5 100/100/100/88/100 · S8 98/96/98/89/98 ·
S12 100/96/91/77/86 · S13 100/100/100/84/96 · S14 89/73/73/62/54 · S15 92/94/98/76/65 · S16 100/100/100/95/98 ·
S18 100/98/96/82/96 · S22 96/91/88/79/89 · S24 96/90/90/67/90

Pbv weights do not recover what SB loses: W1 ≈ SB0. The loss of SB vs POS (S14 89 → 73, S1, S12, S22, S24) is not
caused by wrongly coloured noise bins, so weighting by colour cannot fix it (consistent with cause 2 in
`subband_pos_report.md`: one alpha per bin).

## Useful by-product: the measured pulse colour (Pbv)
## Pbv per subject (clean, kept windows)

| subject | kept | dropped coh<0.7 | dropped PPG SNR<0 | pbv R, G, B (own) | φ (deg) | coh mean |
|---|---|---|---|---|---|---|
| S1 | 41 | 0 | 0 | 0.39, 0.80, 0.44 | 155.8 | 0.95 |
| S5 | 41 | 0 | 0 | 0.36, 0.75, 0.56 | -178.9 | 0.96 |
| S8 | 57 | 0 | 0 | 0.45, 0.73, 0.51 | 162.1 | 0.97 |
| S12 | 55 | 1 | 0 | 0.32, 0.83, 0.46 | 165.4 | 0.97 |
| S13 | 57 | 0 | 0 | 0.34, 0.79, 0.51 | 172.4 | 0.96 |
| S14 | 41 | 8 | 7 | 0.31, 0.77, 0.56 | -176.8 | 0.93 |
| S15 | 48 | 1 | 0 | 0.44, 0.79, 0.43 | 146.2 | 0.93 |
| S16 | 58 | 0 | 0 | 0.30, 0.81, 0.51 | 173.4 | 0.96 |
| S18 | 51 | 6 | 0 | 0.34, 0.79, 0.52 | 173.7 | 0.88 |
| S22 | 52 | 5 | 0 | 0.38, 0.78, 0.50 | 162.0 | 0.93 |
| S24 | 46 | 0 | 2 | 0.26, 0.83, 0.49 | 173.5 | 0.99 |

All 11: pbv = 0.348, 0.789, 0.506 · μ = 168.0° · σ between subjects (of per-subject φ) = 10.5° · σ over all windows = 16.1°

## Pulse-bin colour on degraded copies (report only, all windows at the true-HR bin)

| condition | mean abs φ drift vs clean μ (deg) | coh mean | coh < 0.7 share |
|---|---|---|---|
| clean | 12.9 | 0.93 | 4% |
| jpeg50 | 17.8 | 0.91 | 6% |
| jpeg20 | 28.3 | 0.86 | 14% |
| mp4v | 53.5 | 0.70 | 42% |
| dark | 14.0 | 0.95 | 3% |
| combo | 34.8 | 0.80 | 25% |
| h264_crf18 | 25.0 | 0.85 | 14% |
| h264_crf23 | 31.1 | 0.81 | 22% |
| h264_crf28 | 52.5 | 0.75 | 35% |

Mean |φ drift| over bad conditions = 29.7° → ≤ 30°.


## What it means
- **Pbv measured on UBFC (normalised R, G, B) = 0.35, 0.79, 0.51**, close to the literature value
  (~0.27, 0.80, 0.54). Between subjects the angle varies by only ~10° (σ over all windows 16°) → the pulse colour is
  nearly the same for everyone, as de Haan & van Leest (2014) say. S14 has the most dropped windows (fast HR changes).
- **Compression rotates the pulse colour.** At the true-HR bin, the colour angle drifts 18° (JPEG50), 28° (JPEG20),
  25° (H.264 CRF18), 31° (CRF23), 53° (CRF28, mp4v) from the clean value, and phase coherence drops
  (coh < 0.7 in 3–4% of clean windows, 22% at CRF23, 35–42% at CRF28/mp4v). Darkness does not rotate it (14°).
  So compression does not only shrink the pulse; it also bends its colour, which any colour-direction method
  (POS, PBV, Pbv weights) relies on.
- Mean drift over the "bad" set = 29.7° (just under the 30° flag).
- Possible later use (not run): the angle between the detected peak's colour and Pbv as an extra quality check
  alongside SNR (a peak whose colour is far from blood is likely noise).
