# Report: POS alpha from the pulse band (idea A) — 2026-12-11

Criteria (written before running): `docs/plans/pos_alpha_band_criteria.md` · plan: `docs/plans/POS_ALPHA_BAND_PLAN.md`
Script: `ippg/experiments/pos_alpha_band.py` · readings: `outputs/pos_alpha_band/readings.csv`
Dev 11, PPG reference, raw readings (no hiding, no EMA). Held-out and Subject 3 not touched.

**Verdict: no arm passes. Keep POS as it is.**

## Synthetic self-check (passed)
Slow large drift + small 54 BPM noise opposite in S1/S2, true pulse 72 BPM:
POS 53.7 · A1 72.5 · A1f 72.5 · A2 72.5 · clean signal: all 71.5. The code does what it was designed to do.

## Dev 11 × 8 conditions, ±5 BPM raw (%)

| arm | clean | jpeg50 | jpeg20 | mp4v | dark | lowres | shake | combo | **bad pooled** |
|---|---|---|---|---|---|---|---|---|---|
| POS (current) | 97.4 | 85.6 | 63.8 | 23.9 | 93.6 | 96.2 | 96.9 | 31.5 | **59.7** |
| A1 | 95.7 | 79.4 | 52.5 | 19.1 | 91.9 | 94.8 | 95.1 | 25.5 | 53.7 |
| A1f | 95.5 | 79.9 | 54.6 | 22.4 | 91.7 | 94.5 | 95.3 | 24.8 | 54.7 |
| A2 | 97.2 | 85.8 | 63.3 | 23.9 | 93.6 | 96.2 | 96.9 | 30.5 | 59.4 |
| A1n (diagnostic) | 96.4 | 79.0 | 52.7 | 18.7 | 92.2 | 95.5 | 95.8 | 24.6 | 53.4 |

±3 / MAE (all conditions): POS 67.2 / 12.11 · A1 63.5 / 14.58 · A1f 63.7 / 13.87 · A2 66.9 / 12.31 · A1n 63.6 / 14.60
Clean per subject (POS/A1/A2): S12 100/96/100 · S14 89/86/88 · S22 96/86/95 · S24 96/96/98, others equal.
Shown-only (SNR ≥ −2 dB) ±5: clean POS 98.7 / A1 97.8 / A2 98.7; jpeg50 94.8 / 87.9 / 93.7; jpeg20 79.8 / 62.1 / 79.1.
Time per reading: POS 5.6 ms, A1 4.4, A2 27.0 (scipy `detrend` per window; could be vectorised, irrelevant since A2 does not help).

| arm | 1 clean | 2 bad +3 | 3 shake/lowres | 4 time | result |
|---|---|---|---|---|---|
| A1 | fail (−1.7; S12, S14, S22 drop) | fail (−6.0) | fail | ok | fail |
| A1f | fail | fail (−5.0) | fail | ok | fail |
| A2 | ok (−0.2) | fail (−0.3) | ok | fail | fail |

## Why it failed — what we learned
1. **The loss comes from the rolling-mean normalisation, not from the filtered alpha.** A1n (rolling normalisation,
   raw alpha) is as bad as A1 (bad 53.4 vs 53.7, clean 96.4 vs 95.7). Swapping raw alpha for band alpha on top of it
   changes almost nothing.
   Likely cause: dividing every frame by a 1.6 s moving average puts a box filter into the denominator. A 1.6 s box
   has a side lobe near 0.9 Hz, so part of the pulse-band signal leaks into the denominator and distorts the
   pulse differently in every frame. POS's per-window normalisation uses one constant per window and has no such leak.
   → **Per-window normalisation is a strength of POS; do not replace it.**
2. **Alpha from raw S1/S2 is not the bottleneck.** A2 removes the slow trend before alpha and lands within 0.3 points
   of POS everywhere; A1 vs A1n shows band-limited alpha is roughly neutral. Real noise in these videos is not shaped
   like the toy example (big slow drift + small in-band noise pointing opposite ways in S1/S2).
3. **The synthetic win did not carry over.** A designed example can show a mechanism works; it cannot show that the
   mechanism matters for real data. This is why the criteria were judged on the 11 videos.

## Next
- Idea A closed. Ideas B (window length) and C (Hann overlap-add) remain cheap; D (per-person blood direction) untested.
- Compression (P1) still looks like signal loss before POS, which no choice of alpha can recover.
