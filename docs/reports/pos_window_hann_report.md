# Report: POS window length (idea B) and Hann overlap-add (idea C) — 2026-12-11

Criteria (written before running): `docs/plans/pos_window_hann_criteria.md`
Script: `ippg/experiments/pos_window_hann.py` · readings: `outputs/pos_window_hann/readings.csv`
Dev 11, PPG reference, raw readings. Held-out and Subject 3 not touched. POS arm matches LiveEstimator exactly (asserted).

**Verdict: no arm passes. Keep POS at 1.6 s with plain overlap-add.**

## ±5 BPM raw (%)

| arm | clean | jpeg50 | jpeg20 | mp4v | dark | lowres | shake | combo | **bad** | ±3 all | MAE all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **POS 1.6 s** | 97.4 | 85.6 | 63.8 | 23.9 | 93.6 | 96.2 | 96.9 | 31.5 | **59.7** | 67.2 | 12.11 |
| B 1.0 s | 97.1 | 85.3 | 65.2 | 24.4 | 93.9 | 96.7 | 96.7 | 31.5 | 60.1 | 67.3 | 11.47 |
| B 2.4 s | 97.6 | 83.9 | 62.9 | 23.4 | 93.9 | 95.8 | 97.4 | 29.1 | 58.6 | 66.2 | 12.46 |
| B 3.2 s | 96.5 | 84.1 | 61.0 | 22.2 | 93.4 | 95.5 | 96.5 | 28.2 | 57.8 | 65.8 | 12.95 |
| C (Hann, 1.6 s) | 96.9 | 84.1 | 59.6 | 21.3 | 93.6 | 96.0 | 96.9 | 29.5 | 57.6 | 65.7 | 12.97 |
| **B 1.0 s + C** (pre-registered B+C: best B length) | 96.9 | 85.4 | 67.2 | 29.1 | 92.9 | 96.4 | 96.9 | 33.6 | 61.7 | 68.1 | 9.88 |
| B 2.4 s + C (extra) | 97.7 | 83.0 | 61.0 | 22.0 | 93.8 | 96.4 | 97.2 | 28.2 | 57.6 | 65.7 | 12.96 |
| B 3.2 s + C (extra) | 96.9 | 82.5 | 59.8 | 22.5 | 92.9 | 95.3 | 97.1 | 28.2 | 57.2 | 64.5 | 13.17 |

Shown-only (SNR ≥ −2 dB) ±5, bad conditions: POS 75.2 (55.3% shown) · B1.0+C 81.3 (52.1% shown).

## Check against the rules
| arm | 1 clean (≥ −0.5, no subject −2) | 2 bad ≥ +2 | 3 shake/lowres | result |
|---|---|---|---|---|
| B 1.0 | fail (S14 89→82) | fail (+0.4) | ok | fail |
| B 2.4 | ok | fail (−1.1) | ok | fail |
| B 3.2 | fail (S12, S22) | fail | ok | fail |
| C | fail (S14) | fail (−2.1) | ok | fail |
| B 1.0 + C | fail (−0.52; S14 89→82, S15 92→90) | fail (+1.98) | ok | fail |

## What we learned
- **Longer windows (2.4, 3.2 s) and Hann alone make compressed video worse.** Longer windows give alpha more
  data, but the compressed noise is not stationary over 2–3 s, so one alpha fits it worse.
- **Shorter window + Hann (1.0 s + C) is the only arm that moves compressed video the right way**
  (jpeg20 +3.4, mp4v +5.2, MAE 12.1 → 9.9) but it misses both rules by a hair and costs S14 7 points on clean video.
  S14 has fast heart-rate swings (RSA); a 1.0 s window is shorter than one beat at low HR, so alpha gets noisier.
- Eight arms were run; the best-looking one partly reflects picking the maximum among many. Not adopted.
- With A (alpha), B (length) and C (taper) all failing, **POS's own settings are not where the remaining error is.**
  The gap is in the input (compression, low light), which matches P1.

## Possible follow-up (not run)
If compressed input matters later, 1.0 s + Hann is the only lead from this family; it would need its own
pre-written test that also protects S14 (for example on a different set of compressed copies), not a re-tune here.
