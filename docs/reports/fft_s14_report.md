# FFT read-out tweaks for S14 — result (2026-12-11)

Criteria (written before): `docs/plans/fft_s14_criteria.md`. Script: `ippg/experiments/fft_s14.py`. Raw: `outputs/fft_s14/`.
Dev 11, 8 s window, B1 pad 8, web path, 577 readings, PPG waveform reference. A0 reproduces LiveEstimator exactly.

| Arm | within 5 | within 3 | MAE | S14 | S15 | subjects losing > 2 pts | Pass |
|---|---|---|---|---|---|---|---|
| A0 baseline | 97.4 | 90.6 | 1.59 | 89.3 | 91.8 | – | – |
| A1 Hann | 96.7 | 88.4 | 1.99 | 91.1 | 87.8 | S1, S15, S22 | no |
| A2 harmonic | 97.1 | 90.3 | 1.78 | 89.3 | 91.8 | S22 | no |
| A3 centroid | 97.4 | 91.3 | 1.62 | 89.3 | 91.8 | – | no (S14 unchanged) |
| Hann + centroid (exploratory) | 95.0 | 84.7 | 2.26 | 91.1 | 83.7 | 5 subjects | no |
| Hann + harmonic (exploratory) | 96.2 | 87.9 | 2.31 | 91.1 | 87.8 | 4 subjects | no |

## Verdict: no arm passes. Keep the current read-out (rectangular, max bin, B1).

- Hann fixes 1 S14 reading (89.3 → 91.1, below the 3.5-point bar) but widens the peak, which costs
  S15 and S22 more than it gains. Even though the PPG reference uses Hann, matching it does not help.
- Harmonic scoring changes almost nothing (the fundamental is already the strongest peak) and hurts S22.
- Centroid is neutral overall (within-3 +0.7) and does not move S14.
- Reading: S14's errors are not a read-out problem. The iPPG spectrum's energy really sits somewhere
  else than the PPG's in those windows; a fix must come earlier (signal quality) or later (tracking over time).
