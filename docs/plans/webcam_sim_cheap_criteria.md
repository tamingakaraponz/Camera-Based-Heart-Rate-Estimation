# Cheap webcam simulation (cached RGB) — criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only, from the original clean timeline (degrading the video never touches the PPG).
Settings: LiveEstimator web path (30 FPS grid, no DWT, max gap 0.5 s), 8 s window, B1 pad 8.
Degradations act on the cached per-frame mean RGB, seeded (seeds 0, 1, 2; results pooled over seeds).

## Conditions
| name | what changes |
|---|---|
| clean | nothing |
| noise1 / noise2 / noise4 | Gaussian noise added per frame and channel, std = k × the subject's band-passed (0.6–3 Hz) G std, k = 1, 2, 4 |
| drop10 / drop25 | 10% / 25% of frames removed at random (pushed as missing) |
| fps15 | every second frame removed (15 FPS camera) |
| jitter | timestamps shifted by N(0, 10 ms), then sorted (webcam clock jitter) |
| light | gain × (1 + 0.03·sin(2π·0.05·t)) plus a ±2% auto-exposure step every 10 s |
| combo | noise2 + drop10 + jitter + light |

## Questions and pass rules
**Q1 – Where does it break?** Report pooled within-5 per condition (B1, tracker off). "Breaks" = within-5 < 90%.

**Q2 – Should B2 (peak tracker) be turned on?** Compare tracker on vs off per condition.
B2 is recommended only if all hold:
1. Pooled within-5 improves by >= 1 point in at least 2 degraded conditions.
2. It drops by no more than 0.5 point in clean and in every other condition.
Otherwise it stays off (code kept).

**Q3 – Does the quality light (self-SNR) separate good from bad readings?** Using the current cut-offs
(good >= 0 dB, fair >= -2 dB, poor below), tracker off, pooled over all conditions:
1. within-5 of "poor" readings is at least 15 points lower than of "good" readings, and
2. hiding "poor" readings raises within-5 of what is shown by >= 1 point in every condition with
   within-5 < 95%, while still showing >= 80% of readings in clean.
If both hold, "hide the number when poor" is recommended. Threshold re-tuning is exploratory only
(reported as a curve, not adopted from this run).
