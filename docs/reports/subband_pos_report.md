# Report: Sub-band POS (SB) — 2026-12-11

Criteria (written before running): `docs/plans/subband_pos_criteria.md` · plan: `docs/plans/SUBBAND_POS_PLAN.md`
Script: `ippg/experiments/subband_pos.py` (`--parallel` runs one process per condition) · readings:
`outputs/subband_pos/readings.csv`. Dev 11 × 13 conditions, PPG reference, raw readings.

Synthetic self-check passed before the run (two noises at different frequencies and colour directions:
POS 149.7 BPM wrong, all SB arms 74.4–75.3 right; clean and +3 % light drift: all arms right).

**Verdict: every SB arm fails every rule. Keep POS.**

## ±5 BPM raw (%)
| arm | clean | jpeg50 | jpeg20 | mp4v | dark | lowres | shake | combo | CRF13 | CRF18 | CRF23 | CRF28 | CRF33 | bad | H.264 | MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **POS** | **97.4** | 85.6 | 63.8 | 23.9 | 93.6 | 96.2 | 96.9 | 31.5 | 84.1 | 69.7 | 56.7 | 12.7 | 4.5 | **59.7** | **45.5** | 17.3 |
| SB8w (main) | 65.0 | 24.1 | 15.3 | 6.4 | 45.1 | 61.7 | 75.2 | 13.9 | 15.6 | 7.8 | 10.4 | 3.6 | 3.6 | 20.9 | 8.2 | 28.7 |
| SB8 (no w) | 93.9 | 72.1 | 52.0 | 20.6 | 87.5 | 91.7 | 91.7 | 26.5 | 54.6 | 41.6 | 33.6 | 7.3 | 3.3 | 51.8 | 28.1 | 21.1 |
| SB4w | 93.8 | 60.1 | 36.6 | 13.9 | 82.3 | 93.1 | 93.2 | 24.1 | 44.7 | 27.4 | 25.8 | 5.9 | 5.0 | 43.4 | 21.8 | 22.0 |
| SB8wH | 73.0 | 25.0 | 13.9 | 5.9 | 46.3 | 73.8 | 81.3 | 16.3 | 16.3 | 9.0 | 9.2 | 2.9 | 5.0 | 21.5 | 8.5 | 27.8 |

"H.264" = all five CRF levels (all are > 2 points below clean under POS, as defined before the run).
Quality light, ±5 among good / poor readings: POS 90.6 / 40.9 · SB8w 33.4 / 13.5 · SB8 81.2 / 31.2.
Time per reading (parallel run, compare within the row): POS 12.0 ms · SB8 0.9 · SB4w 12.6.

## Why it fails — likely causes
1. **The paper's weight w punishes the pulse itself.** w = |Z| / |R+G+B| favours bins whose colour change has little
   total brightness. The blood pulse changes brightness a lot (R+G+B ≈ 1.6 in pulse units), while camera colour noise
   and compression chroma noise change colour with little total brightness → w boosts the noise over the pulse.
   In the paper the main noise was motion/specular light during running, which *is* brightness-heavy, so w helped there.
   (SB8w clean 65.0 vs SB8 93.9 shows w alone costs ~29 points.)
2. **One alpha per bin removes POS's useful constraint.** POS uses one alpha for the whole band, chosen mostly by
   the pulse; noise at other frequencies has to live with that alpha and is partly cancelled. With an alpha per bin,
   every noise bin gets its own "best" mix and is kept at full strength, so 20 noise bins compete with 1–2 pulse bins.
   (SB8 without w still loses 3.5 points on clean video and 8 on bad conditions.)
3. More bins (8 s, 20 bins) did not help relative to fewer (4 s, 10 bins), unlike the paper.

## Notes for the Pbv-weighting idea (research thread)
Cause 1 suggests weighting by **closeness to the pulse colour direction (Pbv)** instead of by low brightness is the
right direction in principle. But it would have to beat SB8 (clean 93.9, bad 51.8) by a lot just to reach POS;
cause 2 limits any SB variant. Worth at most one cheap check, with POS as the bar.

## Follow-up (after the first run, diagnostic only — not a pre-registered arm)
The research thread pointed out that |R+G+B| (a complex sum) can come close to 0 when the channel phases cancel,
which blows up noise bins. Re-run with the denominator replaced by total colour energy
sqrt(|R|² + |G|² + |B|²) + eps ("SB8wN"):

| arm | clean | bad | H.264 | quality good / poor ±5 |
|---|---|---|---|---|
| POS | 97.4 | 59.7 | 45.5 | 90.6 / 40.9 |
| SB8 (no w) | 93.9 | 51.8 | 28.1 | 81.2 / 31.2 |
| SB8w (paper w) | 65.0 | 20.9 | 8.2 | 33.4 / 13.5 |
| SB8wN (fixed denominator) | 78.0 | 31.0 | 11.1 | 46.8 / 16.0 |

The near-zero denominator explains part of the damage (65.0 → 78.0 on clean), but any |Z|-based weight is still
much worse than no weight (93.9), and no SB arm reaches POS. Conclusion unchanged: keep POS.
