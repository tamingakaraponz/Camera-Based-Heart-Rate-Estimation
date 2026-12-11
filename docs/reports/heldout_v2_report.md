# Report: held-out v2 (S4, 17, 20, 23, 25) — run once, 2026-12-11

Method frozen in `docs/FINAL_METHOD.md`; criteria written and pushed before the run
(`docs/plans/heldout_v2_criteria.md`, primary threshold raised 90 → 95% by the user before the run).
Script `ippg/experiments/heldout_v2.py --score`, run once (locked). Reference: contact PPG waveform only.

## Result (clean original videos)
| | held-out v2 | dev 11 | rule | verdict |
|---|---|---|---|---|
| **Raw within ±5 BPM** | **93.1%** (n = 245) | 97.4% | ≥ 95% | **FAIL** (would pass the original 90%) |
| Number on screen within ±5 | 97.0%, shown 82% | 100%, 82% | ≥ 95%, ≥ 70% | pass |
| Subjects below 85% | 1 (S4 83%) | 0 | ≤ 1 | pass |
| MAE raw | 2.52 BPM | 1.59 | ≤ 3 | pass |

Per subject raw ±5: S4 83 · S17 91 · S20 91 · S23 100 · S25 98.

**Reading (as written before the run):** primary fails → the method does not reach the dev level on new people;
the dev number (97.4%) is somewhat optimistic. The gap is 4.3 points. What the user sees on screen stays accurate
(97.0%) because most wrong readings are flagged "poor" and hidden: of the 16 wrong clean readings in S4/S17/S20,
12 were "poor" and hidden.

Notes (observations, not used to change anything): S4 is a short recording (35 readings) and its PPG reference
itself jumps by ~20 BPM between neighbouring windows (e.g. 114 → 91 BPM at 13–14 s), so some S4 misses may be
reference noise; S17's misses are one 5 s stretch reading ~45–55 BPM (half-rate) while PPG says ~88.

## Compressed copies (descriptive only)
| H.264 | raw ±5 | dev | on screen ±5 | shown |
|---|---|---|---|---|
| CRF18 | 68.6% | 69.7% | 96.9% | 27% |
| CRF23 | 59.6% | 56.7% | 98.4% | 25% |
| CRF28 | 22.0% | 12.7% | 41.2% | 14% |

Same picture as dev: compression is the main limitation. With hide-poor the shown numbers stay accurate up to CRF23,
but only ~1 reading in 4 is shown. S23 (strong pulse) survives even CRF28 (70%).

Quality light (all conditions pooled): good 97.3% (n 223), fair 84.8% (138), poor 42.3% (619) → still separates well.
