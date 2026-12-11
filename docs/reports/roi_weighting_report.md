# Quality-weighted ROI fusion — result (2026-12-11)

Criteria (written before): `docs/plans/roi_weighting_criteria.md`. Script: `ippg/experiments/roi_weighting.py`.
Raw: `outputs/roi_weighting/`. Dev 11, per-ROI RGB from the full simulation (clean + 7 degraded conditions).

| Arm | clean within 5 | clean MAE | S14 | S15 | degraded within 5 (all 7 pooled) | subjects losing > 2 | Pass |
|---|---|---|---|---|---|---|---|
| R0 today (pixel-weighted RGB, one POS) | 97.4 | 1.59 | 89.3 | 91.8 | 70.2 | – | – |
| R1 SNR-weighted pulses | 97.2 | 1.80 | 87.5 | 95.9 | 66.1 | S22 | no |
| R2 best single ROI | 94.1 | 3.06 | 75.0 | 85.7 | 58.9 | 4 | no |
| R3 SNR-weighted spectra | 96.2 | 2.08 | 82.1 | 91.8 | 62.3 | S14, S22 | no |
| forehead only (diagnostic) | 97.2 | 1.73 | 89.3 | 91.8 | 67.3 | – | – |
| cheeks only (diagnostic) | 96.4 | 1.89 | 83.9 | 95.9 | 54.0 | – | – |

## Verdict: no arm passes. Keep today's pixel-count-weighted average.
- Averaging all skin pixels *before* POS beats every "pick or weight per ROI" scheme, on clean and even
  more on degraded video. More pixels = less noise, and the per-ROI SNR in an 8 s window is itself noisy,
  so weighting by it adds error instead of removing it.
- Forehead carries most of the signal; cheeks alone fall apart under compression/shake (54%).
- S15 does gain from cheeks (91.8 → 95.9) but S14 and S22 lose; no net gain.
