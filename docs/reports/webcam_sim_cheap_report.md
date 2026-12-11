# Cheap webcam simulation (cached RGB) — result (2026-12-11)

Criteria (written before): `docs/plans/webcam_sim_cheap_criteria.md`. Script: `ippg/experiments/webcam_sim_cheap.py`.
Raw: `outputs/webcam_sim_cheap/`. Dev 11, 8 s, B1 pad 8, PPG waveform reference, seeds 0–2 pooled.

| Condition | within 5, B2 off | B2 on | change | shown (not poor) | within 5 of shown | worst subject |
|---|---|---|---|---|---|---|
| clean | 97.4 | 97.9 | +0.5 | 82% | 100.0 | S14 89.3 |
| noise ×1 | 76.7 | 77.8 | +1.1 | 18% | 98.4 | S14 40.5 |
| noise ×2 | 37.6 | 38.8 | +1.2 | 2% | 95.1 | S12 15.5 |
| noise ×4 | 15.4 | 15.7 | +0.3 | 1% | 82.4 | S12 3.0 |
| drop 10% | 97.4 | 97.6 | +0.1 | 82% | 100.0 | S14 88.8 |
| drop 25% | 97.3 | 97.2 | −0.2 | 80% | 99.8 | S14 88.8 |
| 15 FPS | 96.4 | 96.7 | +0.3 | 69% | 99.2 | S14 89.3 |
| jitter 10 ms | 97.8 | 98.1 | +0.3 | 82% | 99.7 | S14 89.4 |
| light drift | 97.4 | 97.9 | +0.5 | 82% | 100.0 | S14 89.3 |
| combo | 30.6 | 30.8 | +0.2 | 2% | 92.6 | S14 9.9 |

Quality light pooled over everything (B2 off): good 100.0% (n 4513), fair 98.8% (n 2039), poor 47.3% (n 7630).

## Q1 – where it breaks
Only **noise on the colour signal** breaks it. Dropped frames (even 25%), 15 FPS, clock jitter and slow
light changes cost ≤ 1 point (POS normalisation removes slow gain changes completely). Noise equal to the
pulse size (×1) already drops it to 77%. Whether a real webcam adds that much noise to the *face-average*
colour is the open question → answered by the full simulation (compression, dark, etc.).

## Q2 – B2 tracker: **passes the cheap rule** (+1.1 and +1.2 in two conditions, no drop > 0.5; clean
+0.5, MAE 1.59 → 1.36). Not adopted yet: the rule needs the full simulation to agree.

## Q3 – quality light: **passes**. Poor is 53 points worse than good. Hiding "poor" lifts every broken
condition to 93–98% within 5 while still showing 82% of readings on clean video. The price: on very noisy
input it shows almost nothing (1–18%), which is the honest answer ("กำลังวัด").
Exploratory curve (all conditions pooled): hide below −4 dB → show 61%, 95.0%; −3 dB → 53%, 98.3%;
−2 dB (today) → 46%, 99.6%. Not re-tuned from this run.
