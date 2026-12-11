# Full webcam simulation (degraded video frames) — result (2026-12-11)

Criteria (written before): `docs/plans/webcam_sim_full_criteria.md`. Scripts: `ippg/experiments/webcam_sim_extract.py`,
`webcam_sim_full.py`. Raw: `outputs/webcam_sim_full/`. Dev 11, 8 s, B1 pad 8, PPG waveform reference.
Whole live path re-run on each degraded copy (fresh MediaPipe tracker + skin calibration). Clean = existing cache exactly.

| Condition | within 5, B2 off | B2 on | change | shown (not poor) | within 5 of shown | weakest subjects |
|---|---|---|---|---|---|---|
| clean | 97.4 | 97.9 | +0.5 | 82% | 100.0 | S14 89, S15 92 |
| JPEG q50 | 85.6 | 85.6 | 0.0 | 42% | 98.8 | S15 22, S22 74 |
| JPEG q20 | 63.8 | 64.0 | +0.2 | 18% | 90.3 | S5 44, S22 44, S24 48 |
| MPEG-4 (mp4v, default) | 23.9 | 24.1 | +0.2 | 13% | 47.4 | most subjects < 40 |
| dark (40% + sensor noise) | 93.6 | 93.9 | +0.3 | 70% | 99.8 | S24 62, S15 84 |
| 320×240 | 96.2 | 96.0 | −0.2 | 80% | 99.6 | S15 82, S14 86 |
| shake (~3–4 px) | 96.9 | 97.1 | +0.2 | 77% | 100.0 | S14 84, S15 88 |
| combo (dark+shake+JPEG50) | 31.5 | 30.3 | **−1.2** | 5% | 37.9 | all |

Face/skin coverage stayed 100% in every condition (MediaPipe never lost the face).
Quality light pooled: good 99.6%, fair 91.7%, poor 52.1%.

## Q1 – where it breaks: **video compression**
Darkness, low resolution and small shaking cost 1–4 points. Compression is what breaks it: JPEG q50 −12,
JPEG q20 −34, MPEG-4 −74 points. Compression blocks wipe out the tiny colour change of the pulse
(about 0.4% of the skin brightness). This matches the cheap simulation, where only colour noise hurt.
Practical meaning:
- **Live camera in the browser**: frames reach the page decoded, usually from a raw or high-quality MJPEG
  stream, so this is closer to "clean"/"dark" than to q20. Still unproven without a webcam.
- **Uploaded video files** (.mp4/.webm from a phone or chat app) are heavily compressed. Expect poor
  results; the web page should warn that compressed files are unreliable.

## Q2 – B2: **fails here** (no condition gains ≥ 1 point; combo −1.2). The cheap simulation passed,
the full one does not → by the rule written before running, **B2 stays off**. (Code kept, as always.)

## Q3 – quality light: **passes again** (poor 47 points below good; hiding poor lifts every broken
condition; clean still shows 82%). Both simulations agree → **hide the number when poor** is recommended
and implemented (see below).
Caveat: under heavy compression even "fair" readings are unreliable (MPEG-4: fair 36%, combo: shown 38%).
Hiding below −1 dB (good + upper fair) would be safer there (pooled: shown 39%, 98.8%), but this was not a
pre-registered choice and is left as a possible follow-up.
