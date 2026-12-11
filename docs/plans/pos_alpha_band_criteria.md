# Criteria: POS alpha from the pulse band (idea A) — written before running, 2026-12-11

Plan: `POS_ALPHA_BAND_PLAN.md`. Script: `ippg/experiments/pos_alpha_band.py`.
Data: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24) × conditions clean, jpeg50, jpeg20, mp4v, dark, lowres,
shake, combo (`outputs/webcam_sim_full/frames`). Reference = PPG waveform only. Held-out and Subject 3 untouched.

Arms: **POS** (current) · **A1** (rolling-mean normalise, band-pass S1/S2 over the 8 s window, alpha from the
filtered S1/S2 per 1.6 s window, pulse from unfiltered S1/S2) · **A1f** (same but pulse from filtered S1/S2) ·
**A2** (per-window: alpha from linearly detrended S1/S2; everything else as POS).
Everything after POS is unchanged (band-pass 0.6–3 Hz order 6, max bin + B1 pad 8, 8 s window, 1 s update).

Main metric: raw readings (no hiding, no EMA) within ±5 BPM of the PPG reference.
"Bad conditions" = jpeg50 + jpeg20 + mp4v + dark + combo pooled.

An arm **passes** only if all hold, compared with POS:
1. clean: pooled ±5 ≥ POS − 0.5 points, and no subject drops more than 2 points
2. bad conditions pooled: ±5 ≥ POS + 3 points
3. shake and lowres: each drops by no more than 1 point
4. Python time per reading ≤ 2 × POS

Several pass → highest bad-condition ±5; tie → simpler (A2 < A1 < A1f).
None passes → keep POS, record the result in KNOWN_PROBLEMS.
Secondary (reported, not judged): ±3, MAE, per subject, shown-only ±5 and % shown with hide-poor (SNR < −2 dB).

Before the real run, a synthetic check must pass: slow large drift + small 1 Hz noise opposite in S1/S2 →
A1 reads the true pulse where POS reads the noise; clean synthetic pulse → all arms read it within 1 BPM.
