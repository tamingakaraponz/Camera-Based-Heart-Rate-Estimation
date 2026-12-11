# Criteria: Sub-band POS with pulse-colour (Pbv) weights — stage 1 only — written before running, 2026-12-11

Plan: project library `research/SB_WEIGHT_PLAN.md` (v2) with reference code `research/sb_pos_weight_ref.py`.
Script: `ippg/experiments/sb_pos_weight.py`. Scope agreed: plan §6 steps 1–5 (clean only + gate). Earlier SB results:
`docs/reports/subband_pos_report.md`.

Data: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24); PPG reference only; raw readings; held-out and S3 untouched.

**Pbv measurement (§3.4)** on clean, every 8 s window: true HR from PPG → nearest rfft bin k* of the 240-sample
window → u (in-phase-with-G colour vector, unit length), φ (angle in the skin-free plane), coh = ‖u_p‖/‖v_p‖, |G[k*]|.
Drop windows with coh < 0.7 or PPG self-SNR < 0 dB (same SNR formula as the app, on the PPG spectrum).
Leave-one-subject-out: for subject i, pbv = |G|-weighted mean u of the other 10 subjects (unit length), μ = circular
mean φ, σ = max(circular std of φ over all their windows, 10°). The 10° floor is fixed and will not be changed.
Report also (not used to choose anything): φ drift from clean and coh on jpeg50, jpeg20, mp4v, dark, combo and
H.264 CRF18/23/28. Rule: mean |φ drift| > 30° → note "W is not expected to help bad conditions".

**Code check:** new SB0 (no weight) must reproduce the earlier SB8 clean ±5 = 93.9 within 0.5 points.

**Gate (clean only):** arms W1, W2, W3 (SBp2 known = 78.0, not re-run). An arm with clean ±5 < POS − 1 = 96.4 is
dropped and its bad conditions are not looked at. All dropped → stop SB entirely.
Only an arm that passes the gate is run on the other conditions and judged by plan §5 rules 1–4.
