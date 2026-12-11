# Criteria: Sub-band POS (SB) — written before running, 2026-12-11

Plan: `SUBBAND_POS_PLAN.md`. Script: `ippg/experiments/subband_pos.py` (synthetic self-check passed before the dev run:
clean / two noises / light drift — SB8w 75.3 / 75.3 / 75.3, POS 75.3 / 149.7 / 75.3).

Data: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24) × clean, jpeg50, jpeg20, mp4v, dark, lowres, shake, combo,
h264_crf13, h264_crf18, h264_crf23, h264_crf28, h264_crf33. Reference = PPG waveform only. Raw readings
(no hiding, no EMA). Held-out and Subject 3 untouched. Everything after the pulse step unchanged.

Arms (fixed): **SB8w (main)** · SB8 · SB4w · SB8wH — see the plan, section 3.

Groups:
- "bad" = jpeg50 + jpeg20 + mp4v + dark + combo pooled (same as ideas A/B/C)
- "H.264 damaged" = the H.264 CRF levels where POS raw ±5 is more than 2 points below POS clean (computed
  mechanically from this same run, before looking at SB numbers); pooled. If none qualifies, rule 2 uses "bad" only.

An arm **passes** only if all hold, compared with current POS:
1. clean: pooled ±5 ≥ POS − 0.5 points, and no subject drops more than 2 points
2. "bad" ±5 ≥ POS + 3 points **or** "H.264 damaged" ±5 ≥ POS + 3 points; the other group not worse by more than 1 point
3. shake and lowres: each drops by no more than 1 point
4. Python time per reading ≤ 2 × POS
5. Quality light still separates: among SB readings rated good (SNR ≥ 0 dB) ≥ 95% within ±5 and among poor
   (SNR < −2 dB) < 60% within ±5, pooled over all conditions. Failing only rule 5 = "conditional pass"
   (SNR thresholds would need re-tuning before use).

Several pass → the main arm if it passes, else highest "bad" ±5. If only a non-main arm passes, the report must say
it was chosen after seeing results and needs confirmation on other data before use.
None passes → keep POS; record in KNOWN_PROBLEMS.
