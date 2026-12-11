# Quality-weighted ROI fusion — criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only. Window 8 s, update 1 s, web path, B1 pad 8.
Input: per-ROI RGB from `webcam_sim_extract.py` (forehead, left cheek, right cheek). A frame counts only
when all three ROIs are valid (same frames as today), so every arm has readings at the same times.

## Arms
- **R0 baseline**: pixel-count-weighted RGB → POS → band-pass → FFT + B1 (today). Must match the
  existing clean result (97.4% within 5) on clean.
- **R1 SNR-weighted pulse**: each ROI → its own POS → band-pass; scale each to unit std; sum with
  weight = linear self-SNR (10^(dB/10)) of that ROI in this window; FFT + B1 on the sum.
- **R2 best ROI**: use only the ROI with the highest self-SNR in this window.
- **R3 SNR-weighted spectrum**: normalise each ROI's power spectrum to sum 1 in band, weight by linear
  self-SNR, sum, take the peak; B1 refine on the R1 signal around that peak.
- Diagnostic only (not candidates): forehead only, cheeks only.

## An arm passes if all hold (vs R0), on clean
1. Pooled within-5 >= R0 and pooled MAE <= R0.
2. S14 or S15 within-5 improves by >= 3.5 points.
3. No subject loses more than 2 points.
And on the degraded conditions from the full simulation (`webcam_sim_full`), pooled within-5 over all
degraded conditions together is >= R0's. If more than one arm passes: higher clean pooled within-5, then
higher degraded pooled within-5, then simpler (R2 < R1 < R3).
