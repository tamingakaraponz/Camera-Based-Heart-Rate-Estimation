# FFT tweaks for S14 — pass/fail criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only (`window_reference_hz`, which already uses a Hann window).
Settings: web path (30 FPS grid, no DWT), window 8 s, update 1 s, B1 pad 8. Same cached RGB for every arm.
Only the step after the band-pass changes (how the BPM is read from the spectrum).

## Arms
- **A0 baseline**: current LiveEstimator (rectangular, max bin, B1 refine ±1 coarse bin). Must reproduce
  LiveEstimator's BPM exactly (assert).
- **A1 Hann**: multiply the window by a Hann window before both the coarse and the padded FFT; rest as A0.
- **A2 harmonic**: choose the coarse peak by score P(f) + 0.5·P(2f) (P at 2f by linear interpolation);
  B1 refine as A0 on the plain spectrum.
- **A3 centroid**: as A0, but the BPM is the power-weighted mean frequency of the padded spectrum within
  ±1 coarse bin of the coarse peak, instead of its maximum.
- Combinations (e.g. Hann + centroid) are run only if at least two single arms pass; reported as exploratory.

## An arm passes if all hold (vs A0)
1. Pooled within-5 BPM >= A0.
2. Pooled MAE <= A0.
3. S14 within-5 improves by >= 3.5 points (about 2 readings).
4. No subject loses more than 2 points of within-5.

If more than one arm passes, prefer the higher pooled within-5, then the higher S14, then the simpler
(A1 < A3 < A2). A passing arm is a candidate only; adopting it in the app/web is a separate step.
