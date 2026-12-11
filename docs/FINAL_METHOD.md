# Final method (frozen 2026-12-11)

From this date the method below is **frozen**: no setting changes before or after the held-out v2 run.
Code: `ippg/live_monitor.py`, `ippg/ippg_v2_refactored.py`, `ippg/web_reference.py`, `ippg/skin_select/` on `main`
(commit 351a046 core files; identical on `archive`). The web app (`web/`) implements the same steps.

| Step | Setting |
|---|---|
| Face + regions | MediaPipe Face Landmarker; forehead + left cheek + right cheek |
| Skin pixels | skin selection S3+F2 (3 s calibration) |
| Colour per frame | pixel-weighted mean RGB of the three regions |
| Update | every 1 s (`UPDATE_SECONDS = 1.0`), using the last 8 s (`WINDOW_SECONDS = 8.0`) |
| Resampling | 30 FPS grid (`WEB_FPS`), no DWT denoise |
| Pulse from colour | POS, 1.6 s sub-windows, overlap-add (`pos_window_seconds = 1.6`) |
| Band-pass | Butterworth order 6, 0.6–3.0 Hz, zero-phase |
| Heart rate | FFT peak in 0.6–3.0 Hz with zero-padding ×8 (B1, `PAD_FACTOR = 8`) |
| Peak tracker | B2 code kept, **off** (`tracking = False`) |
| Quality light | self-SNR: good ≥ 0 dB, fair ≥ −2 dB, poor < −2 dB |
| Screen number | EMA 0.8 on the new value (`DISPLAY_EMA_ALPHA = 0.8`); hidden ("--") while poor (`HIDE_POOR = True`) |
| Warnings | compressed-file and low-light warnings in the web app (from PR #4) |

## Accuracy on the 11 dev subjects (reference = contact PPG waveform only)
- Raw reading within ±5 BPM: **97.4%**, MAE 1.59 BPM (n = 577; worst subject S14 89.3%).
- Number on screen (EMA 0.8, hide poor): **100%** within ±5, 82% of readings shown.
- Compressed copies (H.264, raw ±5): CRF18 69.7%, CRF23 56.7%, CRF28 12.7% → known limitation.

## Tried and rejected (all on dev 11, criteria written before each run)
Alpha band (A1/A1f/A2/A1n), POS sub-window 1.0/2.4/3.2 s and Hann (B, C), Sub-band POS (paper weight, no
weight, 4 s, Hann, fixed denominator), Sub-band POS with pulse-colour weights (W1–W3), OMIT. Reports in
`docs/reports/`. None beat POS; compression erases the pulse (cheeks worst, forehead best).

## Data use
Dev: S1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24. Excluded: S3. Old held-out (used once): S9, 10, 11.
Held-out v2 (never used before this date): S4, 17, 20, 23, 25 → `docs/plans/heldout_v2_criteria.md`.
