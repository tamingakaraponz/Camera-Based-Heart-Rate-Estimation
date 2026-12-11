# Criteria: OMIT (Face2PPG) — written before running, 2026-12-11

Paper: Álvarez Casado & Bordallo López, "Face2PPG", arXiv 2202.04101 (v3 2023). Implementation follows pyVHR's
`cpu_OMIT` (phuselab/pyVHR, BVP/methods.py): raw RGB window (3 × frames), Q = qr(X), s = Q[:,0], P = I − ssᵀ,
pulse = green row of P·X. Applied to the same 8 s window LiveEstimator uses; band-pass, B1 read-out, SNR unchanged.
Script: `ippg/experiments/omit_test.py`. Synthetic self-check passed before the dev run.

Arms (fixed): **OMIT (main, as pyVHR)** · OMITm (removed direction = the window's mean colour instead of frame 0).
Data: dev 11 × clean, jpeg50, jpeg20, mp4v, dark, lowres, shake, combo, H.264 CRF13/18/23/28/33. PPG reference only,
raw readings; held-out and S3 untouched.

Expectation before running (from the paper): in its basic pipeline OMIT ≈ POS on compressed video and worse on UBFC;
its MAHNOB win was with the multi-region pipeline. So a large gain is not expected.

**A. As a replacement for POS** — same rules as Sub-band POS (`subband_pos_criteria.md` 1–5): clean ≥ POS − 0.5 and no
subject −2; "bad" or "H.264 damaged" ≥ POS + 3 with the other not worse than −1; shake/lowres ≥ −1; time ≤ 2×;
quality light still separates.

**B. As an "uploaded-file mode" only** (OMIT used for compressed uploaded files, POS for the live camera; chosen once
per file, not switched per window): H.264 CRF18 + CRF23 + CRF28 pooled raw ±5 ≥ POS + 5 points, **and** the
accuracy of shown readings (SNR ≥ −2 dB) on those files not more than 2 points below POS's.
Passing B only would justify a follow-up plan for the web upload path; it does not change the live camera.

Neither passes → keep POS everywhere; record in KNOWN_PROBLEMS.
