# Measurement plan: how much does H.264 (.mp4) hurt POS? — written before running, 2026-12-11

Why: .mp4 with H.264 is the most common video file (Android phones, LINE, Facebook, YouTube downloads,
screen recorders). Until now we only tested JPEG and OpenCV's old MPEG-4 Part 2 (`mp4v`), not H.264.

Data: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24), each `vid.avi` re-encoded with libx264 (PyAV),
preset medium, yuv420p, CRF 13 / 18 / 23 / 28 / 33 (23 = x264 default; lower = better).
Size on Subject 5 (52 s, 640×480, .avi 1362 MB): CRF18 3.7 MB, CRF23 1.1 MB, CRF28 0.5 MB, CRF33 0.3 MB.
Pipeline unchanged (current main: POS 1.6 s, band-pass, B1, 8 s window, 1 s update). Reference = PPG waveform.
Encoder: `ippg/experiments/h264_encode.py`; extraction: `webcam_sim_extract.py --conditions h264_*`;
scoring: `ippg/experiments/h264_score.py`.

Measured: raw ±5 / ±3 / MAE per CRF and per subject; shown-only ±5 and % shown (hide-poor, SNR < −2 dB);
compared with clean, jpeg50, jpeg20, mp4v from the same frames folder.

Decision (fixed before running):
- **CRF23 raw ±5 ≥ 95% and CRF28 ≥ 90%** → normal H.264 files are fine. Soften the web warning about .mp4
  (keep a warning only for heavy compression); do not spend time on OMIT for H.264.
- **CRF23 < 90%** → H.264 is a real problem. Next: test OMIT and ASF (criteria written first) with CRF23 and CRF28
  as the target conditions.
- **In between** → H.264 is fine at default quality but not when squeezed: test OMIT/ASF on CRF28/33 only,
  and change the web warning to say "small/low-quality .mp4 files may be inaccurate".
