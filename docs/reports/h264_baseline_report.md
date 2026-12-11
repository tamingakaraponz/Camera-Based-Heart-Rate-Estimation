# Report: how much does H.264 (.mp4) hurt POS? — 2026-12-11

Plan and decision rule (written before running): `docs/plans/h264_baseline_criteria.md`
Encoder `ippg/experiments/h264_encode.py` (PyAV 19.0.2, libx264, preset medium, yuv420p) · scoring `h264_score.py`.
Dev 11, PPG reference, current pipeline (POS 1.6 s, B1, 8 s window). Held-out and Subject 3 untouched.

**Result: H.264 is a real problem, worse than JPEG.** Decision rule → "CRF23 < 90%": H.264 needs work; next candidates
OMIT / ASF with CRF23 and CRF28 as targets.

| condition | size (S5, 52 s) | ±5 raw | ±3 | MAE | ±5 of shown (hide poor) | % time shown |
|---|---|---|---|---|---|---|
| clean (.avi, 1362 MB) | — | 97.4 | 90.6 | 1.59 | 100.0 | 82.1% |
| H.264 CRF13 | — | 84.1 | 74.7 | 7.83 | 93.8 | 33.8% |
| H.264 CRF18 | 3.7 MB | 69.7 | 61.4 | 14.05 | 87.8 | 17.0% |
| H.264 CRF23 (x264 default) | 1.1 MB | 56.7 | 49.9 | 19.60 | 90.1 | 12.3% |
| H.264 CRF28 | 0.5 MB | 12.7 | 10.1 | 41.75 | 10.3 | 5.0% |
| H.264 CRF33 | 0.3 MB | 4.5 | 2.6 | 44.64 | 0.0 | 6.9% |
| JPEG q50 (for comparison) | | 85.6 | 78.2 | 7.09 | 98.8 | 41.6% |
| JPEG q20 | | 63.8 | 57.0 | 15.71 | 90.3 | 17.9% |
| MPEG-4 Part 2 (mp4v) | | 23.9 | 19.8 | 37.67 | 47.4 | 13.2% |

Note: the "% shown" column here counts readings with SNR ≥ −2 dB among all readings (different base from the
82% in earlier EMA reports, which counted shown time differently); compare rows with each other.

Per subject ±5 (clean / CRF13 / 18 / 23 / 28 / 33):
S1 100/68/63/44/5/0 · S5 100/100/63/29/2/0 · S8 98/95/96/98/12/2 · S12 100/98/98/93/25/21 · S13 100/100/67/58/2/4 ·
S14 89/84/64/61/48/18 · S15 92/18/18/22/0/2 · S16 100/97/81/74/24/0 · S18 100/95/93/51/7/0 · S22 96/72/40/35/4/0 ·
S24 96/90/71/40/2/0

## What it means
- Even good-quality H.264 (CRF13) loses 13 points; the x264 default (CRF23) loses 41. A 640×480 face clip at CRF23 is
  ~170 kbit/s; chat apps and "save space" re-encodes are in this range or below (estimate, not measured on real apps).
- Likely reason: H.264 predicts each block from the previous frame and drops small residuals; a still face's
  0.2–0.6-level pulse is exactly such a residual (same mechanism as MPEG-4, but H.264 compresses more efficiently,
  so at the same file size it removes even more of it).
- Hide-poor protects users: at CRF23 the numbers that are shown are 90% within ±5, but only 12% of readings are shown.
- The web warning ("compressed .mp4/.webm may be very inaccurate") is correct and should stay.
- A phone's own recording uses a much higher bitrate than CRF13 at this size, so an original phone file may be
  closer to clean; this was not tested (no phone clips).
