# P1 compression: which colour signal survives? — result (2026-12-11)

Criteria (written before): `docs/plans/compression_color_criteria.md`. Script: `ippg/experiments/compression_color.py`.
Raw: `outputs/compression_color/`. Dev 11, 8 s, B1, raw BPM of every window (no hiding, no EMA), PPG waveform reference.
POS reproduces LiveEstimator exactly (asserted).

| Method | clean | jpeg50 | jpeg20 | mp4v | dark | 320×240 | shake | combo | 4 compressed pooled |
|---|---|---|---|---|---|---|---|---|---|
| **POS (today)** | **97.4** | 85.6 | 63.8 | 23.9 | 93.6 | 96.2 | 96.9 | 31.5 | 51.2 |
| G (green only) | 85.6 | 78.5 | 66.0 | **58.1** | 88.9 | 74.4 | 41.2 | **45.2** | **62.0** |
| G−R | 89.6 | 75.9 | 53.4 | 23.2 | 87.9 | 89.8 | 84.7 | 22.2 | 43.7 |
| CHROM | 96.2 | **87.0** | **70.4** | 40.7 | 93.6 | 96.0 | 96.4 | 42.1 | 60.1 |

## Q1 – is it the colour (chroma) that compression destroys? **Supported.**
Drop from clean: POS −11.8 (jpeg50), −33.6 (jpeg20), −73.5 (mp4v); green only −7.1, −19.6, −27.5.
The one-channel, brightness-like signal survives compression much better, most clearly with MPEG-4
(G 58% vs POS 24%; S1 2 → 59, S13 5 → 77, S24 8 → 77). Compression keeps brightness detail and throws
away colour-difference detail, and POS/G−R live on colour differences.
But G alone is poor on clean video (85.6%, S14 18%) and with movement (shake 41%), because brightness
also changes with motion and light, which POS cancels.

## Q2 – replace POS? **No candidate.**
- G: +10.8 on compressed but −11.8 on clean, 7 subjects drop → fails.
- CHROM: +8.9 on compressed (passes rule 1) but clean −1.2 (limit −1) and S1, S8, S14 drop → fails narrowly.
- G−R: worse everywhere.
POS stays.

## What this suggests next (not tested yet)
The methods fail in different situations (POS: compression; G: motion), so a per-window choice could
take the best of both: compute POS and G (or CHROM) every window and show the one with the higher self-SNR.
This needs its own pre-written criteria (clean must not drop; compressed must gain).
