# P1 compression: which colour signal survives? — criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only. Scored: raw BPM of every estimated window (no hiding of poor, no EMA).
Input: per-frame RGB of the degraded videos from `webcam_sim_extract.py` (clean, jpeg50, jpeg20, mp4v, combo;
dark/lowres/shake also reported). Same windows for every method: the 8 s windows LiveEstimator estimates
with POS; each method gets the same resampled 30 FPS RGB, then the same band-pass (0.6–3 Hz), FFT and B1.

## Methods
- **POS** (today; must reproduce LiveEstimator's BPM exactly)
- **G**: green / its window mean (one channel, mostly brightness-like)
- **G−R**: green/mean − red/mean
- **CHROM** (de Haan 2013, 1.6 s overlap-add, as in `compare_dev_methods.chrom`)

## Question 1 – is the colour (chroma) the part compression destroys?
Hypothesis supported if G loses fewer points than POS from clean to jpeg50 and to jpeg20
(drop = clean within-5 minus compressed within-5). Not supported otherwise.

## Question 2 – should another method replace or back up POS?
A method is a candidate only if both hold:
1. Pooled within-5 over the four compressed conditions (jpeg50, jpeg20, mp4v, combo) >= POS + 5 points.
2. Clean pooled within-5 >= POS − 1 point, and no subject loses more than 2 points on clean.
A candidate is not adopted from this run; a follow-up decides how (switch, or pick per window by SNR).
