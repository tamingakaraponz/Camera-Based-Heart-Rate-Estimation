# P7: why are some subjects more sensitive to bad conditions? — criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Data already made: per-frame RGB of clean and degraded copies (`outputs/webcam_sim_full/frames`), POS raw BPM
per window (`outputs/compression_color/readings.csv`), PPG waveform reference. No new video processing.

## Sensitivity (per subject)
Drop = clean within-5 minus condition within-5 (POS, raw, every window), for jpeg50, jpeg20, mp4v, dark, shake,
and "mean drop" = average of the five.

## Candidate causes (per subject, from the clean video)
1. **Pulse size**: std of band-passed (0.6–3 Hz) green over the whole clip ÷ mean green, in % (how big the
   colour change is compared with the skin colour).
2. **Skin pixels**: mean number of skin pixels used per frame (three ROIs together).
3. **Skin brightness**: mean BT.601 luma of the skin.
4. **Heart rate**: mean PPG heart rate.
5. **Clean signal quality**: median self-SNR (dB) of the clean windows.

## Rule
A candidate "explains" a condition if the Spearman rank correlation with the drop has |rho| >= 0.6 (n = 11;
about p < 0.05), with the sign that makes sense (smaller pulse / fewer pixels / darker / lower SNR → bigger
drop; heart rate either sign). Report every rho. With 11 people this is a lead, not proof.
