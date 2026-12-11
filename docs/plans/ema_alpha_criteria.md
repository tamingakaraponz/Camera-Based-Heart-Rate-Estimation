# Display EMA 0.8 vs 0.6 — criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only. Settings as on main: 8 s, update 1 s, B1 pad 8, hide poor on, B2 off.
Scored value: the number on screen (display_bpm), only readings actually shown. 1.0 (no EMA) is reported
for reference only, not a candidate.

Jumpiness: for consecutive shown readings 1 s apart, |change of the displayed number|; report the mean,
the 95th percentile and the share of steps > 3 BPM.

## 0.8 replaces 0.6 if all hold
1. Pooled within-5 of the displayed value >= 0.6's.
2. S14 within-5 (displayed) does not drop by more than 2 points (about 1 reading).
3. No subject drops by more than 2 points.
4. Jumpiness: share of steps > 3 BPM at most 5 percentage points higher than 0.6's.
Otherwise keep 0.6.
