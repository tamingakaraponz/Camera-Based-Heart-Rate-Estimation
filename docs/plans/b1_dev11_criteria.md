# B1 on 11 dev subjects — pass/fail criteria (written before running, 2026-12-11)

Subjects: 1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24. Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only (window FFT of PPG row, `web_reference.score`). Never the device BPM row.
Arms: pad_factor 1 (baseline) and 8 (B1), windows 8 s and 10 s, web settings (30 FPS grid, no DWT).
Metric unit: one reading per ~1 s update; pooled over all subjects, and per subject.

## B1 keeps its place (pass if all hold, at both windows)
1. Pooled within-5 BPM with B1 >= baseline.
2. Pooled MAE with B1 <= baseline.
3. No subject loses more than 2 percentage points of within-5 going from baseline to B1.

## 8 s vs 10 s (both with B1)
- Pick the window with the higher pooled within-5 if the gap is >= 1 point.
- If the gap is < 1 point, the tie-break is the worst single subject's within-5 (higher wins),
  then the shorter window (faster first reading, less lag).
- Also report: median per-subject within-5, and how many subjects are below 90%.

## Weak subject
- A subject is "weak" if within-5 (B1, chosen window) < 90%.
- For each weak subject, check three causes, each against the readings with error > 5 BPM:
  - Fast HR change: PPG HR slope |dBPM/dt| over the window (from 2 s PPG sub-windows); cause if errors
    sit mostly (>= 60%) where slope is above the subject's 75th percentile.
  - Motion: face-box / ROI centre movement per window (from the frame cache if available, else
    frame-to-frame RGB jump); cause if errors line up with the top-quartile motion windows (>= 60%).
  - Lighting: drift of mean skin brightness (R+G+B) over the window; same top-quartile rule.
- More than one cause may apply; "none clear" is a valid result.
