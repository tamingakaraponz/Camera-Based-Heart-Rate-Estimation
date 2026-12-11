# P7: why are some subjects more sensitive? — result (2026-12-11)

Criteria (written before): `docs/plans/subject_sensitivity_criteria.md`. Script: `ippg/experiments/subject_sensitivity.py`.
Dev 11. Drop = clean within-5 minus degraded within-5 (POS raw, every window, PPG waveform reference).

| Subject | pulse size % | skin pixels | skin luma | HR | clean SNR dB | drop jpeg50 | jpeg20 | mp4v | dark | shake | mean drop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **S15** | **0.135** | **2361** | 156 | 115 | **−2.6** | **69.4** | 69.4 | 91.8 | 8.2 | 4.1 | **48.6** |
| **S24** | 0.164 | 4256 | **108** | 108 | 1.2 | 2.1 | 47.9 | 87.5 | **33.3** | 0.0 | 34.2 |
| S5 | 0.194 | 3723 | 140 | 98 | 1.8 | 4.9 | 56.1 | 100.0 | 0.0 | 0.0 | 32.2 |
| S1 | 0.174 | 3452 | 159 | 107 | 0.5 | 17.1 | 29.3 | 97.6 | 0.0 | 0.0 | 28.8 |
| S13 | 0.136 | 3892 | 169 | 108 | 1.6 | 8.8 | 35.1 | 94.7 | 1.8 | 0.0 | 28.1 |
| **S22** | 0.152 | 3374 | 150 | 103 | −1.2 | 22.8 | 52.6 | 64.9 | 1.8 | −3.5 | 27.7 |
| S18 | 0.180 | 4806 | 152 | 122 | 1.7 | 3.5 | 12.3 | 100.0 | 0.0 | 0.0 | 23.2 |
| S8 | 0.168 | 5954 | 175 | 112 | 2.8 | 0.0 | 21.1 | 87.7 | 0.0 | 0.0 | 21.8 |
| S16 | 0.188 | 3242 | 181 | 93 | 2.4 | 1.7 | 24.1 | 62.1 | 0.0 | 0.0 | 17.6 |
| S14 | **0.521** | 3126 | 158 | 75 | −1.6 | 5.4 | 33.9 | 21.4 | 0.0 | 5.4 | 13.2 |
| S12 | **0.403** | 4097 | 165 | 66 | 1.5 | 0.0 | 0.0 | 17.9 | 0.0 | 0.0 | 3.6 |

Spearman rho (feature vs drop), * = passes the rule (|rho| >= 0.6, sensible sign):

| feature | jpeg50 | jpeg20 | mp4v | dark | shake | mean |
|---|---|---|---|---|---|---|
| pulse size | −0.51 | −0.50 | −0.30 | **−0.80*** | +0.21 | **−0.66*** |
| skin pixels | **−0.64*** | −0.53 | +0.26 | −0.14 | −0.41 | −0.12 |
| skin luma | −0.35 | −0.56 | −0.30 | −0.43 | +0.10 | −0.57 |
| heart rate | +0.21 | +0.15 | **+0.63*** | +0.40 | +0.01 | +0.56 |
| clean SNR | **−0.72*** | −0.47 | +0.22 | −0.49 | −0.36 | −0.28 |

## Findings (11 people: leads, not proof)
1. **Pulse size is the main factor.** People whose skin colour changes more with each beat hold up much
   better (mean drop rho −0.66, dark −0.80). S12 and S14 have a 3× bigger pulse (0.40–0.52%) and barely drop;
   S15 has the smallest (0.135%) and drops the most. Example: same rounding by compression, but a 3× bigger
   signal is less likely to be rounded away.
2. **S15 = small pulse + fewest skin pixels (2361) + lowest SNR (−2.6 dB).** Fewer pixels means less noise
   cancels when averaging; JPEG q50 alone takes S15 from 92% to 22%. Skin pixels and clean SNR both pass for jpeg50.
3. **S24 = darkest skin (luma 108 vs 140–181).** Darkening the room pushes S24 lowest (50) and only S24 breaks
   in the dark copy (−33). Skin luma alone does not pass the rule (rho −0.43 for dark), so this is one person's pattern.
4. **S22** is moderately sensitive everywhere: small pulse (0.152%) and negative clean SNR.
5. **Caution — pulse size and heart rate are tangled:** the two big-pulse people are also the two slow-HR
   people (66, 75 BPM); HR alone passes for mp4v (+0.63). With 11 people we cannot tell which one matters.

## What it means for users
- The quality light already sees this: a low SNR on a good video means "this person will break easily".
- Practical tips that follow: get closer to the camera (more skin pixels) and use more light, especially
  with darker skin. Not tested as interventions; the held-out set was not used.
