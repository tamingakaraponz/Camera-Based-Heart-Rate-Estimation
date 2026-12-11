# Results

All numbers: UBFC-rPPG, 11 development subjects (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24), reference = the contact
PPG waveform recorded with the video (its dominant frequency in the same window). A reading counts as correct when it is
within ±5 BPM. Pass rules for every test were written before the run. A held-out set (subjects 4, 17, 20, 23, 25) was scored once
after the method was frozen (section 8).

Scripts, pass rules and full reports for each test are on the
[`archive` branch](https://github.com/tamingakaraponz/Camera-Based-Heart-Rate-Estimation/tree/archive)
(`ippg/experiments/`, `docs/plans/`, `docs/reports/`).

## 1. FFT zero-padding and window length

| Window | Zero-padding | Readings | Within ±5 | Within ±3 | MAE (BPM) | Worst subject |
|---|---|---|---|---|---|---|
| 8 s | none | 577 | 93.6 % | 70.2 % | 2.54 | 79.2 % (S24) |
| **8 s** | **×8** | 577 | **97.4 %** | 90.6 % | 1.59 | 89.3 % (S14) |
| 10 s | none | 552 | 94.9 % | 78.8 % | 2.11 | 77.8 % (S14) |
| 10 s | ×8 | 552 | 96.6 % | 92.4 % | 1.54 | 77.8 % (S14) |

Per subject, 8 s with ×8 padding: S1 100, S5 100, S8 98.2, S12 100, S13 100, **S14 89.3**, S15 91.8, S16 100,
S18 100, S22 96.5, S24 95.8.

Subject 14's heart rate swings about 15 BPM inside one window (breathing-linked), so the FFT peak spreads out. A longer
window holds more of the swing, which is why 10 s is worse for S14.

## 2. Display smoothing and hiding poor readings

Number shown on screen (EMA of the raw reading). Left: every reading. Right: only readings shown when poor-quality
readings are hidden.

| EMA alpha | Every reading: within ±5 | S14 | Shown only: within ±5 | S14 | S24 | Steps > 3 BPM |
|---|---|---|---|---|---|---|
| 0.6 | 95.7 % | 91.1 % | 98.9 % | 97.0 % | 93.0 % | 0.2 % |
| **0.8 (used)** | **97.6 %** | 92.9 % | **100 %** | 100 % | 100 % | 0.7 % |
| 1.0 (no smoothing) | 97.4 % | 89.3 % | 100 % | 100 % | 100 % | 1.2 % |

With hiding on, a number is on screen about 82 % of the time on clean video.

## 3. Simulated webcam problems (8 s, ×8 padding)

| Condition | Effect on within ±5 |
|---|---|
| 25 % dropped frames, 15 FPS, timing jitter, slow light drift | lose ≤ 1 point |
| Darker (−60 %) with camera noise, low resolution, shaking | lose 1 to 4 points (S24 falls to 62 % in the dark) |
| JPEG quality 50 / 20 | 85.6 % / 63.8 % |
| MPEG-4 Part 2 | 23.9 % |

## 4. Real H.264 compression

| Video | File size (S5, 52 s) | Within ±5 | MAE | Within ±5 of shown numbers | Time with a number shown |
|---|---|---|---|---|---|
| Original (uncompressed .avi) | 1362 MB | 97.4 % | 1.59 | 100 % | 82 % |
| CRF 13 | | 84.1 % | 7.83 | 93.8 % | 34 % |
| CRF 18 | 3.7 MB | 69.7 % | 14.05 | 87.8 % | 17 % |
| CRF 23 (x264 default) | 1.1 MB | 56.7 % | 19.60 | 90.1 % | 12 % |
| CRF 28 | 0.5 MB | 12.7 % | 41.75 | 10.3 % | 5 % |
| CRF 33 | 0.3 MB | 4.5 % | 44.64 | 0 % | 7 % |

Green channel only vs POS on MPEG-4: 58 % vs 24 %, but green only is worse on clean video (86 %) and with motion
(41 %). Decision: keep POS, warn users about compressed files, and rely on the quality light.

## 5. Why some people are more sensitive

Spearman correlation between a subject feature and how much accuracy they lose under degradation (11 subjects, so
these are leads, not proof).

| Feature | Correlation with mean loss | Example |
|---|---|---|
| Pulse size (colour change per beat) | −0.66 (−0.80 in the dark) | S12 and S14 have a 3× bigger pulse and barely drop |
| Number of skin pixels | −0.64 for JPEG q50 | S15: fewest pixels (2361), falls from 92 % to 22 % at JPEG q50 |
| Clean-video SNR | −0.72 for JPEG q50 | the quality light already sees this |
| Skin brightness | −0.43 in the dark (not significant) | S24, darkest skin, is the only one that breaks in the dark copy |

## 6. Ideas that failed their pre-written rules

| Idea | Outcome |
|---|---|
| FFT read-out: Hann window, harmonic check, centroid | No variant passed; S14 errors come from the signal, not the read-out |
| Quality-weighted fusion of the three face regions | No variant passed; pixel-count average stays |
| POS internal window 1.0 / 2.4 / 3.2 s, Hann overlap-add | No variant passed (1.0 s: S14 89 → 82 %) |
| POS alpha and band variants | No variant passed |
| Sub-band POS | Failed every rule; paper weights gave 65 % on clean video |
| Sub-band POS with pulse-colour (Pbv) weights | Clean video 93.4 / 80.4 / 87.3 % for the three weightings, gate was 96.4 %; stopped |
| OMIT (Face2PPG, as in pyVHR) | Clean 93.4 % vs POS 97.4 %; all degraded conditions 55.4 vs 59.7 %; H.264 41.3 vs 45.5 %. Fails as replacement and as an uploaded-file mode |
| Peak tracker (B2) | Helped mild simulated noise only; kept in code, off by default |
| Per-window switch between POS and green | Upper bound 65.5 % on MPEG-4; not built |
| Skin filter S3+F2 vs S1 on held-out subjects 9, 10, 11 | ΔSNR +0.15 / +0.16 / +0.37 dB, rule was +1 dB in 2 of 3; never worse, kept |

## 7. Python vs browser

On Subject 5's full clip, the JavaScript pipeline (POS → band-pass → FFT → BPM/SNR at 30 FPS) gives the same BPM as
Python on every reading, with SNR differing by less than 1e-6 dB. Image resizing, skin selection and AVI decoding are
also checked against Python-generated golden files in `web/tests/`.

## 8. Held-out test (subjects 4, 17, 20, 23, 25), run once

The method was frozen and the pass rules were committed before these five videos were scored. The scoring script
locks itself after one run.

| Video | Readings | Within ±5 | Development | MAE | Within ±5 of shown numbers | Time with a number shown |
|---|---|---|---|---|---|---|
| Original | 245 | **93.1 %** | 97.4 % | 2.52 | 97.0 % | 82 % |
| H.264 CRF 18 | 245 | 68.6 % | 69.7 % | 14.28 | 96.9 % | 27 % |
| H.264 CRF 23 | 245 | 59.6 % | 56.7 % | 17.44 | 98.4 % | 25 % |
| H.264 CRF 28 | 245 | 22.0 % | 12.7 % | 37.54 | 41.2 % | 14 % |

Per subject, original video: S4 82.9, S17 91.4, S20 91.2, S23 100, S25 97.8.

Pass rules (written before): raw within ±5 ≥ 95 % → **not met** (93.1 %); shown numbers ≥ 95 % with ≥ 70 % shown → met;
at most 1 subject below 85 % → met (S4); MAE ≤ 3 BPM → met. Reading: on new people the method is about 4 points below the
development figure. Quality light, all held-out conditions: within ±5 for good 97.3 %, fair 84.8 %, poor 42.3 %.

![Per-subject accuracy, development vs held-out](assets/heldout_per_subject.png)
