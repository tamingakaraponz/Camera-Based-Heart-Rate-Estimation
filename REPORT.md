# Camera-based heart rate estimation: project report

December 2026 · SCiUS project

## Abstract

On five people never used during development, the system read heart rate within ±5 BPM of a contact PPG sensor 93.1% of the time, and the number shown on screen was within ±5 BPM 97.0% of the time.

The system estimates heart rate from an ordinary face video, in real time, inside a web browser. It tracks the forehead and both cheeks, averages the skin colour of each frame, and turns the colour changes into a pulse signal with the POS method. An FFT of the last 8 seconds gives the heart rate once per second, and a quality light hides readings the system is unsure of.

On the 11 development subjects of the UBFC-rPPG dataset, raw readings were within ±5 BPM 97.4% of the time (mean absolute error 1.59 BPM). The held-out result (93.1%, MAE 2.52 BPM) missed the pre-registered target of 95%, so the development figure is somewhat optimistic.

Video compression is the main limitation. With H.264 at CRF 23, a common setting for shared video, accuracy fell to about 57–60%. Analysis showed that compression partly erases the pulse and replaces it with noise in the same frequency band, and that the cheeks lose the pulse first. Six alternative signal-processing methods were tested against POS; none improved on it.

## Introduction

The goal of this project is a heart-rate monitor that needs only a webcam and a web browser, and that reports how far its own number can be trusted.

Each heartbeat pushes blood into the small vessels of the skin. Blood absorbs green light strongly, so the skin colour changes very slightly with every beat, by about 0.1–0.2% of its brightness. A camera can record this change even though the eye cannot see it. This is called remote or imaging photoplethysmography (rPPG).

The hard part is that the pulse is much smaller than other colour changes in the video: head movement, changes in room light, camera noise and video compression. The objectives were:

1. Build a pipeline that estimates heart rate from a face video once per second, using only the last few seconds of video.
2. Run the same pipeline in the browser, so that no video leaves the user's computer.
3. Measure accuracy honestly: against a contact PPG sensor, on development subjects and then once on held-out subjects.
4. Find where the method breaks down, and show the user a quality signal instead of a wrong number.

## Data and evaluation protocol

All results use the UBFC-rPPG dataset (DATASET_2): uncompressed face videos of seated people, recorded at about 30 frames per second, each with a contact PPG waveform from a finger sensor.

| Set | Subjects | Use |
| --- | --- | --- |
| Development | 1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24 | All design choices and tuning |
| Held-out v1 | 9, 10, 11 | Used once in earlier skin-selection work; not used again |
| Held-out v2 | 4, 17, 20, 23, 25 | Split before any result was seen; scored once on 2026-12-11 |
| Excluded | 3 | Excluded by project rule; never used |

**Reference.** Accuracy is always measured against the contact PPG waveform. For each reading, the reference heart rate is the FFT peak of the PPG over the same 8-second window. The heart-rate number stored by the sensor device is never used.

**Metrics.** A reading counts as correct when it is within ±5 BPM of the reference. Three views of the same readings are reported:

- **Raw:** every reading the estimator produces, once per second.
- **On screen:** the smoothed number the user sees. Readings flagged "poor" are hidden, so this view also reports the share of time a number is shown.
- **MAE:** mean absolute error of the raw readings, in BPM.

**Rules.** Pass/fail criteria for every experiment were written down before it was run. The held-out v2 criteria and the frozen method were committed to the repository before the held-out videos were scored, and the scoring script refuses to run a second time.

**Compression tests.** Because no live webcam was available, real-world video was simulated by re-encoding the uncompressed videos with H.264 (libx264, preset medium) at constant rate factors (CRF) 13 to 33. Higher CRF means stronger compression; CRF 23 is the encoder's default.

## Method

The final method is a fixed chain of eight steps, frozen on 2026-12-11 before the held-out run. The Python reference and the browser app run the same steps.

1. **Face regions.** MediaPipe Face Landmarker finds the face in each frame; the forehead and both cheeks are cut out as regions of interest.
2. **Skin pixels.** A skin-colour model calibrated on the first 3 seconds (method S3+F2) keeps only skin pixels, removing eyebrows, hair and shadows.
3. **Colour per frame.** The mean red, green and blue of the skin pixels, weighted by pixel count across the three regions.
4. **Window.** Every 1 second, the last 8 seconds of colour values are resampled to an even 30 frames per second.
5. **Pulse signal (POS).** The plane-orthogonal-to-skin method combines the three colours so that brightness changes cancel and the pulse remains (formula below). It runs on 1.6-second sub-windows that overlap and are added together.
6. **Band-pass filter.** Butterworth, order 6, 0.6–3.0 Hz (36–180 BPM), applied forwards and backwards.
7. **Heart rate.** The highest FFT peak between 0.6 and 3.0 Hz. The signal is zero-padded to 8 times its length ("B1"), which places the peak more precisely than the plain 7.5 BPM FFT spacing of an 8-second window.
8. **Quality and display.** A self-SNR (energy at the peak and its harmonic against the rest of the band) sets a light: good ≥ 0 dB, fair ≥ −2 dB, poor below. The screen shows an exponential moving average (weight 0.8 on the new value) and hides the number while quality is poor.

In each 1.6-second sub-window, every colour is first divided by its own mean. POS then forms two signals and adds them with an automatic weight α:

```math
S_1 = G - B, \qquad S_2 = G + B - 2R, \qquad h = S_1 + \alpha S_2, \qquad \alpha = \frac{\sigma(S_1)}{\sigma(S_2)}
```

The coefficients of each signal sum to zero, so a change in overall brightness cancels. The weight α is recomputed in every sub-window, so the combination adapts to the lighting at that moment.

A peak tracker ("B2") was built and kept in the code but is switched off, because it did not help on these lab videos. The web app also warns when an uploaded file is compressed or the scene is too dark.

## Results on the development set

On the 11 development subjects, 97.4% of raw readings were within ±5 BPM (n = 577, MAE 1.59 BPM), and the number on screen was within ±5 BPM 100% of the time it was shown (82% of readings).

The last two design changes are what lifted accuracy to this level:

| Step adopted | Before | After | What changed |
| --- | --- | --- | --- |
| B1: FFT zero-padding ×8 | 93.6% raw, MAE 2.54 | 97.4% raw, MAE 1.59 | Finer peak position; worst subject (S24) 79.2% → 95.8% |
| Display EMA 0.6 → 0.8 | 98.9% on screen | 100% on screen | Number follows real heart-rate changes faster; S14 97.0% → 100% |
| Hide readings while quality is poor | every reading shown | 82% shown | Wrong readings are mostly flagged "poor" and hidden |

The weakest development subject was S14 (89.3% raw). Its skin-colour pulse was the largest of the 11 subjects but so was its noise, most likely from movement, so its pulse-to-noise ratio was the lowest. S12 was the opposite: a large pulse, the least noise and a very steady heart rate (66 BPM), and it scored 100%.

An 8-second window was chosen over 10 seconds: with B1, 8 s scored 97.4% against 96.6% for 10 s, and gives a first reading about 2 seconds sooner.

## Held-out v2 results

On the five held-out subjects the method reached 93.1% of raw readings within ±5 BPM, which misses the pre-registered target of 95%; the three secondary criteria passed.

| Criterion (original videos) | Held-out v2 | Development | Target | Result |
| --- | --- | --- | --- | --- |
| Raw readings within ±5 BPM | 93.1% (n = 245) | 97.4% | ≥ 95% | Not met |
| On screen within ±5 BPM | 97.0%, shown 82% | 100%, shown 82% | ≥ 95%, shown ≥ 70% | Met |
| Subjects below 85% | 1 (S4, 83%) | 0 | at most 1 | Met |
| MAE, raw | 2.52 BPM | 1.59 BPM | ≤ 3 BPM | Met |

![Per-subject accuracy, development vs held-out](assets/heldout_per_subject.png)

The target was first set at 90% and raised to 95% before the run. As written in advance, missing it means the method does not reach the development level on new people, and the development figure of 97.4% should be read as optimistic by about 4 points.

The quality light did its job on new people. Of the 16 wrong raw readings in S4, S17 and S20, 12 were flagged "poor" and hidden, which is why the on-screen accuracy stayed at 97.0%.

Two observations were recorded but not used to change anything. S4 is a short recording, and its PPG reference itself jumps by about 20 BPM between neighbouring windows (114 to 91 BPM at 13–14 s), so some of its misses may be reference noise. S17's misses come from one 5-second stretch read at about half the true rate.

## Experiments that did not improve the method

Six changes to the colour-to-pulse step were tested against POS on the development set; none passed its pre-written criteria, so POS was kept unchanged.

Each test used the 11 development subjects on the original videos ("clean") and on five damaged versions ("bad": JPEG quality 50 and 20, MPEG-4, dim light, and a combination). POS scored 97.4% clean and 59.7% bad.

| Idea | What it changed | Clean | Bad | Why it failed |
| --- | --- | --- | --- | --- |
| A: alpha from the pulse band only | α computed after band-passing S1 and S2 (four variants) | 95.5–97.2% | 53.4–59.4% | The rolling-mean normalisation lets out-of-band energy into α |
| B: other POS sub-window lengths | 1.0, 2.4 or 3.2 s instead of 1.6 s | 96.5–97.6% | 57.8–60.1% | Gains under 1 point, inside the noise of the test |
| C: Hann taper on sub-windows | Smoother overlap-add | 96.9% | 57.6–61.7% | Best bad-video gain (+2.0) cost clean accuracy and S14 (89% → 82%) |
| Sub-band POS | A separate α for every frequency bin (five variants) | 65.0–93.9% | 20.9–51.8% | One α per bin removes POS's key constraint; the paper's weight favours colour noise |
| Sub-band POS + pulse-colour weights | Bins weighted by closeness to the measured blood colour | 80.4–93.4% | not run | Failed the clean gate (96.4%) at stage 1 |
| OMIT (Face2PPG) | QR decomposition removes the strongest colour direction | 93.4% | 55.4% | Worse than POS everywhere; its published gain came with a multi-region pipeline |

Together these results point away from the colour-combining step: POS is not the bottleneck, and the remaining error comes from the video itself.

## Limitation: video compression

Video compression is the main limitation: at H.264 CRF 23 only 56.7% (development) and 59.6% (held-out) of raw readings were within ±5 BPM, against 97.4% and 93.1% on the original videos.

The uncompressed UBFC files are about 1.4 GB for 52 seconds; the same video at CRF 23 is about 1.1 MB. The encoder saves that space by dropping small changes between frames, and the pulse is exactly such a change.

![Accuracy vs H.264 compression, development and held-out](assets/compression_heldout.png)

**What compression does to the signal.** For each subject, the compressed colour trace was subtracted from the original one, frame by frame. Because the person, light and camera are identical, the difference is only what compression changed. Three findings, averaged over the 11 development subjects:

1. **It erases part of the pulse.** The change runs opposite to the real pulse (correlation −0.40 at CRF 18, −0.53 at CRF 28). Fitting the compressed signal as a scaled copy of the original plus new noise, 79%, 70% and 56% of the pulse remains at CRF 18, 23 and 28.
2. **It replaces it with noise in the same band.** The total energy in the heart-rate band stays almost the same (0.91–0.94 of the original), so the loss cannot be seen from signal strength alone. At CRF 28, 56% of what remains is new noise.
3. **The noise has no fixed frequency or rhythm.** Its spectrum is a broad hump, strongest at 36–60 BPM, with no sharp peak a notch filter could remove. The sudden jumps in the colour trace are irregular; only 3% are spaced at the 250-frame keyframe interval.

**Where on the face the pulse survives.** POS was run on each region separately:

| Region | Original | CRF 18 | CRF 23 | CRF 28 |
| --- | --- | --- | --- | --- |
| All three combined (current method) | 98.4% | 72.6% | 61.1% | 14.3% |
| Forehead | 98.1% | 64.6% | 55.4% | 7.6% |
| Left cheek | 86.9% | 15.6% | 14.0% | 4.5% |
| Right cheek | 81.8% | 20.1% | 20.1% | 6.4% |
| Best region per window, chosen by self-SNR | 95.9% | 42.0% | 34.4% | 4.8% |

These use a simplified copy of the pipeline (98.4% on original video, against 97.4% for the full one), so they compare regions rather than give final figures. The smooth cheeks lose the pulse first. Picking the best region by the quality score fails because compression noise fools the score; even a perfect choice, made with knowledge of the answer, would gain only 7–12 points at CRF 18–23.

## Discussion and conclusion

A browser-based POS pipeline measures heart rate from uncompressed face video to within ±5 BPM about 93–97% of the time, and its quality light keeps the number on screen right about 97–100% of the time it is shown.

**What worked.** Accuracy came mostly from careful reading of the spectrum (zero-padding, B1) and from an honest quality signal, not from changing POS. The quality light separates readings well on every condition tested: 97.3% of "good" held-out readings were correct, against 42.3% of "poor" ones.

**What the held-out test showed.** New people scored about 4 points lower than the development set. This is the usual cost of tuning on a small group, and it is the figure a reader should quote for new users.

**Limits of this study.**

- All videos are from one dataset: seated adults, indoor light, uncompressed files. No live webcam was available, so real webcam noise and automatic exposure were only simulated.
- Each subject gives one recording of about 1–2 minutes, so 16 people in total carry all conclusions.
- On compressed video the method is not usable: about 57–60% at H.264 CRF 23, and 13–22% at CRF 28.

**Future work.**

1. Test with real webcams and phone cameras, in varied light, with a contact sensor as reference.
2. For compressed files, rely more on the forehead, which keeps the pulse best, and warn the user before measuring.
3. A learned model trained on compressed video. Published supervised methods reach much lower error on compressed datasets than any training-free method, at the cost of training data and a heavier app.

## References

1. Wang W., den Brinker A. C., Stuijk S., de Haan G. Algorithmic principles of remote PPG. *IEEE Transactions on Biomedical Engineering*, 64(7), 2017. [doi:10.1109/TBME.2016.2609282](https://doi.org/10.1109/TBME.2016.2609282) — the POS method.
2. Bobbia S., Macwan R., Benezeth Y., Mansouri A., Dubois J. Unsupervised skin tissue segmentation for remote photoplethysmography. *Pattern Recognition Letters*, 124, 2019. [doi:10.1016/j.patrec.2017.10.017](https://doi.org/10.1016/j.patrec.2017.10.017) — the UBFC-rPPG dataset.
3. Álvarez Casado C., Bordallo López M. Face2PPG: An unsupervised pipeline for blood volume pulse extraction from faces. arXiv:2202.04101, 2022 (v3, 2023). [arxiv.org/abs/2202.04101](https://arxiv.org/abs/2202.04101) — OMIT.
4. McDuff D. J., Blackford E. B., Estepp J. R. The impact of video compression on remote cardiac pulse measurement using imaging photoplethysmography. *IEEE FG*, 2017. [doi:10.1109/FG.2017.17](https://doi.org/10.1109/FG.2017.17)
5. de Haan G., Jeanne V. Robust pulse rate from chrominance-based rPPG. *IEEE Transactions on Biomedical Engineering*, 60(10), 2013. [doi:10.1109/TBME.2013.2266196](https://doi.org/10.1109/TBME.2013.2266196) — CHROM.

Full result tables: [RESULTS.md](RESULTS.md). Experiment scripts, pass rules and per-experiment reports: [`archive` branch](https://github.com/tamingakaraponz/Camera-Based-Heart-Rate-Estimation/tree/archive).
