# Camera-Based Heart Rate Estimation

**Measure heart rate from a face video, without touching the person. It runs fully in the browser, so the video never leaves the device.**

<!-- TODO: add the live demo link and a screenshot of the web app measuring -->

![Pipeline: face video to heart rate in 6 steps](assets/pipeline.png)

| | |
|---|---|
| **97.4 %** | of readings within ±5 BPM of a contact pulse sensor (11 subjects, 8-second window) |
| **93.1 %** | on 5 new people never used during development (held-out test, run once after freezing the method) |
| **100 %** | of the numbers actually shown on screen, after hiding readings with poor signal quality |
| **Same result in Python and JavaScript** | the browser version gives the same BPM as the Python version on every reading tested |

**Full project report:** [REPORT.md](REPORT.md) (method, held-out test, and why video compression breaks it).

> Research prototype built during my SCiUS project. Not a medical device.

---

## The idea in one paragraph

Each heartbeat pushes a little more blood into the skin, so the skin colour changes very slightly: **less than 0.5 % of the pixel value**, too small to see. A camera can still pick it up if we average thousands of skin pixels per frame. This is called *imaging photoplethysmography* (iPPG). The hard part is that light changes, head motion and camera noise are much bigger than the pulse itself.

## How it works

1. **Find the skin.** MediaPipe tracks 478 face landmarks. Three regions (forehead and both cheeks) are cut out, and a colour filter keeps only skin pixels (no hair, eyebrows or shadows).
2. **Average colour.** Each frame becomes one R, G, B value.
3. **POS** ([Wang et al., 2017](https://doi.org/10.1109/TBME.2016.2609282)). Mix the three colours so that changes in light and small motions cancel out and the pulse remains.
4. **Band-pass filter** 0.6 to 3.0 Hz (36 to 180 BPM).
5. **FFT with ×8 zero-padding.** The strongest frequency is the heart rate. Padding gives a finer reading than the raw 7.5 BPM steps of an 8-second window.
6. **Show the number.** A new reading every second from the last 8 seconds, lightly smoothed (EMA 0.8). A quality light (signal-to-noise ratio) hides the number when the signal is poor.

## The story: what I did and why

Everything was measured on the [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg) dataset against the **contact PPG waveform** recorded at the same time. For each change I **wrote the pass rules before running the test**, so I could not pick the result I liked afterwards.

![Accuracy after each change](assets/accuracy_journey.png)

| Step | Problem | What I tried | Result |
|---|---|---|---|
| 1. Skin selection | Forehead boxes often caught hair and shadows | Compared 4 ways to pick skin pixels (colour threshold, MediaPipe segmentation, two cheek-colour filters) | MediaPipe landmarks place the regions; a filter keeps pixels close to the cheek colour and drops dark or edge pixels (hair) |
| 2. Finer FFT | An 8 s window only gives one FFT point every 7.5 BPM | Zero-padding ×8 before the FFT | **93.6 % → 97.4 %**, worst subject 79 % → 89 % |
| 3. Window length | Longer windows are steadier but slower | 8 s vs 10 s | **8 s**: 97.4 % vs 96.6 %, first number 2 s sooner. Subject 14 drops to 78 % at 10 s because their heart rate swings with breathing |
| 4. A calm, honest display | The number lagged behind, and wrong readings were shown | Display smoothing EMA 0.6 vs 0.8, and hiding readings when the quality light is red | **EMA 0.8 + hide poor: 100 %** of shown numbers within ±5 BPM; a number is on screen 82 % of the time |
| 5. Move to the web | Needed something anyone can open | Rewrote the pipeline in JavaScript with MediaPipe for the web; tested every stage against Python with saved "golden" files | Same BPM as Python, SNR within 0.000001 dB |
| 6. Stress test | Real webcams are worse than lab video | Simulated dropped frames, 15 FPS, darkness, low resolution, shaking and compression | Most cost 0 to 4 points. **Compression breaks it** (next section) |

## Main finding: video compression is the real enemy

![Accuracy vs H.264 compression](assets/compression.png)

Compression throws away small colour differences that the eye cannot see, and that is exactly where the pulse lives. With H.264 at the encoder's default quality (CRF 23), accuracy falls from 97 % to 57 %. Using only the green channel survives compression better, but it is worse on normal video, so I did not switch methods. Instead, **the web app warns users that compressed .mp4 files are unreliable and asks them to use the live camera**, and the quality light hides most of the bad numbers.

A closer look shows that compression **erases part of the pulse itself** (the change it makes runs opposite to the real pulse, correlation −0.4 to −0.5) and fills the gap with noise in the same frequency band, so no filter can undo it. The smooth cheeks lose the pulse first (15–20 % at CRF 18), while the forehead keeps it best (65 %). Details in [REPORT.md](REPORT.md#limitation-video-compression).

I also looked at **why some people break more easily**: the ones with the smallest pulse signal, the fewest skin pixels, or darker skin in dim light. The practical advice that follows is to sit closer to the camera and add light.

## What I tried that did not work

Every row failed the rules I wrote before the test, so it was not added.

| Idea | Why it seemed promising | Result |
|---|---|---|
| Better FFT read-out (Hann window, harmonics, centroid) | Might fix Subject 14 | Helped one reading of S14, hurt others |
| Weight the face regions by their quality | Bad regions should count less | Plain pixel-count average was best |
| Change POS internal window or smoothing | Common tuning knobs | Worse on clean video (S14 89 → 82 %) |
| Sub-band POS (Wang et al., 2017), also with pulse-colour weights | Designed for noisy video | Worse in every condition; best version 93.9 % on clean video vs 97.4 % for POS |
| OMIT, another colour method (Face2PPG) | Reported to handle compressed video better | 93.4 % on clean video vs 97.4 % for POS, and no better on H.264 |
| Peak tracker (follow the previous heart rate) | Should stop sudden jumps | Helped mild noise, not real degradation. Code kept, switched off |
| Switch POS ↔ green per window on compressed video | Green survives compression | Even a perfect switch only reached 66 % on MPEG-4. Not worth the risk |
| Smarter skin filter on 3 held-out people | +0.5 dB on development data | Only +0.15 to +0.37 dB, below the +1 dB rule (kept as default because it was never worse) |

## Limitations and next steps

- **Small dataset.** 11 development subjects from one lab dataset. On 5 held-out subjects, scored once after freezing the method, raw accuracy was **93.1 %** (my pre-set target was 95 %, so this missed it), while the numbers shown on screen stayed 97.0 % correct. Expect about 4 points less than the development figure on new people.
- **No real webcam test yet.** Webcam problems were simulated on lab video.
- **Breathing-linked heart-rate swings** (Subject 14) are still the weakest case.
- Next: test real webcams and phone videos, rely more on the forehead for compressed files, and try time-frequency tracking for fast heart-rate changes.

Full report: [REPORT.md](REPORT.md). Full result tables: [RESULTS.md](RESULTS.md). All experiment scripts, plans and reports are kept on the [`archive` branch](https://github.com/tamingakaraponz/Camera-Based-Heart-Rate-Estimation/tree/archive).

---

## Run it yourself

### Web app (no install)

```bash
python -m http.server 8765 --bind 127.0.0.1
```

Open <http://localhost:8765/web/> and allow the camera, or load a video file. The browser only allows the camera on `localhost` or HTTPS. The `web/` folder deploys to Vercel as static files.

### Python

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-ippg.txt
```

Download `face_landmarker.task` from the [MediaPipe models page](https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models) into `models/`.

```bash
python ippg/live_monitor.py                    # live webcam, same steps as the web app
python ippg/live_monitor.py --video clip.avi   # or a recorded video
python ippg/run_ippg.py clip.avi --no-show     # full offline analysis with saved plots
python ippg/accuracy_check.py --quick          # score against UBFC-rPPG (needs the dataset)
```

### Tests

```bash
python -m pytest ippg               # 85 Python tests
node --test web/tests/*.test.js     # JavaScript tests (golden-file tests skip without local data)
```

## Project layout

```
ippg/
  ippg_v2_refactored.py   core pipeline: face regions, skin filter, POS, filter, FFT
  live_monitor.py         sliding-window estimator (8 s window, ×8 padding, EMA, hide poor)
  web_reference.py        replays a video through the same steps as the web app
  accuracy_check.py       scores the estimator against contact PPG on UBFC-rPPG
  run_ippg.py             offline analysis of one video
  replay_realtime.py, analyze_ground_truth.py, signal_recording.py, peak_tracker.py
  skin_select/            contact-PPG reference helpers
  tests/
web/
  index.html, js/         browser app (MediaPipe JS, skin filter, POS, FFT)
  tests/                  checks against Python "golden" outputs
assets/                   figures for this README
```

## Data and license

Uses the UBFC-rPPG dataset (S. Bobbia et al., 2019). Videos are not included in this repository. Bundled MediaPipe files keep their Apache 2.0 license (`web/vendor/mediapipe/LICENSE`). Code is shared for educational and research use.
