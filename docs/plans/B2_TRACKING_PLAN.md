# Plan B2: Peak tracking (remember the last heart rate)

Written 2026-12-08. Facts in section 2 were checked against the code on that date. Read the whole plan before starting.

---

## 0. Quick check first (do this before everything else)

The user wants the cheapest test first. Do the full plan below **only if the quick check looks promising**, and only after the user says so.

**Build only:** `ippg/peak_tracker.py` + `tracking=` option in `LiveEstimator` + the unit tests (section 5, items 1–3) + a small `ippg/experiments/b2_quick.py`. **No website changes.**

**Run (4 runs, all on the cached npz of subjects 5, 8, 12, 13, 14, 15):**

| Run | Window | Tracker |
|---|---|---|
| A | 8 s | off (baseline) |
| B | 8 s | on, `CLOSE_RATIO` **0.80** (settings of section 4) |
| C | 8 s | on, `CLOSE_RATIO` **0.90** (only "very close" peaks; the safer version) |
| D | 6 s | on, `CLOSE_RATIO` 0.80 (can a shorter window + B2 come close to run A?) |

Also run 6 s with tracker off, so D has its own baseline (5 runs in total). All other settings as in section 4. **No other variants.**

**Report (`outputs/b2/QUICK_B2.md`, one page, simple English):** for each run: within ±5, within ±3, MAE, big jumps, helped, hurt. Plus what happens at Subject 5, t ≈ 34.4 s.

**"Promising" means (rough guide, not a pass rule):** B or C cuts big jumps clearly (about 25% or more) **and** within ±5 does not drop **and** hurt ≤ helped. If yes, report and wait: the user decides whether to do the detailed test (a grid of settings with leave-one-subject-out, per window). If no, report and stop.

## 1. Goal

Today every reading picks the **highest peak** in the spectrum. When two peaks are almost the same height, a tiny change makes the answer jump. Example from A1: Subject 5 at 34 s had peaks at 98 BPM (power 10.41) and 105 BPM (power 10.18). Python picked 98 and the web picked 105.

B2 adds a **tracker**: when peaks are almost equal, pick the one **closer to the last answer**. We want **fewer big jumps without losing accuracy**.

Out of scope: B1 (finer peak position), webcam simulation, changing the skin selection, POS, the filter or the window length.

## 2. Facts (checked)

- The peak is picked in `ippg_v2_refactored.estimate_heart_rate()` (argmax of `abs(spectrum)` in 0.6–3.0 Hz). `live_monitor.LiveEstimator.push()` calls `replay_realtime.evaluate()`, then `self_snr_db(stages["frequencies_hz"], stages["power"], ...)` and `quality_level()`.
- `self_snr_db()` puts the signal around the **strongest** in-band bin. It has no way to use another peak yet.
- `stages["power"]` is |FFT|². **All heights in this plan mean power** (same as the SNR code).
- Web settings: window 8 s, update 1 s, `fixed_fps=30`, `denoise="none"`. At 8 s the FFT bins are ~0.125 Hz apart (~7.5 BPM). So "within 3 BPM" in practice means "the same bin".
- Cached per-frame RGB for the 6 development subjects is in `outputs/web_prep/frames/subject{5,8,12,13,14,15}.npz`. Load it with `web_reference.extract_frames()`, which reads the cache. **Do not re-extract frames from video.**
- Scoring: `web_reference.score(readings, reference, window_s)` with `load_reference(subject_folder(n) / "ground_truth.txt")`. **Compare against the PPG waveform only, never the device BPM row.**
- Current result at 8 s on these 6 subjects: within ±5 BPM **93.7%**, within ±3 BPM **74.7%**, MAE **2.24 BPM**, first reading ~11.2 s. Re-measure this baseline with the same script. Do not copy these numbers.

## 3. Rules (do not break)

1. Data: **only subjects 5, 8, 12, 13, 14, 15**. Never use held-out 9, 10, 11 (already used once) or Subject 3.
2. **Fix all settings in section 4 before running anything.** No tuning after seeing results. If B2 fails, report it as a failure. Ideas for other settings go in the report as future work.
3. **Off by default** in Python: `LiveEstimator(..., tracking=False)` must behave exactly as today. All 110 Python tests must still pass unchanged.
4. Do not change the desktop app's default behaviour (`live_monitor.main`) unless the user asks.
5. Do not touch the website until Python B2 **passes** (section 6).
6. No commit, push or deploy unless the user asks. Results go to `outputs/b2/` (git-ignored).
7. Run Python scripts from files (`python file.py < /dev/null`). Do **not** pipe heredocs into python's stdin. It has hung before.

## 4. The tracker (all numbers fixed now)

| Setting | Value | Meaning |
|---|---|---|
| `CLOSE_RATIO` | **0.80** | a peak counts as "almost as high" if its power ≥ 80% of the highest |
| `MAX_CANDIDATES` | **3** | look at the 3 highest local peaks in the band |
| `INIT_READINGS` | **3** | readings needed before the tracker turns on |
| `INIT_AGREE_BPM` | **3.0** | those readings must all be within this range (max − min) |
| `ESCAPE_READINGS` | **3** | if the highest peak stays far away this many readings in a row, accept it |
| `FAR_BPM` | **3.0** | "far" = more than this from the chosen value |

**Local peak:** an in-band bin whose power is greater than both neighbours. The edge bins of the band count if they are greater than their one in-band neighbour.

**State:** `anchor` (BPM or None), `init` (list of recent raw BPMs), `escape_count`.

**For each reading:**
1. If the reading is not `estimated` (collecting, gap, unavailable), **reset**: `anchor=None`, `init=[]`, `escape_count=0`. Output nothing new.
2. `raw` = the highest local peak, i.e. today's answer.
3. **No anchor yet (start-up):** output `raw`. Append `raw` to `init` and keep the last `INIT_READINGS`. If `init` is full and `max − min ≤ INIT_AGREE_BPM`, set `anchor = median(init)`.
4. **Anchor set (tracking):**
   - `candidates` = local peaks with power ≥ `CLOSE_RATIO × power(raw)`, at most `MAX_CANDIDATES`.
   - `chosen` = the candidate closest to `anchor`. On a tie, take the higher power.
   - **Escape:** if `|raw − chosen| > FAR_BPM`, then `escape_count += 1`, else `escape_count = 0`. When `escape_count ≥ ESCAPE_READINGS`, set `chosen = raw` and `escape_count = 0`.
   - Output `chosen`. Set `anchor = chosen`.
5. **Quality light:** compute SNR **around the output peak**, not always the highest. Add an optional `peak_hz` argument to `self_snr_db()`. With no argument it must behave exactly as today.

Case 1 (a wrong value with a clearly higher true peak) fixes itself in step 4, because the far peak is not a candidate. Case 2 (two peaks almost equal for a long time) is handled by the escape rule.

## 5. What to build

1. `ippg/peak_tracker.py`: `class PeakTracker` with `reset()` and `update(frequencies_hz, power, estimated: bool) -> (bpm, peak_hz, info)`. `info` records `raw_bpm`, `mode` (`init` / `track` / `escape`) and `n_candidates`.
2. `live_monitor.py`: `LiveEstimator(..., tracking: bool = False)`. When `True`, use `PeakTracker` for the BPM and pass `peak_hz` to `self_snr_db`. Reset the tracker in `reset()`.
3. `ippg/tests/test_peak_tracker.py`: synthetic spectra, one test per rule:
   - start-up: no tracking until 3 readings agree; a bad start (110, 75, 76, 75) anchors at ~75
   - near-tie: picks the peak closer to the anchor
   - clear winner: a far peak with a clearly higher power wins at once
   - escape: a far peak that stays highest 3 readings in a row wins on the 3rd
   - reset after a non-estimated reading
   - `tracking=False` gives the same readings as before (bit-for-bit)
4. `ippg/b2_evaluate.py`: runs baseline and B2 on the 6 subjects from the cached npz. Writes `outputs/b2/summary.csv`, `outputs/b2/readings_subject{n}.csv` (time, ppg_bpm, baseline_bpm, b2_bpm, raw_bpm, mode, quality both) and a plot per subject (PPG / baseline / B2 over time).

## 6. Measures and pass rule (fixed now)

Count only readings that are `estimated` in **both** arms and have a PPG reference.

| Measure | What it is |
|---|---|
| within ±5 / ±3 BPM, MAE | accuracy against PPG |
| **big jumps** | consecutive readings (1 s apart) with \|ΔBPM\| > 5. Also report the same count for the PPG itself, for context |
| **helped** | readings where baseline error > 5 and B2 error ≤ 5 |
| **hurt (stuck)** | readings where baseline error ≤ 5 and B2 error > 5 |
| first-reading error | error of each subject's first estimated reading (start-up is unchanged, so this is context) |
| time to anchor | seconds from the first estimated reading until the tracker turns on, per subject |
| quality light | how often green / yellow / red, and within ±5 for each colour, both arms |

**B2 passes only if ALL of these hold (all 6 subjects pooled):**
1. big jumps **at least 25% fewer** than baseline
2. within ±5 BPM **not lower** than baseline by more than **0.5 percentage points**
3. MAE **not higher** than baseline by more than **0.10 BPM**
4. **hurt ≤ helped**
5. no single subject's within ±5 BPM drops by more than **3 percentage points**

Also report (context only, not for the pass rule): the same comparison at a **6 s** window, and what happens at Subject 5, t ≈ 34.4 s (the A1 case).

## 7. If B2 passes: port to the website

1. `web/js/tracker.js` mirrors `peak_tracker.py` exactly (same settings, same tie rules). `estimator.js` gets a `tracking` option, and `app.js` turns it **on**.
2. `web/js/signal.js`: `selfSnrDb(..., peakHz)` optional argument, same as Python.
3. Tests:
   - `web/tests/tracker.test.js`: the same synthetic cases as the Python unit tests
   - a golden test: Python writes the per-reading spectra and B2 outputs for the 6 subjects to `outputs/b2/golden.json` (git-ignored). JS must give **identical** chosen bins and modes, and SNR within 1e-6 dB. Skip when the file is missing, like the other golden tests.
4. All JS tests (29 + new) and Python tests (110 + new) must pass.

## 8. If B2 fails

Stop. Do not port. Write the report with the numbers and per-subject cases (where it hurt, where it got stuck), then wait for the user.

## 9. Report: `outputs/b2/RESULT_B2.md` (simple English)

1. Three-line summary: pass or fail, and why
2. Table: baseline vs B2 for every measure in section 6, pooled and per subject
3. The pass rule table (each rule: value, limit, pass/fail)
4. Examples: 2–3 moments where B2 helped and every moment where it hurt, with time, PPG, baseline, B2 and mode
5. The A1 case (Subject 5, 34.4 s)
6. Limits: 6 subjects, lab video only, settings not tuned, no held-out data left for B2
7. Code changes and test results
8. Add a short note to the end of `DEVELOPMENT_STATUS.md`
