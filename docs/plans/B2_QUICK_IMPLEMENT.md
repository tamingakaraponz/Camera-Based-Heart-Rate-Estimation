# B2 quick check: implementation guide (for another AI)

Written 2026-12-08. This is a step-by-step guide for **section 0 of `B2_TRACKING_PLAN.md`** (the quick check). Read `B2_TRACKING_PLAN.md` sections 0, 2, 3 and 4 first. Sections 4 (tracker rules) and 3 (rules you must not break) are binding. Facts below were checked against the code on 2026-12-08.

The user is practising English: write the report in **simple English**.

---

## 1. Environment

- Project: `C:\Users\Akkarapon\Downloads\Project scius\SCiUS-Project`
- Python: `..\.venv\Scripts\python.exe` (run from the project root), or `..\..\.venv\Scripts\python.exe` from `ippg\`
- Python tests: `cd ippg; ..\..\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` → **110 pass today**. pytest is not installed.
- Run scripts from files: `python file.py < /dev/null`. **Never pipe a heredoc into python's stdin.** It has hung several times.
- Output folder: `outputs/b2/` (git-ignored). Make it if missing.
- **Do not** commit, push, deploy, or edit anything under `web/`.

## 2. Code facts you need

- `ippg/replay_realtime.py`, `evaluate(buffer, now, seconds, fps, config, reference=None, max_gap=...)` returns `(row, stages)`.
  - When `row["status"] == "estimated"`: `row["ippg_bpm"]` is the highest bin in 0.6–3.0 Hz (`core.estimate_heart_rate`). `stages["frequencies_hz"]` and `stages["power"]` (= `abs(fft)**2`) hold the spectrum.
  - Otherwise `stages` is `{}`.
- `ippg/live_monitor.py`:
  - `LiveEstimator(config, window_s=10.0, update_s=1.0, max_gap_s=..., fixed_fps=None)`. `push(time_s, rgb_or_None, status)` returns a `Reading(time_s, status, reason, bpm, snr_db, quality, fps, pulse)` once per second, else `None`.
  - The SNR comes from `self_snr_db(frequencies, power, low_hz, high_hz, half_width_hz=0.1)`. It always centres on the strongest in-band bin and returns `(snr_db, peak_hz)`. `quality_level(snr_db)` turns that into the light colour.
  - The band limits are `config.forehead_low_hz` / `config.forehead_high_hz`.
- Web-equivalent config: `core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")` with `fixed_fps=30.0`.
- `ippg/web_reference.py`:
  - `DEVELOPMENT = (5, 8, 12, 13, 14, 15)`, `HELD_OUT = {9, 10, 11}`, `OUTPUT`, `subject_folder(n)`
  - `extract_frames(n, config)` returns the **cached** `outputs/web_prep/frames/subject{n}.npz` (keys `time_s`, `status`, `rgb` with NaN rows when unusable). All 6 caches exist. **If a cache were missing it would decode the video. Stop instead; that must not happen.**
  - `score(readings, reference, window_s)` gives rows `{time_s, bpm, ppg_bpm, error, snr_db}` for estimated readings with a PPG reference. `summarise(rows)` gives n / mae / median / within5.
  - Reference: `from skin_select.reference import load_reference`, then `load_reference(subject_folder(n) / "ground_truth.txt")`. **PPG waveform only.**
- How existing scripts feed frames: `value = None if np.any(np.isnan(rgb)) else rgb`, then `estimator.push(float(t), value, str(status))`. Copy this.

## 3. Steps

### Step 1: `ippg/peak_tracker.py`
Implement `PeakTracker` exactly as in `B2_TRACKING_PLAN.md` section 4 (settings as constructor arguments with those defaults):
- `reset()`
- `update(frequencies_hz, power, low_hz, high_hz) -> (bpm, peak_hz, info)` for an estimated reading. `info = {"raw_bpm", "mode": "init"|"track"|"escape", "n_candidates", "anchor_bpm"}`.
- Local peaks: in-band bins with power greater than both in-band neighbours. A band-edge bin counts if it is greater than its single in-band neighbour.
- **Check:** with this definition, the highest local peak is always the in-band argmax. So `raw_bpm` must equal `row["ippg_bpm"]` exactly. Assert this in the code (raise if it ever differs).

### Step 2: hook into `LiveEstimator`
- New argument `tracking: bool = False` and `tracker_settings: dict | None = None`.
- In `push()`, after `evaluate()`:
  - If not estimated → `tracker.reset()`.
  - If estimated and `tracking` → take `bpm, peak_hz` from the tracker and call `self_snr_db(..., peak_hz=peak_hz)`.
- Add `peak_hz: float | None = None` to `self_snr_db`. When given, centre the signal there (the ±0.1 Hz band and its 2× harmonic). When `None`, behaviour must be **identical** to today.
- Store the last `info` on the estimator (e.g. `self.last_tracking`) for the evaluation script.
- `tracking=False` must give **bit-for-bit** the same readings as today.

### Step 3: `ippg/tests/test_peak_tracker.py`
Synthetic spectra (a `frequencies_hz` grid at 0.125 Hz spacing, a hand-made `power` array). One test per case:
1. Start-up: raw 110, 75, 76, 75 → no tracking on the 1st–3rd readings; it anchors on the 4th call at ~75 (the last three agree).
2. Near-tie: anchor 98, peaks 98 (power 10.0) and 105 (power 10.3) → picks 98.
3. Clear winner: anchor 98, peaks 98 (power 5) and 75 (power 10) → picks 75 at once (98 is only 50%).
4. Escape: anchor 98, the far peak is highest but within 80% for 3 readings → readings 1–2 output 98, reading 3 outputs the far peak with `mode == "escape"`.
5. Reset clears the anchor.
6. `self_snr_db` with `peak_hz=None` equals the old result. With `peak_hz` at the strongest bin it equals the old result too.
7. `LiveEstimator(tracking=False)` gives the same readings as before on a short synthetic RGB stream.

Run all Python tests: **110 old + new must pass.**

### Step 4: `ippg/experiments/b2_quick.py`
Five runs on subjects 5, 8, 12, 13, 14, 15 (refuse anything in `HELD_OUT` and Subject 3):

| Run | window_s | tracking | CLOSE_RATIO |
|---|---|---|---|
| A | 8 | off | — |
| B | 8 | on | 0.80 |
| C | 8 | on | 0.90 |
| D0 | 6 | off | — |
| D | 6 | on | 0.80 |

For each subject and run, collect the readings, then:
- **Pair** each tracker run with its own baseline (B and C with A, D with D0). Count only readings that are `estimated` in both and have a PPG row from `score()`.
- Measures (from plan section 6): within ±5, within ±3, MAE, **big jumps** (consecutive paired readings 1 s apart with |ΔBPM| > 5; also the same count for the PPG values), **helped** (baseline error > 5 and tracker error ≤ 5), **hurt** (the reverse), and mode counts (init / track / escape).
- Pooled over the 6 subjects **and** per subject.
- Write `outputs/b2/quick_summary.csv` and `outputs/b2/quick_readings_subject{n}.csv` (time, ppg_bpm, A/B/C/D0/D bpm, raw_bpm, mode). Also save one plot per subject, `outputs/b2/quick_subject{n}.png` (PPG, A, B over time, 8 s).
- Print the **Subject 5, t ≈ 34.4 s** readings for A, B and C.

### Step 5: report `outputs/b2/QUICK_B2.md` (one page, simple English)
1. Three-line summary: does it look promising? (Rule: B or C cuts big jumps by about 25% or more, **and** within ±5 does not drop, **and** hurt ≤ helped.)
2. One table: rows = runs A, B, C, D0, D; columns = the measures above.
3. Per-subject within ±5 for each run (small table).
4. Every "hurt" moment: subject, time, PPG, baseline, tracker, mode.
5. The Subject 5, 34.4 s case.
6. Limits: 6 subjects, lab video, settings not tuned, quick check only.
7. Code changes and test results (counts).

Then **stop and wait for the user**. Do not start the detailed grid test, and do not touch the website.

## 4. If something looks wrong: save evidence

Put it in `outputs/b2/problems.md`, one line per problem: what, where (subject / time / file), the numbers, and your guess (say "guess" or "confirmed"). Examples:
- any old test fails, or `tracking=False` changes any reading
- the `raw_bpm == ippg_bpm` assertion fails
- a run has a different number of readings from its baseline
- the tracker stays in `init` for a whole subject (never anchors)
- an escape happens more than 5 times for one subject
- `hurt > helped` for any run

Save console output of failing commands to `outputs/b2/log_*.txt`. Do not "fix" a problem by changing the settings in plan section 4. Report it instead.
