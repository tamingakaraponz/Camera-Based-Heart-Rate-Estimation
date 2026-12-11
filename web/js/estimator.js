// Collect one mean skin colour per frame and re-analyse the last 8 s once per second.
// Mirrors LiveEstimator (ippg/live_monitor.py) and the window rules of evaluate()
// (ippg/replay_realtime.py) with the web settings: fixed 30 FPS, no DWT.
// No DOM: runs in Node for tests.

import { PAD_FACTOR, SignalError, analyseWindow } from "./signal.js";

export const WINDOW_SECONDS = 8;
export const UPDATE_SECONDS = 1;
export const MAX_GAP_SECONDS = 0.5;
export const ANALYSIS_FPS = 30;
// Shown BPM = a * new + (1 - a) * previous (live_monitor.DISPLAY_EMA_ALPHA); 1 = no smoothing.
// 0.8 since 2026-12-11 (docs/reports/ema_alpha_report.md); was 0.6.
export const DISPLAY_EMA_ALPHA = 0.8;
// Hide the number while the quality light is "poor" (live_monitor.HIDE_POOR).  A hidden reading keeps
// its bpm but has displayBpm null and does not feed the EMA; after a whole window with nothing shown
// the EMA restarts from the next shown value.
export const HIDE_POOR = true;
// "Too dark" hint: mean skin brightness (luma, 0-255) of the window below this.  From the dark copy of
// the dev videos (40% light + sensor noise): skin luma 61-72 still measured well, Subject 24 at 50 dropped
// to 62% within 5 BPM (docs/reports/user_guidance_note.md).  A hint only; re-check with a real webcam.
export const LOW_LIGHT_LUMA = 60;
// Movement (hand on face, head turn, talking, phone moved): a frame counts as "moving" when any colour
// channel changes by more than MOTION_RGB_STEP of its value, or the skin-pixel count by more than
// MOTION_COUNT_STEP, from the previous usable frame.  Dev 11 clean never goes above 2.2 % / 5 % per frame;
// iPhone run 1 movements reach 20 % / 36 %.  A window with movement is analysed only on the frames after
// the last moving frame + MOTION_MARGIN_SECONDS, and only once MOTION_MIN_STILL_SECONDS of them exist;
// until then the reading is "unavailable" with reason "motion".  For MOTION_HOLD_SECONDS after a moving
// frame the number stays hidden.  Results (motion_report.md, 2026-12-11): dev 11 clean 97.4 % -> 97.4 %,
// synthetic movements: number back after 5.1 s instead of 8.1 s.  motion = false turns it all off.
export const MOTION_RGB_STEP = 0.015;
export const MOTION_COUNT_STEP = 0.08;
export const MOTION_MARGIN_SECONDS = 0.5;
export const MOTION_MIN_STILL_SECONDS = 4;
export const MOTION_HOLD_SECONDS = 1;

/** Mean skin brightness (ITU-R BT.601 luma) of [r, g, b] colours. */
export function skinLuma(colours) {
  if (!colours.length) return NaN;
  let sum = 0;
  for (const [r, g, b] of colours) sum += 0.299 * r + 0.587 * g + 0.114 * b;
  return sum / colours.length;
}

export class LiveEstimator {
  constructor({ windowSeconds = WINDOW_SECONDS, updateSeconds = UPDATE_SECONDS, maxGapSeconds = MAX_GAP_SECONDS, fps = ANALYSIS_FPS,
               padFactor = PAD_FACTOR, displayAlpha = DISPLAY_EMA_ALPHA, hidePoor = HIDE_POOR, motion = true } = {}) {
    this.windowSeconds = windowSeconds;
    this.updateSeconds = updateSeconds;
    this.maxGapSeconds = maxGapSeconds;
    this.fps = fps;
    this.padFactor = padFactor;
    this.displayAlpha = displayAlpha;
    this.hidePoor = hidePoor;
    this.motion = motion;
    this.reset();
  }

  reset() {
    this.items = []; // {t, rgb | null}
    this.lastTime = -Infinity;
    this.firstValidTime = null;
    this.nextUpdate = null;
    this.latest = null;
    this.displayBpm = null;
    this.lastShownTime = null;
    this.previousValid = null; // {rgb, count} of the last usable frame
    this.lastMotionTime = -Infinity;
  }

  /** True when this frame changed too much from the previous usable one (movement). */
  isMoving(rgb, count) {
    const previous = this.previousValid;
    if (!rgb || !previous) return false;
    for (let c = 0; c < 3; c += 1) if (Math.abs(rgb[c] - previous.rgb[c]) > MOTION_RGB_STEP * previous.rgb[c]) return true;
    return Boolean(count && previous.count && Math.abs(count - previous.count) > MOTION_COUNT_STEP * previous.count);
  }

  /**
   * Add one frame (rgb null when unusable; count = skin pixels, optional, helps to see movement).
   * Returns a new reading once per update interval, else null.
   */
  push(timeS, rgb, count = null) {
    if (!Number.isFinite(timeS) || timeS <= this.lastTime) throw new Error("Observations must have strictly increasing finite times");
    this.lastTime = timeS;
    if (rgb && this.firstValidTime === null) this.firstValidTime = timeS;
    const moving = this.motion && this.isMoving(rgb, count);
    if (rgb) this.previousValid = { rgb, count };
    if (moving) this.lastMotionTime = timeS;
    this.items.push({ t: timeS, rgb, moving });
    while (this.items.length && this.items[0].t <= timeS - this.windowSeconds) this.items.shift();

    if (this.nextUpdate === null) this.nextUpdate = timeS + this.updateSeconds;
    if (timeS + 1e-9 < this.nextUpdate) return null;
    this.nextUpdate = timeS + this.updateSeconds;
    const reading = this.evaluate(timeS);
    reading.moving = this.motion && timeS - this.lastMotionTime <= MOTION_HOLD_SECONDS + 1e-9;
    if (reading.status === "estimated") {
      reading.hidden = (this.hidePoor && reading.quality === "poor") || reading.moving;
      if (!reading.hidden) {
        const stale = this.lastShownTime === null || timeS - this.lastShownTime > this.windowSeconds + 1e-9;
        this.displayBpm = this.displayBpm === null || stale ? reading.bpm
          : this.displayAlpha * reading.bpm + (1 - this.displayAlpha) * this.displayBpm;
        this.lastShownTime = timeS;
        reading.displayBpm = this.displayBpm;
      }
    } else {
      this.displayBpm = null;
      this.lastShownTime = null;
    }
    this.latest = reading;
    return this.latest;
  }

  evaluate(now) {
    const { fps, windowSeconds } = this;
    const reading = { timeS: now, status: "collecting", reason: "insufficient_history", bpm: null, displayBpm: null, hidden: false, snrDb: null, skinLuma: null, lowLight: false,
                      quality: "unknown", fps, pulse: null, frequencies: null, power: null };
    const recent = this.items.filter((o) => now - windowSeconds < o.t && o.t <= now + 1e-9);
    let valid = recent.filter((o) => o.rgb);
    if (this.firstValidTime !== null && now - this.firstValidTime >= windowSeconds - 1 / fps - 1e-8) {
      reading.status = "unavailable";
      reading.reason = "insufficient_recent_support";
    }
    // Movement in the window: keep only the still frames after it, as a shorter window.
    let start = now - windowSeconds;
    const moved = recent.filter((o) => o.moving);
    if (moved.length) {
      start = moved[moved.length - 1].t + MOTION_MARGIN_SECONDS;
      valid = valid.filter((o) => o.t > start);
      reading.motionCut = true;
      if (!valid.length || valid[valid.length - 1].t - valid[0].t < MOTION_MIN_STILL_SECONDS - 1e-9) {
        reading.status = "unavailable";
        reading.reason = "motion";
        return reading;
      }
      start = valid[0].t;
    }
    // Start tolerance: a live camera's frames do not land on a 1/fps grid (iPhone: first frame up to
    // ~0.05 s after the window start), so one-frame tolerance hid good readings.  Allow the same gap as
    // between frames; a real hole at the start is still caught by the gap check below.
    if (valid.length && valid[0].t <= start + Math.max(1 / fps, this.maxGapSeconds) + 1e-8 && valid.length >= 2) {
      let gap = Math.max(valid[0].t - start, now - valid[valid.length - 1].t);
      for (let i = 1; i < valid.length; i += 1) gap = Math.max(gap, valid[i].t - valid[i - 1].t);
      if (gap > this.maxGapSeconds) {
        reading.status = "unavailable";
        reading.reason = "input_gap";
      } else {
        try {
          const result = analyseWindow(valid.map((o) => o.t), valid.map((o) => o.rgb), fps, { padFactor: this.padFactor });
          const luma = skinLuma(valid.map((o) => o.rgb));
          Object.assign(reading, { status: "estimated", reason: "", bpm: result.bpm, snrDb: result.snrDb,
                                   skinLuma: luma, lowLight: luma < LOW_LIGHT_LUMA,
                                   quality: result.quality, pulse: result.filtered, frequencies: result.frequencies,
                                   power: result.power, stages: result });
        } catch (error) {
          if (!(error instanceof SignalError)) throw error;
          reading.status = "unavailable";
          reading.reason = error.message;
        }
      }
    }
    return reading;
  }
}
