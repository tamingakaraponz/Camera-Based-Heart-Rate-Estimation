// From mean skin colour per frame to a heart rate: resample -> POS -> band-pass -> spectrum -> BPM.
// Mirrors resample_to_fps, calculate_pos, bandpass_filter, calculate_spectrum, estimate_heart_rate
// (ippg/ippg_v2_refactored.py) and self_snr_db, quality_level (ippg/live_monitor.py).
// The web version has no DWT step (measured: no accuracy loss, see outputs/web_prep/RESULT.md).
// No DOM: runs in Node for tests.

import { BAND_HZ, FILTER_A, FILTER_B, FILTER_PADLEN, FILTER_ZI } from "./filter_coefficients.js";
import { rint } from "./roi.js";

export const POS_WINDOW_SECONDS = 1.6;   // IPPGConfig.pos_window_seconds
export const POS_EPSILON = 1e-8;         // IPPGConfig.pos_epsilon
export const PEAK_HALF_WIDTH_HZ = 0.1;
export const GOOD_SNR_DB = 0.0;
export const FAIR_SNR_DB = -2.0;
export const PAD_FACTOR = 8;             // live_monitor.PAD_FACTOR (B1); 1 = off
export { BAND_HZ };

/** A condition Python reports with ValueError (not enough data, flat pulse...): a normal "no reading". */
export class SignalError extends Error {}

const mean = (x) => x.reduce((p, q) => p + q, 0) / x.length;
const populationStd = (x) => {
  const m = mean(x);
  return Math.sqrt(x.reduce((s, v) => s + (v - m) * (v - m), 0) / x.length);
};
const peakToPeak = (x) => Math.max(...x) - Math.min(...x);

/** np.interp for increasing xp: linear, clamped to the end values. */
export function interp(x, xp, fp) {
  const out = new Float64Array(x.length);
  let j = 0;
  for (let i = 0; i < x.length; i += 1) {
    const v = x[i];
    if (v <= xp[0]) out[i] = fp[0];
    else if (v >= xp[xp.length - 1]) out[i] = fp[fp.length - 1];
    else {
      while (xp[j + 1] < v) j += 1;
      const w = (v - xp[j]) / (xp[j + 1] - xp[j]);
      out[i] = fp[j] + w * (fp[j + 1] - fp[j]);
    }
  }
  return out;
}

/** Uniform time grid and RGB (array of [r,g,b]) at `fps`, like resample_to_fps. */
export function resampleToFps(times, rgb, fps) {
  if (times.length < 2) throw new SignalError("At least two samples are required for resampling.");
  for (let i = 1; i < times.length; i += 1) {
    if (!(times[i] > times[i - 1])) throw new SignalError("time_seconds must be strictly increasing.");
  }
  const count = Math.floor((times[times.length - 1] - times[0]) * fps) + 1;
  if (count < 2) throw new SignalError("The signal duration is too short for resampling.");
  const grid = new Float64Array(count);
  for (let i = 0; i < count; i += 1) grid[i] = times[0] + i / fps;
  const channels = [0, 1, 2].map((c) => interp(grid, times, rgb.map((row) => row[c])));
  return { grid, rgb: Array.from(grid, (_, i) => [channels[0][i], channels[1][i], channels[2][i]]) };
}

/** Plane-Orthogonal-to-Skin pulse (overlap-add of 1.6 s windows), like calculate_pos. */
export function calculatePos(rgb, fps, windowSeconds = POS_WINDOW_SECONDS, epsilon = POS_EPSILON) {
  const windowSamples = Math.max(2, rint(windowSeconds * fps));
  if (rgb.length < windowSamples) {
    throw new SignalError(`POS needs at least ${windowSamples} samples but received ${rgb.length}.`);
  }
  const pulse = new Float64Array(rgb.length);
  const first = new Float64Array(windowSamples);
  const second = new Float64Array(windowSamples);
  const window = new Float64Array(windowSamples);
  for (let start = 0; start + windowSamples <= rgb.length; start += 1) {
    const means = [0, 1, 2].map((c) => {
      let sum = 0;
      for (let i = 0; i < windowSamples; i += 1) sum += rgb[start + i][c];
      return sum / windowSamples;
    });
    if (means.some((m) => Math.abs(m) <= epsilon)) throw new SignalError("POS encountered a zero RGB channel mean.");
    for (let i = 0; i < windowSamples; i += 1) {
      const row = rgb[start + i];
      const n0 = row[0] / means[0];
      const n1 = row[1] / means[1];
      const n2 = row[2] / means[2];
      first[i] = n1 - n2;
      second[i] = n1 + n2 - 2 * n0;
    }
    const secondStd = populationStd(second);
    const alpha = secondStd <= epsilon ? 0 : populationStd(first) / secondStd;
    for (let i = 0; i < windowSamples; i += 1) window[i] = first[i] + alpha * second[i];
    const windowMean = mean(window);
    for (let i = 0; i < windowSamples; i += 1) pulse[start + i] += window[i] - windowMean;
  }
  return pulse;
}

/** Direct-form II transposed IIR filter with initial state z (length order). */
function lfilter(x, z0) {
  const order = FILTER_B.length - 1;
  const z = Float64Array.from(z0);
  const y = new Float64Array(x.length);
  for (let n = 0; n < x.length; n += 1) {
    const xn = x[n];
    const yn = FILTER_B[0] * xn + z[0];
    for (let k = 1; k < order; k += 1) z[k - 1] = z[k] + FILTER_B[k] * xn - FILTER_A[k] * yn;
    z[order - 1] = FILTER_B[order] * xn - FILTER_A[order] * yn;
    y[n] = yn;
  }
  return y;
}

/** scipy.signal.filtfilt(b, a, x) with default odd padding, for the fixed 30 FPS coefficients. */
export function bandpassFiltfilt(signal) {
  const pad = FILTER_PADLEN;
  const required = 3 * Math.max(FILTER_A.length, FILTER_B.length) + 1;
  if (signal.length < required) {
    throw new SignalError(`The filter needs at least ${required} valid samples, but only ${signal.length} were extracted.`);
  }
  const n = signal.length;
  const extended = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i += 1) extended[i] = 2 * signal[0] - signal[pad - i];
  extended.set(signal, pad);
  for (let i = 0; i < pad; i += 1) extended[pad + n + i] = 2 * signal[n - 1] - signal[n - 2 - i];
  let y = lfilter(extended, FILTER_ZI.map((v) => v * extended[0]));
  y = y.reverse();
  y = lfilter(y, FILTER_ZI.map((v) => v * y[0])).reverse();
  return y.slice(pad, pad + n);
}

/** Resampled, mean-centred signal exactly as calculate_spectrum uses it. */
function uniformCentred(grid, signal, fps) {
  const step = 1 / fps;
  // np.arange(start, stop, step) has ceil((stop - start) / step) points, in plain floating point.
  const count = Math.ceil((grid[grid.length - 1] - grid[0]) / step);
  if (count < 2) throw new SignalError("The extracted signal is too short for FFT analysis.");
  const times = new Float64Array(count);
  for (let i = 0; i < count; i += 1) times[i] = grid[0] + i * step;
  const uniform = interp(times, grid, signal);
  const m = mean(uniform);
  return uniform.map((v) => v - m);
}

/**
 * Positive-frequency spectrum of a mean-centred signal on a uniform grid at `fps`, like
 * calculate_spectrum (np.fft.rfft).  A direct DFT: ~300 samples x 150 bins, fast enough once a second.
 */
export function calculateSpectrum(grid, signal, fps) {
  const step = 1 / fps;
  const centred = uniformCentred(grid, signal, fps);
  const count = centred.length;
  const bins = Math.floor(count / 2) + 1;
  const binSpacing = 1.0 / (count * step);
  const frequencies = new Float64Array(bins);
  const real = new Float64Array(bins);
  const imag = new Float64Array(bins);
  for (let k = 0; k < bins; k += 1) {
    frequencies[k] = k * binSpacing; // np.fft.rfftfreq: arange * (1 / (n * d)); bins land exactly on +-0.1 Hz edges, so rounding must match
    let re = 0;
    let im = 0;
    for (let n = 0; n < count; n += 1) {
      const angle = (2 * Math.PI * k * n) / count;
      re += centred[n] * Math.cos(angle);
      im -= centred[n] * Math.sin(angle);
    }
    real[k] = re;
    imag[k] = im;
  }
  const power = real.map((re, k) => re * re + imag[k] * imag[k]);
  return { frequencies, power };
}

/** BPM from the strongest bin in [low, high] Hz. */
export function estimateHeartRate(frequencies, power, lowHz = BAND_HZ[0], highHz = BAND_HZ[1]) {
  let best = -1;
  for (let k = 0; k < frequencies.length; k += 1) {
    if (frequencies[k] >= lowHz && frequencies[k] <= highHz && (best < 0 || power[k] > power[best])) best = k;
  }
  if (best < 0) throw new SignalError("The FFT contains no bins inside the heart-rate range.");
  if (Math.sqrt(power[best]) <= 1e-12) throw new SignalError("No usable spectral peak in the heart-rate range; BPM is unavailable.");
  return frequencies[best] * 60;
}

/**
 * B1, like refine_peak_zeropad (ippg/live_monitor.py): the peak in Hz on a `padFactor`-times
 * zero-padded FFT, searching only +-1 coarse bin around `peakHz`.  Only those ~2*padFactor+1
 * fine bins are computed (the padded zeros add nothing to the sums), so it costs about as
 * much as 17 coarse bins.  padFactor <= 1 returns `peakHz` unchanged.
 */
export function refinePeakZeropad(grid, signal, fps, coarseFrequencies, peakHz, lowHz = BAND_HZ[0], highHz = BAND_HZ[1], padFactor = PAD_FACTOR) {
  if (padFactor <= 1) return peakHz;
  const centred = uniformCentred(grid, signal, fps);
  const size = centred.length * padFactor;
  const binSpacing = 1.0 / (size * (1 / fps)); // np.fft.rfftfreq(size, d=1/fps)
  const spacing = coarseFrequencies[1] - coarseFrequencies[0];
  const first = Math.max(0, Math.floor((peakHz - spacing) / binSpacing) - 1);
  const last = Math.min(Math.floor(size / 2), Math.ceil((peakHz + spacing) / binSpacing) + 1);
  let bestHz = peakHz;
  let bestPower = -1;
  for (let k = first; k <= last; k += 1) {
    const f = k * binSpacing;
    if (!(Math.abs(f - peakHz) <= spacing + 1e-12 && f >= lowHz && f <= highHz)) continue;
    let re = 0;
    let im = 0;
    for (let n = 0; n < centred.length; n += 1) {
      const angle = (2 * Math.PI * ((k * n) % size)) / size;
      re += centred[n] * Math.cos(angle);
      im -= centred[n] * Math.sin(angle);
    }
    const p = re * re + im * im;
    if (p > bestPower) { bestPower = p; bestHz = f; } // first maximum wins, like np.argmax
  }
  return bestHz;
}

/** [snr dB, peak Hz] from the video spectrum alone: signal = peak and 2x peak (+-0.1 Hz), noise = rest of band. */
export function selfSnrDb(frequencies, power, lowHz = BAND_HZ[0], highHz = BAND_HZ[1], halfWidth = PEAK_HALF_WIDTH_HZ) {
  let peakIndex = -1;
  let total = 0;
  for (let k = 0; k < frequencies.length; k += 1) {
    if (frequencies[k] >= lowHz && frequencies[k] <= highHz) {
      total += power[k];
      if (peakIndex < 0 || power[k] > power[peakIndex]) peakIndex = k;
    }
  }
  if (peakIndex < 0 || total <= 0) return [NaN, NaN];
  const peak = frequencies[peakIndex];
  let signal = 0;
  let noise = 0;
  for (let k = 0; k < frequencies.length; k += 1) {
    if (frequencies[k] < lowHz || frequencies[k] > highHz) continue;
    const near = Math.abs(frequencies[k] - peak) <= halfWidth || Math.abs(frequencies[k] - 2 * peak) <= halfWidth;
    if (near) signal += power[k];
    else noise += power[k];
  }
  if (noise <= 0) return [Infinity, peak];
  return [10 * Math.log10(signal / noise), peak];
}

export function qualityLevel(snrDb) {
  if (snrDb === null || snrDb === undefined || Number.isNaN(snrDb)) return "unknown";
  if (snrDb >= GOOD_SNR_DB) return "good";
  if (snrDb >= FAIR_SNR_DB) return "fair";
  return "poor";
}

/** Whole chain for one window of [r,g,b] samples with times: everything the page and the tests need. */
export function analyseWindow(times, rgb, fps, { padFactor = 1 } = {}) {
  const { grid, rgb: resampled } = resampleToFps(times, rgb, fps);
  const pos = calculatePos(resampled, fps);
  if (peakToPeak(pos) <= 1e-12) throw new SignalError("Pulse is flat; insufficient signal to estimate BPM.");
  const filtered = bandpassFiltfilt(pos);
  if (!filtered.every(Number.isFinite) || peakToPeak(filtered) <= 1e-12) {
    throw new SignalError("Filtered pulse is invalid or flat; cannot estimate BPM.");
  }
  const { frequencies, power } = calculateSpectrum(grid, filtered, fps);
  const coarseBpm = estimateHeartRate(frequencies, power);
  const [snrDb, peakHz] = selfSnrDb(frequencies, power);
  const bpm = padFactor > 1 ? 60 * refinePeakZeropad(grid, filtered, fps, frequencies, peakHz, BAND_HZ[0], BAND_HZ[1], padFactor) : coarseBpm;
  return { grid, resampledRgb: resampled, pos, filtered, frequencies, power, coarseBpm, bpm, snrDb, quality: qualityLevel(snrDb) };
}
