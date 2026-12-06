// Skin selection "S3+F2" and the mean skin colour per frame.
// Mirrors ChromaHairSkinDetector, mean_skin_rgb and combined_rgb (ippg/ippg_v2_refactored.py,
// ippg/live_monitor.py), which are the versions tested on the dataset.
//
//   S3: keep pixels whose Cr/Cb colour is within +-9 of this person's cheek colour (learnt in the
//       first 3 s; brightness ignored).
//   F2: drop dark pixels (hair, shadow: V < 60) and pixels on strong edges (strands: |Laplacian| > 40).
//
// The thresholds were tuned on small crops, so every region is resized to a fixed work size first.

import {
  bgrToGray,
  bgrToSV,
  bgrToYCrCb,
  fillPolyMask,
  laplacian3,
  resizeArea,
  resizeNearest,
} from "./imageops.js";
import { polygonBox } from "./roi.js";

export const SKIN_SETTINGS = {
  calibrationSeconds: 3.0,   // IPPGConfig.chroma_calibration_seconds
  halfWidth: 9,              // chroma_half_width
  darkValueMax: 60,          // hair_dark_value_max
  edgeLaplacianMin: 40,      // hair_edge_laplacian_min
  skinValueMin: 40,          // skin_value_min (warm-up preview only)
  minPixels: 20,             // minimum_skin_pixels_per_region
  warmupSaturationMin: 5,
};

// [width, height]
export const WORK_SIZE = { forehead: [96, 48], left_cheek: [64, 64], right_cheek: [64, 64] };
export const REGION_NAMES = Object.keys(WORK_SIZE);
const CHEEKS = ["left_cheek", "right_cheek"];

export class SkinError extends Error {}

/**
 * Cut one polygon out of an RGBA frame (canvas getImageData) as BGR, with its polygon mask.
 * Same result as the Python tracker's crop: bounding box, BGR pixels, 0/255 geometry.
 */
export function cropRegion(rgba, frameWidth, frameHeight, polygon) {
  const box = polygonBox(polygon);
  const [left, top, right, bottom] = box;
  const width = right - left;
  const height = bottom - top;
  const bgr = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y += 1) {
    let from = ((top + y) * frameWidth + left) * 4;
    let to = y * width * 3;
    for (let x = 0; x < width; x += 1) {
      bgr[to] = rgba[from + 2];
      bgr[to + 1] = rgba[from + 1];
      bgr[to + 2] = rgba[from];
      from += 4;
      to += 3;
    }
  }
  return { bgr, width, height, box, geometry: fillPolyMask(polygon, box) };
}

/** Work-size copy of a region: image (area resize) and geometry (nearest). */
function toWorkSize(region, name) {
  const size = WORK_SIZE[name];
  if (!size) throw new SkinError(`unknown region '${name}'`);
  const [w, h] = size;
  return {
    w,
    h,
    bgr: resizeArea(region.bgr, region.width, region.height, w, h, 3),
    geometry: resizeNearest(region.geometry, region.width, region.height, w, h, 1),
  };
}

export class ChromaHairSkinDetector {
  constructor(settings = SKIN_SETTINGS) {
    this.settings = settings;
    this.reset();
  }

  reset() {
    this.calibrationStart = null;
    this.crHistogram = new Uint32Array(256);
    this.cbHistogram = new Uint32Array(256);
    this.samples = 0;
    this.reference = null; // [Cr, Cb]
    this.ready = false;
  }

  /** Collect cheek Cr/Cb values; after calibrationSeconds freeze their median as the reference. */
  calibrate(regions, timeSeconds) {
    if (this.ready) return;
    if (this.calibrationStart === null) this.calibrationStart = timeSeconds;
    for (const name of CHEEKS) {
      const work = toWorkSize(regions[name], name);
      const { cr, cb } = bgrToYCrCb(work.bgr, work.w * work.h);
      for (let i = 0; i < cr.length; i += 1) {
        if (work.geometry[i] > 0) {
          this.crHistogram[cr[i]] += 1;
          this.cbHistogram[cb[i]] += 1;
          this.samples += 1;
        }
      }
    }
    if (timeSeconds - this.calibrationStart >= this.settings.calibrationSeconds) {
      if (this.samples > 0) {
        this.reference = [histogramMedian(this.crHistogram, this.samples), histogramMedian(this.cbHistogram, this.samples)];
      }
      this.crHistogram.fill(0);
      this.cbHistogram.fill(0);
      this.ready = true;
    }
  }

  progress(timeSeconds) {
    if (this.ready) return 1;
    if (this.calibrationStart === null) return 0;
    const fraction = (timeSeconds - this.calibrationStart) / Math.max(this.settings.calibrationSeconds, 1e-6);
    return Math.min(1, Math.max(0, fraction));
  }

  /** 0/255 skin mask the size of `region` (before the polygon test it is computed at work size). */
  createMask(region, name) {
    const work = toWorkSize(region, name);
    const pixels = work.w * work.h;
    const { s, v } = bgrToSV(work.bgr, pixels);
    const keep = new Uint8Array(pixels);
    const settings = this.settings;
    if (!this.ready) {
      // Warm-up preview only; the caller does not use these pixels.
      for (let i = 0; i < pixels; i += 1) {
        keep[i] = s[i] >= settings.warmupSaturationMin && v[i] >= settings.skinValueMin ? 1 : 0;
      }
    } else {
      const { cr, cb } = bgrToYCrCb(work.bgr, pixels);
      const lap = laplacian3(bgrToGray(work.bgr, pixels), work.w, work.h);
      for (let i = 0; i < pixels; i += 1) {
        let ok = v[i] >= settings.darkValueMax && Math.abs(lap[i]) <= settings.edgeLaplacianMin;
        if (ok && this.reference !== null) {
          ok = Math.abs(cr[i] - this.reference[0]) <= settings.halfWidth
            && Math.abs(cb[i] - this.reference[1]) <= settings.halfWidth;
        }
        keep[i] = ok ? 1 : 0;
      }
    }
    for (let i = 0; i < pixels; i += 1) keep[i] = keep[i] && work.geometry[i] > 0 ? 255 : 0;
    const mask = resizeNearest(keep, work.w, work.h, region.width, region.height, 1);
    for (let i = 0; i < mask.length; i += 1) if (region.geometry[i] === 0) mask[i] = 0;
    return mask;
  }
}

/** numpy.median of values held as a 0..255 histogram. */
export function histogramMedian(histogram, total) {
  const at = (rank) => {
    let seen = 0;
    for (let value = 0; value < histogram.length; value += 1) {
      seen += histogram[value];
      if (seen > rank) return value;
    }
    return histogram.length - 1;
  };
  return total % 2 === 1 ? at((total - 1) / 2) : (at(total / 2 - 1) + at(total / 2)) / 2;
}

/** Mean [R, G, B] of the skin pixels of one region, its mask and pixel count. */
export function meanSkinRgb(region, name, detector) {
  const mask = detector.createMask(region, name);
  let count = 0;
  let b = 0;
  let g = 0;
  let r = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (mask[i] > 0) {
      count += 1;
      b += region.bgr[3 * i];
      g += region.bgr[3 * i + 1];
      r += region.bgr[3 * i + 2];
    }
  }
  if (count < detector.settings.minPixels) {
    throw new SkinError("Not enough skin pixels were detected in one of the face regions.");
  }
  return { rgb: [r / count, g / count, b / count], count, mask };
}

/** Pixel-count weighted mean RGB of forehead and both cheeks (throws SkinError). */
export function combinedRgb(regions, detector) {
  const parts = REGION_NAMES.map((name) => meanSkinRgb(regions[name], name, detector));
  const total = parts.reduce((sum, part) => sum + part.count, 0);
  const rgb = [0, 1, 2].map((c) => parts.reduce((sum, part) => sum + part.rgb[c] * part.count, 0) / total);
  return { rgb, parts };
}

/**
 * One video frame -> {status, rgb, parts, message}.  Same decisions as live_monitor.measure_frame
 * after the face step: calibrating -> valid / invalid_skin.
 */
export function measureSkin(regions, detector, timeSeconds) {
  detector.calibrate(regions, timeSeconds);
  if (!detector.ready) {
    return { status: "calibrating", rgb: null, parts: null, message: "กำลังปรับเทียบสีผิว นั่งนิ่งๆ" };
  }
  try {
    const { rgb, parts } = combinedRgb(regions, detector);
    return { status: "valid", rgb, parts, message: "กำลังวัด นั่งนิ่งๆ" };
  } catch (error) {
    if (!(error instanceof SkinError)) throw error;
    return { status: "invalid_skin", rgb: null, parts: null, message: "เจอพิกเซลผิวน้อยเกินไป" };
  }
}
