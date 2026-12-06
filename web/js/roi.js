// Forehead and cheek polygons from MediaPipe face landmarks.
// Mirrors MediaPipeRegionTracker in ippg/ippg_v2_refactored.py so that the
// browser picks the same skin areas as the tested Python pipeline.

// MediaPipe Face Mesh indices (copied from FOREHEAD_LANDMARKS etc. in Python).
export const ROI_LANDMARKS = {
  forehead: [21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251,
             300, 293, 334, 296, 336, 107, 66, 105, 63, 70],
  left_cheek: [50, 101, 118, 117, 123, 147, 187, 207, 206, 205],
  right_cheek: [280, 330, 347, 346, 352, 376, 411, 427, 426, 425],
};
export const ROI_NAMES = Object.keys(ROI_LANDMARKS);

// IPPGConfig.landmark_ema_alpha
export const LANDMARK_EMA_ALPHA = 0.35;

/** numpy.rint: round half to even (Math.round would send 2.5 to 3, numpy to 2). */
export function rint(value) {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Normalised landmarks -> pixel points clipped to the frame (float, like Python). */
export function toPixelPoints(landmarks, width, height) {
  const points = new Float64Array(landmarks.length * 2);
  landmarks.forEach((landmark, index) => {
    points[2 * index] = Math.min(Math.max(landmark.x * width, 0), width - 1);
    points[2 * index + 1] = Math.min(Math.max(landmark.y * height, 0), height - 1);
  });
  return points;
}

/** Exponential smoothing of landmark positions; forgets everything when the face is lost. */
export class LandmarkSmoother {
  constructor(alpha = LANDMARK_EMA_ALPHA) {
    this.alpha = alpha;
    this.points = null;
  }

  reset() {
    this.points = null;
  }

  update(points) {
    if (this.points === null || this.points.length !== points.length) {
      this.points = Float64Array.from(points);
    } else {
      for (let i = 0; i < points.length; i += 1) {
        this.points[i] = this.alpha * points[i] + (1 - this.alpha) * this.points[i];
      }
    }
    return this.points;
  }
}

/** Integer polygon [[x, y], ...] for each ROI, from smoothed float points. */
export function roiPolygons(smoothedPoints) {
  const polygons = {};
  for (const name of ROI_NAMES) {
    polygons[name] = ROI_LANDMARKS[name].map((index) => [
      rint(smoothedPoints[2 * index]),
      rint(smoothedPoints[2 * index + 1]),
    ]);
  }
  return polygons;
}

/** Bounding box [left, top, right, bottom) of a polygon, as cv2.boundingRect gives it. */
export function polygonBox(polygon) {
  const xs = polygon.map((p) => p[0]);
  const ys = polygon.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs) + 1, Math.max(...ys) + 1];
}
