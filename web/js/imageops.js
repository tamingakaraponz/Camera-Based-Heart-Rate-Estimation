// Small image operations that copy what OpenCV does in the Python pipeline, so the
// skin selection in the browser picks the same pixels.  No DOM: runs in Node for tests.
//
// Images are Uint8Array, row-major, `cn` channels interleaved (BGR order, like OpenCV).
// Masks are Uint8Array with 0 / 255.

// ---------------------------------------------------------------- colour conversion
// OpenCV converts 8-bit images with 14-bit fixed-point integers, not floating point.

const SHIFT = 14;
const ROUND = 1 << (SHIFT - 1);
const R2Y = 4899;
const G2Y = 9617;
const B2Y = 1868;
const CR_COEF = 11682;
const CB_COEF = 9241;
const CHROMA_OFFSET = 128 << SHIFT;

const clip255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

/** cv2.cvtColor(BGR2GRAY) */
export function bgrToGray(bgr, pixels) {
  const gray = new Uint8Array(pixels);
  for (let i = 0; i < pixels; i += 1) {
    gray[i] = (bgr[3 * i] * B2Y + bgr[3 * i + 1] * G2Y + bgr[3 * i + 2] * R2Y + ROUND) >> SHIFT;
  }
  return gray;
}

/** cv2.cvtColor(BGR2YCrCb) -> {y, cr, cb} planes */
export function bgrToYCrCb(bgr, pixels) {
  const y = new Uint8Array(pixels);
  const cr = new Uint8Array(pixels);
  const cb = new Uint8Array(pixels);
  for (let i = 0; i < pixels; i += 1) {
    const b = bgr[3 * i];
    const g = bgr[3 * i + 1];
    const r = bgr[3 * i + 2];
    const luma = (b * B2Y + g * G2Y + r * R2Y + ROUND) >> SHIFT;
    y[i] = luma;
    cr[i] = clip255(((r - luma) * CR_COEF + CHROMA_OFFSET + ROUND) >> SHIFT);
    cb[i] = clip255(((b - luma) * CB_COEF + CHROMA_OFFSET + ROUND) >> SHIFT);
  }
  return { y, cr, cb };
}

/** cv2.cvtColor(BGR2HSV) -> {s, v} planes (8-bit: S and V in 0..255; hue is not needed). */
export function bgrToSV(bgr, pixels) {
  const s = new Uint8Array(pixels);
  const v = new Uint8Array(pixels);
  for (let i = 0; i < pixels; i += 1) {
    const b = bgr[3 * i];
    const g = bgr[3 * i + 1];
    const r = bgr[3 * i + 2];
    const value = Math.max(b, g, r);
    const diff = value - Math.min(b, g, r);
    v[i] = value;
    // OpenCV: s = round(255 * diff / value) via a table of round(255 * 4096 / v)
    s[i] = value === 0 ? 0 : (diff * Math.round((255 * 4096) / value) + (1 << 11)) >> 12;
  }
  return { s, v };
}

// ---------------------------------------------------------------- Laplacian
// cv2.Laplacian(gray, CV_16S, ksize=3) uses [[2,0,2],[0,-8,0],[2,0,2]] (not the textbook
// [[0,1,0],[1,-4,1],[0,1,0]]) and mirrors the border without repeating the edge pixel.

function reflect101(index, size) {
  if (size === 1) return 0;
  if (index < 0) return -index;
  if (index >= size) return 2 * size - 2 - index;
  return index;
}

export function laplacian3(gray, width, height) {
  const out = new Int16Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const up = reflect101(y - 1, height) * width;
    const mid = y * width;
    const down = reflect101(y + 1, height) * width;
    for (let x = 0; x < width; x += 1) {
      const left = reflect101(x - 1, width);
      const right = reflect101(x + 1, width);
      out[mid + x] = 2 * (gray[up + left] + gray[up + right] + gray[down + left] + gray[down + right]) - 8 * gray[mid + x];
    }
  }
  return out;
}

// ---------------------------------------------------------------- resizing

/** cv2.resize(..., INTER_NEAREST): source pixel = floor(destination * src / dst). */
export function resizeNearest(src, sw, sh, dw, dh, cn = 1) {
  const out = new Uint8Array(dw * dh * cn);
  const scaleX = 1 / (dw / sw);
  const scaleY = 1 / (dh / sh);
  for (let y = 0; y < dh; y += 1) {
    const sy = Math.min(Math.floor(y * scaleY), sh - 1);
    for (let x = 0; x < dw; x += 1) {
      const sx = Math.min(Math.floor(x * scaleX), sw - 1);
      for (let c = 0; c < cn; c += 1) out[(y * dw + x) * cn + c] = src[(sy * sw + sx) * cn + c];
    }
  }
  return out;
}

/**
 * Weights that turn `src` samples into `dst` samples along one axis.
 * Box ("area") average: every destination sample covers [d*scale, (d+1)*scale) of the source.
 * When the other axis is being enlarged, OpenCV 5.0 only keeps two taps on a shrinking axis;
 * that is `twoTap`.  Measured against cv2: exact for both-shrink, and within +-1 grey level
 * (about 7 % of pixels, rounding) otherwise.
 */
export function areaWeights(src, dst, twoTap = false) {
  const scale = src / dst;
  const weights = [];
  for (let d = 0; d < dst; d += 1) {
    const a = d * scale;
    const b = (d + 1) * scale;
    let first;
    let values;
    if (twoTap) {
      const c = Math.ceil(a - 1e-9);
      const part = c - a;
      if (part > 1e-3) {
        first = c - 1;
        values = [part / scale, 1 - part / scale];
      } else {
        first = c;
        values = [Math.min(1, 1 / scale), 1 - Math.min(1, 1 / scale)];
      }
      if (first + 1 >= src) {
        values = [values[0] + values[1]];
      }
    } else {
      first = Math.floor(a);
      const last = Math.min(Math.ceil(b), src) - 1;
      values = [];
      for (let s = first; s <= last; s += 1) values.push(Math.max(0, Math.min(b, s + 1) - Math.max(a, s)));
      const total = values.reduce((p, q) => p + q, 0);
      values = values.map((v) => v / total);
    }
    weights.push({ first, values });
  }
  return weights;
}

/**
 * cv2.resize(..., INTER_AREA).  Separable: horizontal pass then vertical pass in floating point,
 * rounded once at the end.
 */
export function resizeArea(src, sw, sh, dw, dh, cn = 1) {
  const shrinkX = sw > dw;
  const shrinkY = sh > dh;
  const mixed = shrinkX !== shrinkY && sw !== dw && sh !== dh;
  const wx = areaWeights(sw, dw, mixed && shrinkX);
  const wy = areaWeights(sh, dh, mixed && shrinkY);
  const middle = new Float64Array(sh * dw * cn);
  for (let y = 0; y < sh; y += 1) {
    for (let x = 0; x < dw; x += 1) {
      const { first, values } = wx[x];
      for (let c = 0; c < cn; c += 1) {
        let sum = 0;
        for (let k = 0; k < values.length; k += 1) sum += values[k] * src[(y * sw + first + k) * cn + c];
        middle[(y * dw + x) * cn + c] = sum;
      }
    }
  }
  const out = new Uint8Array(dw * dh * cn);
  for (let y = 0; y < dh; y += 1) {
    const { first, values } = wy[y];
    for (let x = 0; x < dw * cn; x += 1) {
      let sum = 0;
      for (let k = 0; k < values.length; k += 1) sum += values[k] * middle[(first + k) * dw * cn + x];
      out[y * dw * cn + x] = clip255(Math.floor(sum + 0.5));
    }
  }
  return out;
}

// ---------------------------------------------------------------- polygon fill

/**
 * cv2.fillPoly(mask, [polygon], 255) for integer vertices, LINE_8, restricted to `box`
 * [left, top, right, bottom).  Scanline fill between edge crossings plus an 8-connected
 * outline, like OpenCV (a canvas would anti-alias the edge and give grey pixels).
 */
export function fillPolyMask(polygon, box) {
  const [left, top, right, bottom] = box;
  const width = right - left;
  const height = bottom - top;
  const mask = new Uint8Array(width * height);
  const put = (x, y) => {
    const px = x - left;
    const py = y - top;
    if (px >= 0 && px < width && py >= 0 && py < height) mask[py * width + px] = 255;
  };

  const FIX = 16;
  const HALF = 1 << (FIX - 1);
  const edges = [];
  for (let i = 0; i < polygon.length; i += 1) {
    let [x0, y0] = polygon[i];
    let [x1, y1] = polygon[(i + 1) % polygon.length];
    drawLine(x0, y0, x1, y1, put);
    if (y0 === y1) continue;
    if (y0 > y1) [x0, y0, x1, y1] = [x1, y1, x0, y0];
    edges.push({ y0, y1, x: x0 * 2 ** FIX, dx: Math.trunc(((x1 - x0) * 2 ** FIX) / (y1 - y0)) });
  }
  const yMin = Math.max(top, Math.min(...edges.map((e) => e.y0)));
  const yMax = Math.min(bottom - 1, Math.max(...edges.map((e) => e.y1)));
  for (let y = yMin; y <= yMax; y += 1) {
    const crossings = [];
    for (const e of edges) {
      if (e.y0 <= y && y < e.y1) crossings.push(e.x + e.dx * (y - e.y0));
    }
    crossings.sort((p, q) => p - q);
    for (let k = 0; k + 1 < crossings.length; k += 2) {
      const from = Math.floor((crossings[k] + HALF) / 2 ** FIX);
      const to = Math.floor((crossings[k + 1] + HALF) / 2 ** FIX);
      for (let x = from; x <= to; x += 1) put(x, y);
    }
  }
  return mask;
}

/** 8-connected line between two integer points (Bresenham). */
export function drawLine(x0, y0, x1, y1, put) {
  const dx = Math.abs(x1 - x0);
  const dy = Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1;
  const sy = y0 < y1 ? 1 : -1;
  let err = dx - dy;
  let x = x0;
  let y = y0;
  for (;;) {
    put(x, y);
    if (x === x1 && y === y1) break;
    const twice = 2 * err;
    if (twice > -dy) {
      err -= dy;
      x += sx;
    }
    if (twice < dx) {
      err += dx;
      y += sy;
    }
  }
}
