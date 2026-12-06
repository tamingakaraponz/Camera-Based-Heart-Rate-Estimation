// Synthetic checks that need no golden files (a noise-image fixture from cv2 is committed).
// Run:  node --test web/tests/imageops.test.js
import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";

import { bgrToGray, bgrToYCrCb, fillPolyMask, laplacian3, resizeArea, resizeNearest } from "../js/imageops.js";
import { histogramMedian } from "../js/skin.js";

const fixture = JSON.parse(fs.readFileSync(new URL("./fixtures/resize_area.json", import.meta.url), "utf8"));
const bytes = (b64) => new Uint8Array(Buffer.from(b64, "base64"));

test("area resize matches cv2: exact when both sides shrink, within 1 grey level otherwise", () => {
  for (const c of fixture.cases) {
    const out = resizeArea(bytes(c.src), c.sw, c.sh, c.dw, c.dh, 3);
    const ref = bytes(c.out);
    let different = 0;
    let worst = 0;
    ref.forEach((v, i) => {
      const d = Math.abs(v - out[i]);
      if (d) different += 1;
      worst = Math.max(worst, d);
    });
    const bothShrink = c.sw > c.dw && c.sh > c.dh;
    const label = `${c.sw}x${c.sh}->${c.dw}x${c.dh}`;
    assert.ok(worst <= 1, `${label} worst ${worst}`);
    if (bothShrink) assert.equal(different, 0, `${label} should be exact (${different} differ)`);
    else assert.ok(different / ref.length < 0.15, `${label} ${different} differ`);
  }
});

test("Laplacian uses OpenCV's diagonal kernel and mirrors the border", () => {
  const gray = new Uint8Array(25);
  gray[12] = 10;
  const lap = laplacian3(gray, 5, 5);
  assert.deepEqual(Array.from([lap[6], lap[7], lap[8], lap[11], lap[12], lap[13], lap[16], lap[17], lap[18]]), [20, 0, 20, 0, -80, 0, 20, 0, 20]);
  assert.ok(laplacian3(new Uint8Array(9).fill(50), 3, 3).every((v) => v === 0));
});

test("fixed-point colour: white, black and a skin tone", () => {
  const bgr = Uint8Array.from([255, 255, 255, 0, 0, 0, 100, 120, 180]);
  assert.deepEqual(Array.from(bgrToGray(bgr, 3)), [255, 0, 136]);
  const { y, cr, cb } = bgrToYCrCb(bgr, 3);
  assert.deepEqual([y[0], cr[0], cb[0]], [255, 128, 128]);
  assert.deepEqual([y[1], cr[1], cb[1]], [0, 128, 128]);
  assert.deepEqual([y[2], cr[2], cb[2]], [136, 159, 108]); // values from cv2.cvtColor
});

test("nearest resize picks floor(dst * scale)", () => {
  const src = Uint8Array.from([0, 1, 2, 3]);
  assert.deepEqual(Array.from(resizeNearest(src, 4, 1, 2, 1)), [0, 2]);
  assert.deepEqual(Array.from(resizeNearest(src, 4, 1, 8, 1)), [0, 0, 1, 1, 2, 2, 3, 3]);
});

test("polygon fill: square includes its outline, triangle is filled", () => {
  const square = fillPolyMask([[1, 1], [4, 1], [4, 4], [1, 4]], [0, 0, 6, 6]);
  assert.equal(square.filter((v) => v).length, 16);
  assert.equal(square[0], 0);
  const triangle = fillPolyMask([[0, 0], [8, 0], [0, 8]], [0, 0, 9, 9]);
  assert.equal(triangle[1 * 9 + 1], 255);
  assert.equal(triangle[7 * 9 + 7], 0);
});

test("histogram median equals the usual median (odd and even counts)", () => {
  const h = new Uint32Array(256);
  [3, 3, 7, 10].forEach((v) => (h[v] += 1));
  assert.equal(histogramMedian(h, 4), 5);
  h[200] += 1;
  assert.equal(histogramMedian(h, 5), 7);
});
