// Run with:  node --test web/tests/
import assert from "node:assert/strict";
import { test } from "node:test";

import { LandmarkSmoother, ROI_LANDMARKS, polygonBox, rint, roiPolygons, toPixelPoints } from "../js/roi.js";

test("rint rounds half to even like numpy", () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, -1.5, 2.4, 2.6].map(rint), [0, 2, 2, 0, -2, 2, 3]);
});

test("landmark indices match the Python lists", () => {
  assert.equal(ROI_LANDMARKS.forehead.length, 21);
  assert.equal(ROI_LANDMARKS.left_cheek.length, 10);
  assert.equal(ROI_LANDMARKS.right_cheek.length, 10);
  assert.equal(ROI_LANDMARKS.forehead[5], 10);
  assert.equal(ROI_LANDMARKS.right_cheek[9], 425);
});

test("pixel points are clipped to the frame", () => {
  const points = toPixelPoints([{ x: -0.1, y: 0.5 }, { x: 1.2, y: 1.0 }], 640, 480);
  assert.deepEqual(Array.from(points), [0, 240, 639, 479]);
});

test("smoother: first frame copied, then EMA with alpha 0.35, reset forgets", () => {
  const smoother = new LandmarkSmoother(0.35);
  assert.deepEqual(Array.from(smoother.update([10, 20])), [10, 20]);
  const second = Array.from(smoother.update([20, 40]));
  assert.ok(Math.abs(second[0] - 13.5) < 1e-12 && Math.abs(second[1] - 27) < 1e-12);
  smoother.reset();
  assert.deepEqual(Array.from(smoother.update([1, 2])), [1, 2]);
});

test("polygons pick the right landmarks and the box is half-open", () => {
  const points = new Float64Array(478 * 2);
  for (let i = 0; i < 478; i += 1) {
    points[2 * i] = i + 0.5; // 10.5 -> 10 (even), 21.5 -> 22
    points[2 * i + 1] = 2 * i;
  }
  const polygons = roiPolygons(points);
  assert.deepEqual(polygons.forehead[0], [22, 42]);
  assert.deepEqual(polygons.forehead[5], [10, 20]);
  assert.deepEqual(polygonBox(polygons.left_cheek), [50, 100, 209, 415]);
});
