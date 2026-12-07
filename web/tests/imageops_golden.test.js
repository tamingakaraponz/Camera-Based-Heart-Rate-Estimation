// Layer A: the image operations against what OpenCV produced for the same pixels.
// Run:  node --test web/tests/imageops_golden.test.js   (skips without the golden files)
import assert from "node:assert/strict";
import { test } from "node:test";

import { bgrToGray, bgrToSV, bgrToYCrCb, fillPolyMask, laplacian3, resizeArea, resizeNearest } from "../js/imageops.js";
import { compare, decode, hasGolden, loadJson } from "./golden_util.js";

const ready = hasGolden("skin_a.json", "roi.json");
const options = { skip: ready ? false : "golden files not generated (python ippg/web_tools/web_skin_golden.py)" };
const NAMES = ["forehead", "left_cheek", "right_cheek"];

function detailRows() {
  const a = loadJson("skin_a.json");
  const rows = [];
  for (const frame of a.frames) {
    if (!frame.details) continue;
    for (const name of NAMES) rows.push({ frame, name, input: frame.inputs[name], detail: frame.details[name], size: a.settings.work_size[name] });
  }
  return rows;
}

test("colour conversions and Laplacian are exact on OpenCV's own work-size image", options, () => {
  let checked = 0;
  for (const { frame, name, detail } of detailRows()) {
    const [w, h] = detail.small_size;
    const small = decode(detail.small_bgr);
    const n = w * h;
    const label = `frame ${frame.index} ${name}`;
    const gray = bgrToGray(small, n);
    assert.equal(compare(gray, decode(detail.gray)).different, 0, `${label} gray`);
    const { cr, cb } = bgrToYCrCb(small, n);
    const ycrcb = decode(detail.ycrcb);
    const crRef = new Uint8Array(n);
    const cbRef = new Uint8Array(n);
    for (let i = 0; i < n; i += 1) {
      crRef[i] = ycrcb[3 * i + 1];
      cbRef[i] = ycrcb[3 * i + 2];
    }
    assert.equal(compare(cr, crRef).different, 0, `${label} Cr`);
    assert.equal(compare(cb, cbRef).different, 0, `${label} Cb`);
    const { s, v } = bgrToSV(small, n);
    const hsv = decode(detail.hsv);
    const sRef = new Uint8Array(n);
    const vRef = new Uint8Array(n);
    for (let i = 0; i < n; i += 1) {
      sRef[i] = hsv[3 * i + 1];
      vRef[i] = hsv[3 * i + 2];
    }
    assert.equal(compare(s, sRef).different, 0, `${label} S`);
    assert.equal(compare(v, vRef).different, 0, `${label} V`);
    assert.equal(compare(laplacian3(gray, w, h), decode(detail.laplacian, Int16Array)).different, 0, `${label} Laplacian`);
    checked += 1;
  }
  assert.ok(checked >= 30);
});

test("nearest-neighbour resize of the geometry mask is exact", options, () => {
  for (const { frame, name, input, detail, size } of detailRows()) {
    const geometry = decode(input.geometry);
    const out = resizeNearest(geometry, input.width, input.height, size[0], size[1], 1);
    assert.equal(compare(out, decode(detail.small_geometry)).different, 0, `frame ${frame.index} ${name}`);
  }
});

test("area resize: close to OpenCV (reports mismatch rate and worst error)", options, () => {
  const per = { exact: [], mixed: [] };
  for (const { name, input, detail, size } of detailRows()) {
    const out = resizeArea(decode(input.bgr), input.width, input.height, size[0], size[1], 3);
    const stats = compare(out, decode(detail.small_bgr));
    assert.ok(stats.worst <= 1, `${name} worst error ${stats.worst}`);
    const bothShrink = input.width >= size[0] && input.height >= size[1];
    (bothShrink ? per.exact : per.mixed).push(stats.different / stats.total);
  }
  const mean = (a) => (a.length ? (100 * a.reduce((p, q) => p + q, 0)) / a.length : 0);
  console.log(`  area resize mismatch: both-shrink ${mean(per.exact).toFixed(2)} % (n=${per.exact.length}), other ${mean(per.mixed).toFixed(2)} % (n=${per.mixed.length})`);
  assert.ok(mean(per.mixed) < 15);
});

test("polygon fill: close to OpenCV's geometry mask (reports mismatch)", options, () => {
  const a = loadJson("skin_a.json");
  const roi = loadJson("roi.json").frames;
  let wrong = 0;
  let total = 0;
  let sizeMismatch = 0;
  let frames = 0;
  for (const frame of a.frames.filter((f, i) => i % 5 === 0)) {
    const polygons = roi[frame.index - 1];
    for (const name of NAMES) {
      const input = frame.inputs[name];
      const box = input.box;
      const mine = fillPolyMask(polygons[name], box);
      const ref = decode(input.geometry);
      if (mine.length !== ref.length) {
        sizeMismatch += 1;
        continue;
      }
      const stats = compare(mine, ref);
      wrong += stats.different;
      total += stats.total;
    }
    frames += 1;
  }
  console.log(`  polygon fill: ${frames} frames, ${(100 * wrong / total).toFixed(3)} % of region pixels differ, size mismatches ${sizeMismatch}`);
  assert.equal(sizeMismatch, 0);
  assert.ok(wrong / total < 0.005, "more than 0.5 % of pixels differ");
});
