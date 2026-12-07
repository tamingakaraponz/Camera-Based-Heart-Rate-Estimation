// Whole skin step, every frame, without the browser's video decoder or MediaPipe:
// Python's own pixels (cropped regions from skin_a.json) and Python's landmark polygons (roi.json)
// are rebuilt into a full RGBA frame and pushed through the JavaScript path used by the page
// (cropRegion -> calibration -> mask -> mean RGB).  Result goes to node_skin_result.json, which
// `python ippg/web_tools/web_skin_compare.py` then takes down to the pulse.
// Run:  node --test web/tests/skin_stream.test.js   (skips without the golden files)
import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";

import { ChromaHairSkinDetector, REGION_NAMES, cropRegion, measureSkin } from "../js/skin.js";
import { decode, goldenPath, hasGolden, loadJson } from "./golden_util.js";

const ready = hasGolden("skin_a.json", "skin_b.json", "roi.json");
const options = { skip: ready ? false : "golden files not generated (python ippg/web_tools/web_skin_golden.py)" };

test("JS skin stream follows Python frame by frame", options, () => {
  const a = loadJson("skin_a.json");
  const b = loadJson("skin_b.json");
  const roi = loadJson("roi.json").frames;
  const width = 640;
  const height = 480;
  const rgba = new Uint8Array(width * height * 4).fill(255);
  const detector = new ChromaHairSkinDetector();
  const byIndex = new Map(a.frames.map((f) => [f.index, f]));
  const frames = [];

  for (const ref of b.frames) {
    const entry = byIndex.get(ref.index);
    const polygons = roi[ref.index - 1];
    if (!entry || !polygons) {
      frames.push({ index: ref.index, time_s: ref.time_s, status: "face_missing", rgb: null });
      continue;
    }
    for (const name of REGION_NAMES) {
      const input = entry.inputs[name];
      const bgr = decode(input.bgr);
      const [left, top] = input.box;
      for (let y = 0; y < input.height; y += 1) {
        for (let x = 0; x < input.width; x += 1) {
          const from = (y * input.width + x) * 3;
          const to = ((top + y) * width + left + x) * 4;
          rgba[to] = bgr[from + 2];
          rgba[to + 1] = bgr[from + 1];
          rgba[to + 2] = bgr[from];
        }
      }
    }
    const regions = Object.fromEntries(REGION_NAMES.map((name) => [name, cropRegion(rgba, width, height, polygons[name])]));
    const result = measureSkin(regions, detector, ref.time_s);
    frames.push({ index: ref.index, time_s: ref.time_s, status: result.status, rgb: result.rgb, counts: result.parts?.map((p) => p.count) ?? null });
  }
  fs.writeFileSync(goldenPath("node_skin_result.json"), JSON.stringify({ reference: detector.reference, frames }));

  const statusDiffers = frames.filter((f, i) => f.status !== b.frames[i].status).length;
  let worst = 0;
  const diffs = [];
  frames.forEach((f, i) => {
    const ref = b.frames[i];
    if (f.rgb && ref.rgb) {
      const d = Math.max(...f.rgb.map((v, c) => Math.abs(v - ref.rgb[c])));
      diffs.push(d);
      worst = Math.max(worst, d);
    }
  });
  diffs.sort((p, q) => p - q);
  const median = diffs[Math.floor(diffs.length / 2)];
  console.log(`  ${frames.length} frames; status differs ${statusDiffers}; RGB diff median ${median.toFixed(3)}, p95 ${diffs[Math.floor(0.95 * diffs.length)].toFixed(3)}, worst ${worst.toFixed(3)}; reference ${JSON.stringify(detector.reference)} (Python ${JSON.stringify(b.reference)})`);
  assert.deepEqual(detector.reference, b.reference);
  assert.ok(statusDiffers / frames.length <= 0.01);
  assert.ok(median <= 0.5, `median RGB difference ${median}`);
});
