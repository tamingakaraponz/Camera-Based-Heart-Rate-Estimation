// Layer A (whole skin step): the same region pixels go through Python and JavaScript.
// Run:  node --test web/tests/skin_golden.test.js   (skips without the golden files)
import assert from "node:assert/strict";
import { test } from "node:test";

import { ChromaHairSkinDetector, REGION_NAMES, meanSkinRgb } from "../js/skin.js";
import { compare, decode, hasGolden, loadJson } from "./golden_util.js";

const ready = hasGolden("skin_a.json");
const options = { skip: ready ? false : "golden files not generated (python ippg/web_tools/web_skin_golden.py)" };

function regionFromInput(input) {
  return { bgr: decode(input.bgr), geometry: decode(input.geometry), width: input.width, height: input.height };
}

test("calibration finds the same cheek colour as Python, then masks and mean RGB agree", options, () => {
  const a = loadJson("skin_a.json");
  const detector = new ChromaHairSkinDetector();
  const stats = { frames: 0, maskPixels: 0, maskDifferent: 0, rgbWorst: 0, countWorst: 0, countRelative: 0, invalidMismatch: 0 };
  let referenceAt = null;

  for (const frame of a.frames) {
    const regions = Object.fromEntries(REGION_NAMES.map((name) => [name, regionFromInput(frame.inputs[name])]));
    const wasReady = detector.ready;
    detector.calibrate(regions, frame.time_s);
    if (detector.ready && referenceAt === null) referenceAt = frame.index;
    if (!frame.details || !frame.detail_ready || !wasReady && !detector.ready) continue;

    for (const name of REGION_NAMES) {
      const ref = frame.details[name];
      const region = regions[name];
      const mask = detector.createMask(region, name);
      const cmp = compare(mask, decode(ref.mask));
      stats.maskPixels += cmp.total;
      stats.maskDifferent += cmp.different;
      let mine = null;
      try {
        mine = meanSkinRgb(region, name, detector);
      } catch {
        mine = null;
      }
      if ((mine === null) !== !ref.valid) stats.invalidMismatch += 1;
      if (mine && ref.valid) {
        stats.rgbWorst = Math.max(stats.rgbWorst, ...mine.rgb.map((v, i) => Math.abs(v - ref.rgb[i])));
        stats.countRelative = Math.max(stats.countRelative, Math.abs(mine.count - ref.count) / ref.count);
      }
    }
    stats.frames += 1;
  }

  console.log(`  reference JS ${JSON.stringify(detector.reference)} vs Python ${JSON.stringify(a.reference)}; ready at frame ${referenceAt} (Python ${a.ready_at_index})`);
  console.log(`  ${stats.frames} detail frames: mask pixels differing ${(100 * stats.maskDifferent / stats.maskPixels).toFixed(3)} %, worst mean-RGB error ${stats.rgbWorst.toFixed(3)}, worst pixel-count error ${(100 * stats.countRelative).toFixed(2)} %`);
  assert.equal(referenceAt, a.ready_at_index);
  assert.deepEqual(detector.reference, a.reference);
  assert.equal(stats.invalidMismatch, 0);
  assert.ok(stats.frames >= 9);
  assert.ok(stats.maskDifferent / stats.maskPixels < 0.01, "more than 1 % of mask pixels differ");
  assert.ok(stats.rgbWorst < 0.5, `worst mean RGB error ${stats.rgbWorst}`);
});
