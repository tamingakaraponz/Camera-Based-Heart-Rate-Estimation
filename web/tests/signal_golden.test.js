// Step 4 check: per-frame mean RGB from Python (frames.csv, 30 s+ of Subject 5) goes through the
// JavaScript estimator; every reading and three windows of intermediate arrays must match Python's
// web-settings run (30 FPS, no DWT).  Run:  node --test web/tests/signal_golden.test.js
import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";

import { LiveEstimator } from "../js/estimator.js";
import { goldenPath, hasGolden, loadJson } from "./golden_util.js";

const ready = hasGolden("frames.csv", "readings.csv", "windows.json");
const options = { skip: ready ? false : "golden files not generated (python ippg/web_reference.py)" };

const rows = (name) => fs.readFileSync(goldenPath(name), "utf8").trim().split(/\r?\n/).slice(1).map((line) => line.split(","));
const maxAbs = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

function runEstimator() {
  const estimator = new LiveEstimator({ windowSeconds: 10, padFactor: 1 }) // golden files hold the coarse (pre-B1) answer;
  const readings = [];
  for (const [t, , r, g, b] of rows("frames.csv")) {
    const reading = estimator.push(Number(t), r === "" ? null : [Number(r), Number(g), Number(b)]);
    if (reading) readings.push(reading);
  }
  return readings;
}

test("every 1 s reading matches Python: status, BPM, self-SNR, quality", options, () => {
  const python = rows("readings.csv");
  const js = runEstimator();
  assert.equal(js.length, python.length);
  let bpmWorst = 0;
  let snrWorst = 0;
  let estimated = 0;
  js.forEach((reading, i) => {
    const [t, status, reason, bpm, snr, quality] = python[i];
    assert.ok(Math.abs(reading.timeS - Number(t)) < 1e-9, `time ${i}`);
    assert.equal(reading.status, status, `status at ${t}`);
    assert.equal(reading.quality, quality, `quality at ${t}`);
    if (reason) assert.equal(reading.reason, reason);
    if (status === "estimated") {
      estimated += 1;
      bpmWorst = Math.max(bpmWorst, Math.abs(reading.bpm - Number(bpm)));
      snrWorst = Math.max(snrWorst, Math.abs(reading.snrDb - Number(snr)));
    }
  });
  console.log(`  ${js.length} readings, ${estimated} estimated: worst BPM difference ${bpmWorst.toExponential(2)}, worst SNR difference ${snrWorst.toExponential(2)} dB`);
  assert.ok(estimated >= 30);
  assert.ok(bpmWorst < 1e-6, `BPM differs by ${bpmWorst}`);
  assert.ok(snrWorst < 1e-6, `SNR differs by ${snrWorst}`);
});

test("intermediate arrays of three windows match Python (resample, POS, band-pass, spectrum)", options, () => {
  const js = runEstimator();
  const report = [];
  for (const w of loadJson("windows.json")) {
    const reading = js.find((r) => Math.abs(r.timeS - w.time_s) < 1e-9);
    assert.ok(reading && reading.status === "estimated", `no estimated reading at ${w.time_s}`);
    const s = reading.stages;
    assert.equal(s.grid.length, w.grid_time_s.length);
    const rgbWorst = Math.max(...s.resampledRgb.map((row, i) => maxAbs(row, w.resampled_rgb[i])));
    const posWorst = maxAbs(s.pos, w.pos);
    const filteredWorst = maxAbs(s.filtered, w.filtered);
    const powerRelative = maxAbs(s.power, w.power) / Math.max(...w.power);
    assert.equal(s.frequencies.length, w.frequencies_hz.length);
    report.push(`t=${w.time_s.toFixed(1)}: rgb ${rgbWorst.toExponential(1)}, pos ${posWorst.toExponential(1)}, filtered ${filteredWorst.toExponential(1)}, power(rel) ${powerRelative.toExponential(1)}`);
    assert.ok(rgbWorst < 1e-9 && posWorst < 1e-9, report.at(-1));
    // The band-pass has poles close to the unit circle, so 1e-14 input differences show as ~1e-8 on its output.
    assert.ok(filteredWorst < 1e-6 && powerRelative < 1e-6, report.at(-1));
  }
  console.log(`  ${report.join("\n  ")}`);
});
