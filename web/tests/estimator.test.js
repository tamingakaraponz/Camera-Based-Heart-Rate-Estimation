// Synthetic checks of the estimator that need no golden files.  Run: node --test web/tests/estimator.test.js
import assert from "node:assert/strict";
import { test } from "node:test";

import { LiveEstimator } from "../js/estimator.js";
import { qualityLevel, selfSnrDb } from "../js/signal.js";

function synthetic(bpm, seconds, fps = 30, noise = 0) {
  let seed = 1;
  const rand = () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296 - 0.5) * 2;
  const frames = [];
  for (let i = 1; i < seconds * fps; i += 1) {
    const t = i / fps;
    const pulse = Math.sin((2 * Math.PI * bpm / 60) * t);
    const k = [0.33, 0.77, 0.53];
    frames.push([t, [180, 120, 100].map((base, c) => base * (1 + 0.004 * pulse * k[c]) + noise * rand())]);
  }
  return frames;
}

function run(frames, estimator = new LiveEstimator({ windowSeconds: 10 })) {
  return frames.map(([t, rgb]) => estimator.push(t, rgb)).filter(Boolean);
}

test("finds 72 BPM after a full window, one reading per second", () => {
  const readings = run(synthetic(72, 15, 30, 0.05));
  assert.ok(readings.every((r) => r.status !== "estimated" || r.timeS > 9.5));
  const good = readings.filter((r) => r.status === "estimated");
  assert.ok(good.length >= 4);
  for (const r of good) {
    assert.ok(Math.abs(r.bpm - 72) <= 6, `bpm ${r.bpm}`);
    assert.ok(r.snrDb > 0);
    assert.ok(r.pulse.length > 250);
  }
  const gaps = readings.slice(1).map((r, i) => r.timeS - readings[i].timeS);
  assert.ok(gaps.every((g) => Math.abs(g - 1) < 1 / 30 + 1e-9));
});

test("a camera running at 25 FPS is resampled to 30", () => {
  const good = run(synthetic(90, 15, 25, 0.05)).filter((r) => r.status === "estimated");
  assert.ok(good.length >= 4);
  assert.ok(Math.abs(good.at(-1).bpm - 90) <= 6);
  const g = good.at(-1).stages.grid; // uniform 1/30 s steps whatever the camera did
  assert.ok(g.length >= 298 && g.length <= 301);
  assert.ok(Math.abs(g[1] - g[0] - 1 / 30) < 1e-12);
});

test("frames without a face give no estimate; a gap longer than 0.5 s is reported", () => {
  const none = run(synthetic(72, 14).map(([t]) => [t, null]));
  assert.ok(none.every((r) => r.status !== "estimated"));
  const frames = synthetic(72, 16).filter(([t]) => t < 12 || t > 12.8);
  const readings = run(frames);
  const gapped = readings.find((r) => r.timeS > 13 && r.timeS < 15);
  assert.equal(gapped.status, "unavailable");
  assert.equal(gapped.reason, "input_gap");
});

test("time must increase; reset clears the history", () => {
  const estimator = new LiveEstimator();
  estimator.push(1, [1, 1, 1]);
  assert.throws(() => estimator.push(1, [1, 1, 1]));
  estimator.reset();
  estimator.push(0.5, [1, 1, 1]);
  assert.equal(estimator.items.length, 1);
});

test("self-SNR and quality light follow the thresholds", () => {
  const f = Float64Array.from({ length: 501 }, (_, i) => i * 0.01);
  const clean = f.map((_, i) => (Math.abs(f[i] - 1.2) < 1e-9 ? 1 : 1e-4));
  const [snr, peak] = selfSnrDb(f, clean);
  assert.ok(snr > 10 && Math.abs(peak - 1.2) < 1e-9);
  assert.ok(selfSnrDb(f, new Float64Array(501).fill(1))[0] < -5);
  assert.ok(Number.isNaN(selfSnrDb(f, new Float64Array(501))[0]));
  assert.deepEqual([5, 0, -1, -2, -2.1, NaN, null, Infinity].map(qualityLevel), ["good", "good", "fair", "fair", "poor", "unknown", "unknown", "good"]);
});

function estimatedReadings(options, bpm = 75) {
  const estimator = new LiveEstimator({ windowSeconds: 10, ...options });
  return synthetic(bpm, 13, 30, 0.02).map(([t, rgb]) => estimator.push(t, rgb)).filter((r) => r && r.status === "estimated");
}

test("B1 zero-padding moves the reading toward the true rate, within one coarse bin", () => {
  const coarse = estimatedReadings({ padFactor: 1 }).at(-1);
  const fine = estimatedReadings({ padFactor: 8 }).at(-1);
  assert.ok(Math.abs(fine.bpm - 75) < Math.abs(coarse.bpm - 75));
  assert.ok(Math.abs(fine.bpm - coarse.bpm) <= 6 + 1e-9);
  assert.equal(coarse.bpm, coarse.stages.coarseBpm);
  assert.equal(fine.stages.coarseBpm, coarse.bpm);
});

test("displayed BPM is an EMA (0.6 new + 0.4 previous) and resets when estimates stop", () => {
  const readings = estimatedReadings({ displayAlpha: 0.6 });
  let shown = readings[0].bpm;
  assert.equal(readings[0].displayBpm, shown);
  for (const r of readings.slice(1)) {
    shown = 0.6 * r.bpm + 0.4 * shown;
    assert.ok(Math.abs(r.displayBpm - shown) < 1e-12);
  }
});

test("poor readings are hidden: bpm kept, displayBpm null, EMA not fed", () => {
  const noisy = (hidePoor) => {
    // white noise of +-3 levels per frame would also count as movement; this test is about poor SNR only
    const estimator = new LiveEstimator({ windowSeconds: 8, hidePoor, motion: false });
    return synthetic(75, 14, 30, 3).map(([t, rgb]) => estimator.push(t, rgb)).filter((r) => r && r.status === "estimated");
  };
  const hidden = noisy(true);
  const poor = hidden.filter((r) => r.quality === "poor");
  assert.ok(poor.length > 0);
  for (const r of hidden) assert.equal(r.hidden, r.quality === "poor");
  for (const r of poor) {
    assert.equal(r.displayBpm, null);
    assert.ok(Number.isFinite(r.bpm));
  }
  assert.ok(noisy(false).every((r) => !r.hidden && Number.isFinite(r.displayBpm)));
});

test("clean signal is never hidden", () => {
  assert.ok(estimatedReadings({}).every((r) => !r.hidden && r.displayBpm !== null));
});

test("skin brightness and the low-light hint", async () => {
  const { skinLuma, LOW_LIGHT_LUMA } = await import("../js/estimator.js");
  assert.ok(Math.abs(skinLuma([[100, 100, 100], [200, 200, 200]]) - 150) < 1e-9);
  assert.ok(Number.isNaN(skinLuma([])));
  const bright = estimatedReadings({}).at(-1); // base colour 180/120/100 -> luma about 136
  assert.ok(Math.abs(bright.skinLuma - (0.299 * 180 + 0.587 * 120 + 0.114 * 100)) < 0.5);
  assert.equal(bright.lowLight, false);
  const estimator = new LiveEstimator({ windowSeconds: 10 });
  const dark = synthetic(75, 13, 30, 0.02).map(([t, rgb]) => estimator.push(t, rgb.map((v) => v * 0.3)))
    .filter((r) => r && r.status === "estimated");
  assert.ok(dark.length > 0 && dark.every((r) => r.lowLight && r.skinLuma < LOW_LIGHT_LUMA));
});

test("movement: a colour step cuts the window, says motion, and the number comes back after ~4.5 s", () => {
  const estimator = new LiveEstimator({ windowSeconds: 8 });
  const stepAt = 15;
  const readings = synthetic(75, 30).map(([t, rgb]) => {
    const moved = t >= stepAt ? rgb.map((v, c) => v * [1.1, 1.05, 0.95][c]) : rgb; // new pose / light
    const count = t >= stepAt ? 12000 : 10000;
    return estimator.push(t, moved, count);
  }).filter(Boolean);
  const before = readings.filter((r) => r.timeS < stepAt);
  const after = readings.filter((r) => r.timeS >= stepAt);
  assert.ok(before.every((r) => r.status !== "estimated" || (!r.moving && !r.motionCut)));
  assert.ok(after[0].moving && after[0].reason === "motion" && after[0].displayBpm === null);
  const back = after.find((r) => r.status === "estimated" && !r.hidden);
  assert.ok(back, "number comes back");
  const delay = back.timeS - stepAt;
  assert.ok(delay >= 4.5 - 1e-6 && delay < 6.5, `back after ${delay} s`);
  assert.ok(back.motionCut && Math.abs(back.bpm - 75) < 3, `bpm ${back.bpm}`);
  // once the step leaves the 8 s window, the full window is used again
  assert.ok(!readings.at(-1).motionCut && Math.abs(readings.at(-1).bpm - 75) < 2);
});

test("movement detection off: same readings as before (no motion fields set)", () => {
  const run = (motion) => {
    const estimator = new LiveEstimator({ windowSeconds: 8, motion });
    return synthetic(75, 20).map(([t, rgb]) => estimator.push(t, t >= 12 ? rgb.map((v) => v * 1.08) : rgb, 10000)).filter(Boolean);
  };
  const off = run(false);
  assert.ok(off.every((r) => !r.moving && !r.motionCut));
  assert.ok(run(true).some((r) => r.reason === "motion"));
});

test("steady skin-pixel count and clean colour never count as movement", () => {
  const estimator = new LiveEstimator({ windowSeconds: 8 });
  const readings = synthetic(75, 20, 30, 0.2).map(([t, rgb], i) => estimator.push(t, rgb, 10000 + (i % 7) * 50)).filter(Boolean);
  assert.ok(readings.every((r) => !r.moving && !r.motionCut));
});
