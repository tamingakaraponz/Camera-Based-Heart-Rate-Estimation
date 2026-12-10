// Replay the per-frame streams written by ippg/experiments/b1_live_check.py through the browser
// LiveEstimator (B1 pad 8, EMA 0.6) and save every reading, plus the median time per update.
//   node ippg/web_tools/b1_parity.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { LiveEstimator } from "../../web/js/estimator.js";

const OUT = new URL("../../outputs/b1_live/", import.meta.url);
const median = (x) => { const s = [...x].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };
for (const windowSeconds of [10, 8]) {
  for (const padFactor of [1, 8]) {
    const times = [];
    for (const n of [5, 8, 12, 13, 14, 15]) {
      const frames = JSON.parse(readFileSync(new URL(`frames_s${n}.json`, OUT), "utf8"));
      const estimator = new LiveEstimator({ windowSeconds, padFactor });
      const readings = [];
      for (const [t, rgb] of frames) {
        const start = performance.now();
        const r = estimator.push(t, rgb);
        if (r) {
          times.push(performance.now() - start);
          readings.push({ timeS: r.timeS, status: r.status, bpm: r.bpm, displayBpm: r.displayBpm });
        }
      }
      if (padFactor === 8) writeFileSync(new URL(`js_s${n}_w${windowSeconds}.json`, OUT), JSON.stringify(readings));
    }
    console.log(`JS w${windowSeconds} pad${padFactor}: median update ${median(times).toFixed(2)} ms`);
  }
}
