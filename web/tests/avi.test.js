import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import { AviError, AviReader } from "../js/avi.js";
import { GOLDEN_DIR } from "./golden_util.js";

const u32 = (n) => Uint8Array.of(n & 255, (n >> 8) & 255, (n >> 16) & 255, (n >>> 24) & 255);
const i32 = u32;
const u16 = (n) => Uint8Array.of(n & 255, (n >> 8) & 255);
const tag = (s) => Uint8Array.from(s, (c) => c.charCodeAt(0));
const cat = (...parts) => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
};
const chunk = (name, data) => cat(tag(name), u32(data.length), data, data.length & 1 ? Uint8Array.of(0) : new Uint8Array(0));
const list = (kind, ...parts) => chunk("LIST", cat(tag(kind), ...parts));

/** A tiny AVI: `frames` are arrays of rows (top row first) of [r,g,b]; stored like a real file. */
function makeAvi(frames, { width, height, topDown = false, compression = 0, handler = "DIB ", chunkName = "00db" }) {
  const stride = Math.ceil((width * 3) / 4) * 4;
  const strh = cat(tag("vids"), tag(handler), new Uint8Array(8), u32(0), u32(1000000), u32(30000000), new Uint8Array(24));
  const strf = cat(u32(40), i32(width), i32(topDown ? -height : height), u16(1), u16(24), u32(compression), new Uint8Array(20));
  const hdrl = list("hdrl", chunk("avih", cat(u32(33333), new Uint8Array(52))), list("strl", chunk("strh", strh), chunk("strf", strf)));
  const pictures = frames.map((rows) => {
    const bytes = new Uint8Array(stride * height);
    for (let y = 0; y < height; y += 1) {
      const row = topDown ? y : height - 1 - y;
      for (let x = 0; x < width; x += 1) bytes.set([rows[y][x][2], rows[y][x][1], rows[y][x][0]], row * stride + x * 3);
    }
    return chunk(chunkName, bytes);
  });
  const body = cat(tag("AVI "), hdrl, list("movi", ...pictures), chunk("JUNK", new Uint8Array(6)));
  return new Blob([cat(tag("RIFF"), u32(body.length), body)]);
}

const picture = (seed) => Array.from({ length: 2 }, (_, y) => Array.from({ length: 3 }, (_, x) => [seed + x, 50 + y, 200 - x]));

for (const topDown of [false, true]) {
  test(`reads rows in the right order and swaps B/R (top-down: ${topDown})`, async () => {
    const frames = [picture(10), picture(20)];
    const reader = await AviReader.open(makeAvi(frames, { width: 3, height: 2, topDown }));
    assert.equal(reader.frameCount, 2);
    assert.equal(reader.width, 3);
    assert.equal(reader.height, 2);
    assert.ok(Math.abs(reader.fps - 30) < 1e-9);
    for (let k = 0; k < 2; k += 1) {
      const rgba = await reader.readRgba(k);
      const expected = frames[k].flatMap((row) => row.flatMap(([r, g, b]) => [r, g, b, 255]));
      assert.deepEqual(Array.from(rgba), expected);
    }
  });
}

test("compressed AVI is refused with a clear error", async () => {
  const blob = makeAvi([picture(1)], { width: 3, height: 2, compression: 0x47504a4d, handler: "MJPG", chunkName: "00dc" });
  await assert.rejects(() => AviReader.open(blob), AviError);
});

test("a non-AVI file is refused", async () => {
  await assert.rejects(() => AviReader.open(new Blob([new Uint8Array(64)])), AviError);
});

// Against OpenCV on the real dataset file (git-ignored golden; skipped when absent).
const goldenFile = path.join(GOLDEN_DIR, "..", "avi_check.json");
test("the real 1.4 GB dataset AVI matches OpenCV frame by frame", { skip: !fs.existsSync(goldenFile) }, async () => {
  const golden = JSON.parse(fs.readFileSync(goldenFile, "utf8"));
  const reader = await AviReader.open(await fs.openAsBlob(golden.path));
  assert.equal(reader.frameCount, golden.frameCount);
  assert.equal(reader.width, golden.width);
  assert.equal(reader.height, golden.height);
  assert.ok(Math.abs(reader.fps - golden.fps) < 1e-4, `fps ${reader.fps} vs ${golden.fps}`);
  for (const [index, expected] of Object.entries(golden.frames)) {
    const rgba = await reader.readRgba(Number(index));
    let sum = 0;
    let weighted = 0;
    let k = 0;
    for (let i = 0; i < rgba.length; i += 4) {
      for (let c = 0; c < 3; c += 1) {
        sum += rgba[i + c];
        weighted += rgba[i + c] * ((k % 251) + 1);
        k += 1;
      }
    }
    assert.equal(sum, expected.sum, `sum of frame ${index}`);
    assert.equal(weighted, expected.weighted, `weighted sum of frame ${index}`);
    const p = (100 * golden.width + 200) * 4;
    assert.deepEqual([rgba[p], rgba[p + 1], rgba[p + 2]], expected.pixel);
  }
});
