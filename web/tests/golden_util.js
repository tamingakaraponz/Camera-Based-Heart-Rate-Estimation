// Loading the Python golden files (outputs/web_prep/golden/...). They hold participants' faces,
// so they live outside web/ and are not in git; tests that need them skip when absent.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
export const GOLDEN_DIR = path.resolve(here, "../../outputs/web_prep/golden/subject5");

export function goldenPath(name) {
  return path.join(GOLDEN_DIR, name);
}

export function hasGolden(...names) {
  return names.every((name) => fs.existsSync(goldenPath(name)));
}

export function loadJson(name) {
  return JSON.parse(fs.readFileSync(goldenPath(name), "utf8"));
}

export function decode(base64, Type = Uint8Array) {
  const buffer = Buffer.from(base64, "base64");
  return new Type(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
}

/** Count of differing entries and largest absolute difference. */
export function compare(a, b) {
  let different = 0;
  let worst = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d !== 0) different += 1;
    if (d > worst) worst = d;
  }
  return { different, worst, total: a.length };
}
