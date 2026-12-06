// A small AVI reader for UNCOMPRESSED video (BI_RGB, 24 or 32 bit), the format of the research
// dataset.  Browsers cannot play AVI, and the files are huge (1.4 GB), so frames are read one at a
// time with File.slice() instead of loading the file.  Compressed AVI (MJPG, H.264...) is refused
// with a clear message: convert it to .mp4 or .webm instead.
// No DOM: runs in Node (tests pass a Blob from fs.openAsBlob).

export class AviError extends Error {}

const text = (view, offset) => String.fromCharCode(view.getUint8(offset), view.getUint8(offset + 1), view.getUint8(offset + 2), view.getUint8(offset + 3));

async function readBytes(blob, start, length) {
  const buffer = await blob.slice(start, start + length).arrayBuffer();
  if (buffer.byteLength < length) throw new AviError("ไฟล์ AVI ถูกตัดหรือเสียหาย");
  return new DataView(buffer);
}

export class AviReader {
  constructor(blob, info, frames) {
    this.blob = blob;
    this.width = info.width;
    this.height = info.height;
    this.fps = info.fps;
    this.bitCount = info.bitCount;
    this.topDown = info.topDown;
    this.frames = frames; // [{offset, size}] in file order
  }

  get frameCount() {
    return this.frames.length;
  }

  /** Parse headers and list the video chunks (8 bytes per frame read, not the pictures). */
  static async open(blob) {
    const head = await readBytes(blob, 0, 12);
    if (text(head, 0) !== "RIFF" || text(head, 8) !== "AVI ") throw new AviError("ไม่ใช่ไฟล์ AVI");

    let info = null;
    const frames = [];
    let videoStream = -1;
    let streamIndex = 0;
    let microsPerFrame = 0;

    // Top level: RIFF 'AVI ' then (for files over 1 GB) RIFF 'AVIX' segments.
    let riffStart = 0;
    while (riffStart + 12 <= blob.size) {
      const header = await readBytes(blob, riffStart, 12);
      if (text(header, 0) !== "RIFF") break;
      const riffEnd = Math.min(riffStart + 8 + header.getUint32(4, true), blob.size);
      await walkList(riffStart + 12, riffEnd);
      riffStart = riffEnd + (riffEnd & 1);
    }

    async function walkList(position, end) {
      let pos = position;
      while (pos + 8 <= end) {
        const chunk = await readBytes(blob, pos, 12 <= end - pos ? 12 : 8);
        const tag = text(chunk, 0);
        const size = chunk.getUint32(4, true);
        const next = pos + 8 + size + (size & 1);
        if (tag === "LIST") {
          const kind = text(chunk, 8);
          if (kind === "hdrl" || kind === "strl" || kind === "movi") await walkList(pos + 12, Math.min(next, end));
        } else if (tag === "avih") {
          const data = await readBytes(blob, pos + 8, size);
          microsPerFrame = data.getUint32(0, true);
        } else if (tag === "strh") {
          const data = await readBytes(blob, pos + 8, size);
          if (text(data, 0) === "vids" && videoStream < 0) {
            videoStream = streamIndex++;
            const scale = data.getUint32(20, true);
            const rate = data.getUint32(24, true);
            info = { ...(info ?? {}), fps: scale > 0 && rate > 0 ? rate / scale : 0 };
          } else if (text(data, 0) !== "vids") {
            streamIndex += 1;
          }
        } else if (tag === "strf" && info && !info.width) {
          const data = await readBytes(blob, pos + 8, Math.min(size, 40));
          const compression = data.getUint32(16, true);
          if (compression !== 0) {
            throw new AviError("AVI นี้ถูกบีบอัด (ไม่ใช่ภาพดิบ) เบราว์เซอร์อ่านไม่ได้ ให้แปลงเป็น .mp4 หรือ .webm ก่อน");
          }
          const bitCount = data.getUint16(14, true);
          if (bitCount !== 24 && bitCount !== 32) throw new AviError(`รองรับ AVI แบบ 24 หรือ 32 บิตเท่านั้น (ไฟล์นี้ ${bitCount} บิต)`);
          const heightField = data.getInt32(8, true);
          Object.assign(info, { width: data.getInt32(4, true), height: Math.abs(heightField), topDown: heightField < 0, bitCount });
        } else if (/^\d\d(db|dc)$/.test(tag) && Number(tag.slice(0, 2)) === videoStream) {
          if (tag.endsWith("dc")) throw new AviError("AVI นี้ถูกบีบอัด เบราว์เซอร์อ่านไม่ได้ ให้แปลงเป็น .mp4 หรือ .webm ก่อน");
          frames.push({ offset: pos + 8, size });
        }
        pos = next;
      }
    }

    if (!info?.width || !frames.length) throw new AviError("ไม่พบภาพวิดีโอในไฟล์ AVI");
    if (!(info.fps > 0)) info.fps = microsPerFrame > 0 ? 1e6 / microsPerFrame : 30;
    return new AviReader(blob, info, frames);
  }

  /** Frame `index` as RGBA bytes (top row first), ready for ImageData. */
  async readRgba(index) {
    const { offset, size } = this.frames[index];
    const bytesPerPixel = this.bitCount / 8;
    const stride = Math.ceil((this.width * bytesPerPixel) / 4) * 4; // rows are padded to 4 bytes
    if (size < stride * this.height) throw new AviError("เฟรมใน AVI สั้นกว่าที่ควร");
    const raw = new Uint8Array(await this.blob.slice(offset, offset + size).arrayBuffer());
    const rgba = new Uint8ClampedArray(this.width * this.height * 4);
    for (let y = 0; y < this.height; y += 1) {
      const sourceRow = (this.topDown ? y : this.height - 1 - y) * stride;
      let out = y * this.width * 4;
      for (let x = 0; x < this.width; x += 1) {
        const s = sourceRow + x * bytesPerPixel; // stored as B, G, R(, A)
        rgba[out] = raw[s + 2];
        rgba[out + 1] = raw[s + 1];
        rgba[out + 2] = raw[s];
        rgba[out + 3] = 255;
        out += 4;
      }
    }
    return rgba;
  }
}
