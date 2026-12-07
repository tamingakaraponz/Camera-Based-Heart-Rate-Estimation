# แผน A1: ตรวจว่าเว็บให้ผลเหมือน Python (Subject 5 และ 8)

เอกสารนี้เขียนให้ AI อีกตัวลงมือทำ อ่านให้ครบก่อนเริ่ม ข้อเท็จจริงในหัวข้อ 2 ตรวจกับโค้ดจริงแล้วเมื่อ 2026-12-08

---

## 1. เป้าหมาย (ข้อเดียว)

ตอบว่า **ส่วนที่เว็บทำต่างจาก Python จริงๆ (MediaPipe ฉบับ JS + ตัวเลือกผิว S3+F2 ฉบับ JS) ให้สีผิวต่อเฟรม และผล BPM ปลายทาง เหมือน Python หรือไม่** บนวิดีโอ .avi ต้นฉบับของ Subject 5 และ 8 พร้อม**รายงานเปรียบเทียบว่าต่างกันตรงไหน เท่าไร และกระทบผลสุดท้ายไหม**

ไม่ได้ตอบ: ความเร็วจริง, พฤติกรรมกับเว็บแคม, ความแม่นบนคนอื่น

## 2. ข้อเท็จจริงที่ต้องรู้ (ตรวจแล้ว)

- โปรเจกต์: `C:\Users\Akkarapon\Downloads\Project scius\SCiUS-Project`; Python venv: `..\.venv\Scripts\python.exe`; Node 22
- วิดีโอ: `web_reference.subject_folder(n) / "vid.avi"` (ใน `ippg/web_reference.py`) เป็น AVI ภาพดิบ BI_RGB 24 บิต แถวกลับหัว ไฟล์ RIFF เดียว ~1.4 GB
  - Subject 5: 1550 เฟรม, 29.661806 fps
  - Subject 8: 2022 เฟรม, 29.888441 fps
- **เฉลยฝั่ง Python มีอยู่แล้ว ห้ามสร้างใหม่:** `outputs/web_prep/frames/subject{5,8}.npz` มีคีย์ `time_s`, `status`, `rgb` (NaN เมื่อไม่มีค่า), `video_fps`
  - สถานะที่พบ: Subject 5 `calibrating` 89 / `valid` 1461; Subject 8 `calibrating` 90 / `valid` 1932
  - สร้างโดย `extract_frames()` ซึ่ง**นับเฟรมเริ่มที่ 1:** `now = index / fps` โดย index = 1, 2, 3, ... และ timestamp ของ MediaPipe = `max(last_ms + 1, int(round(now * 1000)))`
- ตัวอ่าน AVI ฝั่งเว็บ: `web/js/avi.js` (`AviReader.open(blob)` ต้องการแค่ `blob.size` และ `blob.slice(a, b).arrayBuffer()`) ตรวจกับ OpenCV แล้วว่าตรงทุกพิกเซล (`web/tests/avi.test.js`)
- **จุดที่ต้องแก้:** `runAvi()` ใน `web/js/app.js` ตอนนี้ใช้เวลา `k / fps` (k เริ่ม 0) **ไม่ตรงกับ Python** ซึ่งใช้ `(k + 1) / fps` ต้องเปลี่ยนเป็น `(k + 1) / reader.fps` ทั้งเวลาและ timestamp ไม่อย่างนั้นทุกค่าจะเหลื่อมกันหนึ่งเฟรม
- `detectRegions()` ใน app.js ทำ `Math.max(Math.round(ms), last + 1)` เหมือน Python อยู่แล้ว
- สถานะฝั่ง JS: `measureSkin()` คืน `calibrating` / `valid` / `invalid_skin` และเมื่อไม่เจอหน้า app.js ไม่ได้ตั้งสถานะ ให้บันทึกเป็น `face_missing` (ชื่อเดียวกับ Python `live_monitor.measure_frame`)
- ตัวคำนวณ BPM ฝั่ง JS (`web/js/estimator.js`, `signal.js`) ตรวจแล้วว่าตรงกับ Python (BPM เท่ากัน, SNR ต่าง ≤ 6e-7 dB) **ไม่ต้องตรวจซ้ำ**
- การให้คะแนนเทียบ PPG: `web_reference.score(readings, reference, window_s)` + `load_reference(subject_folder(n) / "ground_truth.txt")` **เทียบกับคลื่น PPG เท่านั้น ห้ามใช้ BPM ที่เครื่องแสดง**
- Python `live_monitor.LiveEstimator(config, window_s=..., fixed_fps=30.0)` โดยใช้ `config = core.IPPGConfig(show_preview=False, max_duration_seconds=None, denoise="none")` คือการตั้งค่าเดียวกับเว็บ

## 3. ข้อห้าม

1. **ใช้แค่ Subject 5 และ 8** ห้ามแตะ held-out (9, 10, 11) และ Subject 3 ให้ server ปฏิเสธคนอื่นทั้งหมด
2. **ห้ามรันการแยกเฟรมฝั่ง Python ใหม่** (ไม่เปิดวิดีโอด้วย cv2 และไม่รัน MediaPipe Python) อนุญาตแค่ป้อน RGB ที่ cache ไว้เข้า `LiveEstimator` ซึ่งใช้เวลาไม่กี่วินาที
3. **ห้ามแก้เกณฑ์ในหัวข้อ 6 หลังเห็นผล** ถ้าไม่ผ่านให้รายงานตามจริง
4. **ห้ามแก้อัลกอริทึม** (ตัวเลือกผิว, POS, ตัวกรอง, เกณฑ์ไฟ) เพื่อให้ผ่าน ถ้าพบสาเหตุให้รายงานและเสนอวิธีแก้ ผู้ใช้จะตัดสินใจเอง
5. ห้ามวางวิดีโอ, ภาพใบหน้า หรือภาพหน้าจอไว้ใน `web/` (โฟลเดอร์นี้จะขึ้น Vercel) ผลทั้งหมดอยู่ใน `outputs/web_prep/a1/` (git-ignored)
6. ห้าม commit / push / deploy เว้นแต่ผู้ใช้สั่ง
7. Server ผูกกับ `127.0.0.1` เท่านั้น
8. รันสคริปต์ Python จากไฟล์ (`python file.py < /dev/null`) **ห้ามใช้ heredoc ส่งเข้า stdin ของ python** เพราะเคยค้างหลายครั้ง

## 4. สิ่งที่ต้องสร้าง

### 4.1 `ippg/web_tools/web_a1_server.py` (≈ 60 บรรทัด)
- `ThreadingHTTPServer` บน `127.0.0.1:8766` เสิร์ฟ static จาก root ของโปรเจกต์ (หน้าเว็บอยู่ที่ `/web/index.html` ต้นทางเดียวกัน จึงไม่มีปัญหา CORS) เพิ่ม MIME `.mjs` → `text/javascript`, `.wasm` → `application/wasm`
- `GET /a1/video/{n}.avi` (n ∈ {5, 8} เท่านั้น) ส่งไฟล์จาก `subject_folder(n)` รองรับ **HTTP Range** (`206 Partial Content`, `Content-Range`, `Accept-Ranges: bytes`) และ `HEAD` สำหรับขนาดไฟล์
- `POST /a1/result/{n}` เขียน body (JSON) ลง `outputs/web_prep/a1/browser_subject{n}.json`
- `POST /a1/snapshot/{name}.png` เขียน PNG ลง `outputs/web_prep/a1/anomalies/{name}.png` (ตั้งชื่อด้วย `[A-Za-z0-9_-]` เท่านั้น)
- ใช้ `web_reference.subject_folder` และ `OUTPUT` (ไม่ hard-code path)

### 4.2 แก้ `web/js/app.js` (เล็กที่สุดเท่าที่ทำได้)
1. `processFrame(...)` ให้ **return** `{ polygons, measurement }` (ตอนนี้ไม่ return อะไร)
2. `runAvi()` ใช้เวลา `(k + 1) / reader.fps` ตามหัวข้อ 2
3. เพิ่ม `ippgDebug.runAviBatch(url, { subject, maxFrames })`
   - สร้าง blob จำลองจาก URL: `{ size, slice(a, b) { return { arrayBuffer: () => fetch(url, { headers: { Range: \`bytes=${a}-${b - 1}\` } }).then(r => r.arrayBuffer()) } } }` (size จาก `HEAD`)
   - ทำ `resetTracking()` และ `createLandmarker()` แบบเดียวกับ `runAvi`
   - วนเฟรมโดย **ไม่มี `setTimeout`** เพราะหน้าต่างที่ซ่อนอยู่ยืดเวลาพักเป็น 1 วินาทีต่อครั้ง ใช้ `putImageData` → `processFrame(canvas, t, t * 1000)` เหมือนโหมดปกติทุกอย่าง
   - บันทึกต่อเฟรม: `{ k, t, status, rgb: [r, g, b] | null, counts: [หน้าผาก, แก้มซ้าย, แก้มขวา] | null }` โดย `status = "face_missing"` เมื่อ `polygons` เป็น null
   - จบแล้ว POST `{ subject, fps, frameCount, frames, elapsedMs }` ไป `/a1/result/{subject}` แล้วคืนสรุปสั้นๆ (จำนวนเฟรม, นับสถานะ)
4. เพิ่ม `ippgDebug.snapshotAviFrame(url, k, name)` อ่านเฟรม k, วาด ROI และมาสก์ผิว (ใช้ `draw()` เดิม) แล้ว `canvas.toBlob` POST ไป `/a1/snapshot/{name}.png` ใช้เก็บภาพเมื่อพบความผิดปกติ (หัวข้อ 7)

ห้ามเปลี่ยนพฤติกรรมของโหมดกล้อง, โหมด mp4/webm และค่าที่ผู้ใช้เห็น นอกจากข้อ 2

### 4.3 `ippg/web_tools/web_a1_compare.py`
อ่าน npz (เฉลย) + `browser_subject{n}.json` แล้วเขียน `outputs/web_prep/a1/RESULT_A1.md`, `compare_subject{n}.csv` และกราฟ PNG (กราฟเป็นตัวเลข ไม่มีภาพหน้า)

ตรวจก่อนเทียบ: จำนวนเฟรมเท่ากัน และ `|t_web − t_python| < 1e-9` ทุกเฟรม ถ้าไม่ผ่าน **หยุด** (แปลว่าการจับคู่เฟรมผิด)

## 5. ลำดับการทำ

| ขั้น | ทำอะไร | ไปต่อเมื่อ |
|---|---|---|
| 0 | รันเทสต์เดิม: `cd web; node --test tests/*.test.js` (ต้องผ่าน 29) และ `cd ippg; ..\..\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` (ต้องผ่าน 110) | ผ่านทั้งหมด |
| 1 | สร้าง 4.1, 4.2 แล้วรันเทสต์ขั้น 0 ซ้ำ | ผ่านทั้งหมด |
| 2 | **นำร่อง:** Subject 5, `maxFrames: 600` (≈ 20 วินาที) แล้วรัน compare เฉพาะชั้น 1 และ 3 (ตัด npz 600 เฟรมแรก) | ชั้น 1 และ 3 ผ่าน |
| 3 | รันเต็ม Subject 5 และ 8 (ครั้งละคน) แล้วรัน compare ครบทุกชั้น | — |
| 4 | เขียนรายงาน (หัวข้อ 8) | — |

ถ้าขั้นใดไม่ผ่าน ให้เก็บหลักฐานตามหัวข้อ 7 เขียนรายงานเท่าที่ได้ แล้ว**หยุดรอผู้ใช้** ห้ามข้ามไปขั้นถัดไป

วิธีเปิดเว็บ: รัน server 4.1 เป็น background แล้วใช้ Browser pane เปิด `http://127.0.0.1:8766/web/index.html` และเรียก `await window.ippgDebug.runAviBatch("/a1/video/5.avi", { subject: 5, maxFrames: 600 })` ผ่าน javascript tool ถ้าการเรียกครั้งเดียวนานเกิน timeout ของ tool ให้เริ่มแบบไม่ `await` แล้วเช็กสถานะเป็นระยะ (เช่นเก็บ progress ไว้ใน `window.ippgDebug.batchProgress`)

## 6. เกณฑ์ (ตั้งไว้ก่อน ห้ามแก้)

"คู่" หมายถึงเฟรมหรือค่าที่เวลาเดียวกันทั้งสองฝั่ง

| ชั้น | วัดอะไร | เกณฑ์ผ่าน |
|---|---|---|
| 1. หาหน้า/สถานะ | สัดส่วนเฟรมที่สถานะตรงกัน (`face_missing`/`calibrating`/`valid`/`invalid_skin`) + ตาราง confusion | ≥ 99% |
| 2. กรอบ ROI | **ทำเฉพาะเมื่อชั้น 1 หรือ 3 ไม่ผ่าน** เก็บภาพ (หัวข้อ 7) ของเฟรมที่ต่างมากที่สุดเพื่อดูด้วยตา ไม่ต้องเทียบตัวเลขกับ Python (ต้องรัน MediaPipe Python ซึ่งห้ามตามข้อ 3.2) | ไม่มีเกณฑ์ (ใช้หาสาเหตุ) |
| 3. สีผิว | เฉพาะเฟรมที่ `valid` ทั้งคู่: ค่ากลางของ \|ΔR\|, \|ΔG\|, \|ΔB\| ทุกช่องสี (รายงาน p95 และ max ด้วย) | ค่ากลาง ≤ 1.0 ระดับ |
| 3b. คลื่นชีพจร | median ของ correlation ระหว่าง pulse ที่ผ่านตัวกรองแล้ว (`LiveEstimator.last_stages`) ของค่าที่ `estimated` ทั้งคู่ | ≥ 0.95 |
| 4. BPM | ป้อน RGB ทั้งสองชุดเข้า Python `LiveEstimator` (window 8 s, fixed_fps 30, denoise none) ในค่าที่ `estimated` ทั้งคู่ ดูสัดส่วนที่ \|ΔBPM\| ≤ 1 | ≥ 95% |
| 5. ไฟคุณภาพ | สัดส่วนค่าที่สีไฟตรงกัน (good/fair/poor) | ≥ 90% |
| 6. เทียบ PPG | `score()` ทั้งสองฝั่ง (window 8): n, MAE, % ภายใน ±5 BPM และ**จำนวนค่า**ที่ฝั่งหนึ่งอยู่ใน ±5 แต่อีกฝั่งไม่อยู่ | **ดูประกอบเท่านั้น** (2 คนน้อยเกินจะตัดสิน) |

รายงานทุกชั้นแยกรายคน และรวม 2 คน

## 7. ความผิดปกติ: ต้องเก็บหลักฐาน ("แคป")

**นับว่าผิดปกติ** เมื่อเกิดข้อใดข้อหนึ่ง
- เกณฑ์ข้อใดในหัวข้อ 6 ไม่ผ่าน
- จำนวนเฟรมหรือเวลาไม่ตรง (หัวข้อ 4.3)
- สถานะไม่ตรงกันติดกันเกิน 5 เฟรม
- เฟรมใดมีสีต่างเกิน 5 ระดับในช่องใดช่องหนึ่ง
- ค่าใดมี BPM ต่างเกิน 3
- console มี error (ยกเว้นข้อความ `INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` ซึ่งเป็นข้อความปกติที่ถูกพิมพ์เป็น error)
- หน้าเว็บค้าง, exception, server error
- คนเดียวรันนานเกิน 20 นาที

**สิ่งที่ต้องเก็บ** ลง `outputs/web_prep/a1/anomalies/`
1. **ภาพเฟรม:** ใช้ `snapshotAviFrame()` เก็บเฟรมที่ผิดปกติ และเฟรมก่อน/หลัง (เช่น k−1, k, k+1) ตั้งชื่อ `s{n}_k{k}_{ชนิด}.png` เช่น `s5_k812_rgbdiff.png` ไม่เกิน 10 ภาพต่อชนิดต่อคน (เลือกที่ต่างมากที่สุด)
2. **ภาพหน้าจอ** (Browser pane screenshot) เมื่อหน้าเว็บค้างหรือ error ถ้าบันทึกเป็นไฟล์ไม่ได้ ให้อธิบายสิ่งที่เห็นใน `anomalies.md`
3. **console log** → `console_s{n}.txt` และ **server log** → `server.txt`
4. **`anomalies.md`:** หนึ่งบรรทัดต่อเรื่อง ระบุ คนไหน, เฟรม/เวลา, ชั้นไหน, ค่าที่ต่าง, ชื่อไฟล์ภาพ และข้อสันนิษฐาน (ระบุให้ชัดว่า "เดา" หรือ "ยืนยันแล้ว")

ภาพเหล่านี้มีใบหน้าผู้เข้าร่วม **ห้ามคัดลอกออกนอก `outputs/`**

## 8. รายงาน `outputs/web_prep/a1/RESULT_A1.md` (ภาษาไทย อ่านง่าย)

1. **สรุป 3 บรรทัด:** ผ่าน/ไม่ผ่าน และเหตุผลหลัก
2. **ตารางเกณฑ์:** ชั้น × คน × ค่าที่วัด × เกณฑ์ × ผ่าน/ไม่ผ่าน
3. **ต่างกันอย่างไร** (ส่วนที่ผู้ใช้ขอเป็นพิเศษ)
   - ตาราง confusion ของสถานะ และช่วงเวลาที่ไม่ตรงกัน
   - การกระจายของส่วนต่างสี (ค่ากลาง, p95, max) และช่วงเวลาที่ต่างมาก
   - BPM เว็บ / Python / PPG ตามเวลา (กราฟ `bpm_subject{n}.png`) และค่าที่ต่างเกิน 1 BPM
   - ไฟคุณภาพที่ต่างกัน (จากอะไรเป็นอะไร กี่ครั้ง)
   - ชั้น 6 วางสองฝั่งข้างกัน
4. **ความผิดปกติ:** ลิงก์ไป `anomalies.md` และภาพ
5. **ข้อจำกัด:** ทดสอบ 2 คน, ใช้หน้าต่างที่ซ่อนอยู่ (เวลาที่วัดได้เชื่อไม่ได้), ไม่ได้ทดสอบเว็บแคม
6. **สิ่งที่แก้ในโค้ด:** ไฟล์ไหน แก้อะไร และผลเทสต์หลังแก้
7. เพิ่มสรุปสั้นๆ ต่อท้าย `DEVELOPMENT_STATUS.md`

## 9. รู้ไว้ก่อน (ปัญหาที่เคยเจอ)

- Browser pane มักถูกซ่อน: `setTimeout` ถูกยืดเป็น ~1 วินาที, ห้ามใช้ `requestVideoFrameCallback` หรือ `currentTime` seek (เคยได้ภาพซ้ำ/ข้ามเฟรม) และ fps/ms ที่วัดได้เชื่อไม่ได้
- MediaPipe ต้องสร้างใหม่ทุกครั้งที่เริ่มแหล่งภาพใหม่ (`resetTracking()` ทำให้แล้ว) ไม่อย่างนั้นจะเจอ "Packet timestamp mismatch"
- `node --test` ต้องระบุชื่อไฟล์ (`tests/*.test.js`) ใส่แค่ชื่อโฟลเดอร์ไม่ได้
- ไฟล์ JS ในโปรเจกต์บางไฟล์ใช้ CRLF ถ้าแก้ด้วยสคริปต์ต้องรักษา line ending เดิม
- `python.exe -m http.server` (launch config `web-local`) **ไม่รองรับ Range** จึงต้องใช้ server 4.1
