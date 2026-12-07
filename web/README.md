# เว็บวัดชีพจรจากกล้อง (ประมวลผลบนเครื่องผู้ใช้)

หน้าเว็บแบบไฟล์ธรรมดา (HTML + JavaScript) ไม่มีขั้นตอน build และไม่มีเซิร์ฟเวอร์คำนวณ
ภาพจากกล้องไม่ออกจากเบราว์เซอร์ของผู้ใช้

## สถานะ

| ขั้น | งาน | สถานะ |
|---|---|---|
| 2 | กล้อง + MediaPipe JS + วาดหน้าผาก/แก้ม | ทำแล้ว (การเทียบกับ Python ครั้งแรกใช้วิธีที่ได้ภาพซ้ำ — ต้องตรวจซ้ำ) |
| 3 | เลือกผิว S3+F2 + สีเฉลี่ย | ทำแล้ว ตรงกับ Python ในการทดสอบบน Node (ดู `STEP3_PLAN.md`); ยังไม่ได้ตรวจผ่านเบราว์เซอร์จริงทั้งคลิป |
| 4 | POS → band-pass 0.6–3.0 Hz → FFT → BPM/SNR (ไม่มี DWT, 30 fps) | ทำแล้ว ตรงกับ Python ทุกค่า (BPM เท่ากัน, SNR ต่าง < 1e-6 dB) บนข้อมูล Subject 5 ทั้งคลิป; หน้าเว็บแสดง BPM, ไฟคุณภาพ, คลื่นชีพจรแล้ว แต่ยังไม่ได้ลองกล้องจริง |
| 5 | หน้าตา คำเตือน ตั้งค่า Vercel | เตรียมเสร็จ (ไฟล์ `vercel.json`, MediaPipe เก็บในเว็บเอง) — **ยังไม่ได้ขึ้นอินเทอร์เน็ต** ต้องให้เจ้าของบัญชีสั่งเอง |

## รันในเครื่อง

ต้องเปิดผ่าน `localhost` (หรือ https) เพราะเบราว์เซอร์ให้ใช้กล้องเฉพาะที่ปลอดภัย
รันจากโฟลเดอร์โปรเจกต์ (ไม่ใช่โฟลเดอร์ `web/`) เพื่อให้หน้าเว็บอ่านไฟล์ทดสอบใน `outputs/` ได้:

```powershell
..\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1
```

แล้วเปิด <http://localhost:8765/web/>

- ทดสอบด้วยวิดีโอ: `http://localhost:8765/web/?video=/outputs/web_prep/golden/subject5/clip.webm`
- เทส JS: `node --test web/tests/roi.test.js`

## ตรวจกับ Python (คำตอบทอง)

ไฟล์ทดสอบมีใบหน้าผู้เข้าร่วมวิจัย จึงอยู่ใน `outputs/web_prep/golden/` เท่านั้น (git ไม่เก็บ, ไม่ขึ้นเว็บ) สร้างใหม่ด้วย:

```powershell
..\.venv\Scripts\python.exe ippg\web_tools\web_roi_golden.py --seconds 20
..\.venv\Scripts\python.exe ippg\web_tools\web_skin_golden.py
```

เทส (ข้ามเองถ้าไม่มีไฟล์ทอง):

```powershell
node --test web/tests/roi.test.js web/tests/imageops.test.js web/tests/imageops_golden.test.js web/tests/skin_golden.test.js web/tests/skin_stream.test.js web/tests/signal_golden.test.js web/tests/estimator.test.js
..\.venv\Scripts\python.exe ippg\web_tools\web_skin_compare.py outputs\web_prep\golden\subject5\node_skin_result.json
```

ผลการตรวจทั้งหมดและสิ่งที่ยังไม่ได้ตรวจอยู่ใน `STEP3_PLAN.md`
ตัวช่วยดีบัก `ippgDebug.playVideo(url, fps, frames, rate)` เล่นวิดีโอแล้วประมวลผลทุกเฟรม ต้องรันในหน้าต่างเบราว์เซอร์ที่มองเห็นอยู่
(ถ้าหน้าต่างถูกซ่อน เบราว์เซอร์จะหน่วงการเรียกต่อเฟรมจนได้เฟรมไม่ครบ) อย่าใช้วิธีกระโดดด้วย `currentTime` เพราะได้ภาพซ้ำ

## ขึ้น Vercel

ไม่ต้อง build ไม่มีเซิร์ฟเวอร์ — เป็นไฟล์นิ่งทั้งหมด (ราว 21 MB: โมเดลใบหน้า 3.7 MB + MediaPipe wasm 15 MB)
`web/vercel.json` ตั้งหัวความปลอดภัยไว้แล้ว: เปิดกล้องได้เฉพาะหน้าเว็บนี้ (`Permissions-Policy`), โหลดสคริปต์/ไฟล์ได้จากเว็บตัวเองเท่านั้น
(`Content-Security-Policy` — ไม่มี CDN, ไม่เชื่อมต่อภายนอก), และแคชไฟล์ใหญ่ถาวร (`vendor/`, `models/` ล็อกเวอร์ชันแล้ว)
ทดสอบหน้าเว็บภายใต้หัวชุดนี้ในเครื่องแล้ว: โหลดโมเดลและเล่นวิดีโอได้ ไม่มีการถูกบล็อก

วิธีที่ 1 — Vercel CLI (ไม่ผ่าน git, ต้องล็อกอินบัญชีของคุณเอง):

```powershell
cd "web"
npx vercel          # ครั้งแรก: ล็อกอิน, ตอบ Set up and deploy = Y, Framework = Other, ไม่ต้องมี build command
npx vercel --prod   # เมื่อพอใจกับ preview
```

วิธีที่ 2 — ผ่าน GitHub: ตั้ง Root Directory ของโปรเจกต์ใน Vercel เป็น `web` (Framework: Other, ไม่มี build command)

ก่อนเปิดให้คนอื่นใช้:
- ลองกับกล้องจริงของคุณเองก่อน (ตัวเลขทั้งหมดที่ตรวจแล้วมาจากวิดีโอในแล็บ)
- เปิดผ่าน `https://` ที่ Vercel ให้ — เบราว์เซอร์ไม่ให้ใช้กล้องบนหน้า `http://` (ยกเว้น localhost)
- **ห้ามนำวิดีโอจาก dataset ใส่ใน `web/`** เพราะเป็นใบหน้าของผู้เข้าร่วมวิจัย — ไฟล์ทดสอบอยู่ใน `outputs/` เท่านั้น
  (`vercel` อัปโหลดทุกอย่างในโฟลเดอร์ `web/` จึงตรวจให้แน่ใจว่าไม่มีไฟล์ใบหน้าอยู่ในนั้นก่อนสั่ง)

## ไฟล์

- `js/roi.js` — เลข landmark, การทำให้นิ่ง (EMA 0.35), การปัดแบบ numpy, กรอบ ROI (ไม่มี DOM, เทสด้วย Node ได้)
- `js/imageops.js` — แปลงสี, Laplacian, ย่อภาพ, ระบายรูปหลายเหลี่ยม ให้เหมือน OpenCV (ไม่มี DOM)
- `js/skin.js` — เลือกผิว S3+F2, ปรับเทียบสี, สี RGB เฉลี่ยต่อเฟรม
- `js/filter_coefficients.js` — ตัวกรอง band-pass ที่ scipy คำนวณไว้ (สร้างด้วย `ippg/web_tools/make_web_filter.py` อย่าแก้มือ)
- `js/signal.js` — resample 30 fps, POS, filtfilt, FFT, BPM, SNR, ไฟคุณภาพ (ไม่มี DOM)
- `js/estimator.js` — เก็บค่าสีต่อเฟรม วิเคราะห์ช่วงล่าสุดทุก 1 วินาที (กติกาเดียวกับ live_monitor.py) ช่วงเลือกได้ 6/8/10 วินาที ค่าเริ่มต้น 8
- `js/avi.js` — อ่านไฟล์ .avi แบบภาพดิบ (ไม่บีบอัด) ทีละเฟรมด้วย File.slice รองรับไฟล์ใหญ่ระดับ GB เทียบกับ OpenCV แล้วตรงทุกพิกเซลที่ตรวจ (4 เฟรมของ subject 5) AVI ที่บีบอัด (MJPG ฯลฯ) จะแจ้งให้แปลงเป็น mp4/webm
- `js/camera.js` — เปิดกล้อง และล็อกการปรับแสง/สีอัตโนมัติ
- `js/app.js` — โหลด MediaPipe, วนทีละเฟรม, วาดภาพ, แสดง BPM/ไฟคุณภาพ
- `models/face_landmarker.task` — โมเดลเดียวกับที่ Python ใช้ (Apache-2.0)
- `vendor/mediapipe/` — MediaPipe tasks-vision 1.3.0 (Apache-2.0, สำเนาจาก npm) ให้เว็บโหลดจากตัวเอง ไม่ใช้ CDN
- `vercel.json` — หัวความปลอดภัยและแคช
