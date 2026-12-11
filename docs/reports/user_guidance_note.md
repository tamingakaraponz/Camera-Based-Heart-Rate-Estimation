# User guidance: compressed files and low light (2026-12-11)

Decided after `compression_color_report.md` (compression erases the colour-difference detail POS needs) and
`webcam_sim_full_report.md` (dark copies). The user chose to tell people rather than change the algorithm.

## What the web page now does
- Choosing a .mp4/.webm file shows: "this file is compressed ... may be very inaccurate; use the live camera or an
  uncompressed .avi". The file label and the how-to list say the same. Uncompressed .avi and the camera show nothing.
- Every reading carries `skinLuma` (mean skin brightness, BT.601 luma 0–255, over the window) and `lowLight`
  (`skinLuma < 60`). When low, the page shows "too dark, add light to your face"; a hidden (poor) reading says
  "poor signal because of low light".

## Where 60 comes from (dark copies, 40% light + sensor noise, POS raw within 5 BPM)
| Subject | clean luma | dark luma | dark within 5 |
|---|---|---|---|
| 1, 5, 8, 12, 13, 16 | 140–181 | 64.7–72.4 | 98–100% |
| 14, 15 | 156–158 | 65.1–65.6 | 89%, 84% (same as their clean problems) |
| 18, 22 | 150–152 | 61.2–61.5 | 100%, 95% |
| **24** | 108 | **50.3** | **62.5%** |

Only one subject fell below ~60 and that one failed, so 60 is a rough line from one example, not a tuned
threshold. It is a hint only (nothing is hidden by it). Re-check with a real webcam, whose auto-exposure
raises brightness but also noise.

Checked in the browser: choosing a fake .mp4 shows the compressed-file note. JS tests 34/34.
The Python live monitor (OpenCV window) was not changed.
