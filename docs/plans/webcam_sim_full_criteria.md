# Full webcam simulation (degraded video frames) — criteria (written before running, 2026-12-11)

Subjects: dev 11 (1, 5, 8, 12, 13, 14, 15, 16, 18, 22, 24). Not used: 3, 9, 10, 11, 4, 17, 20, 23, 25.
Reference: contact PPG waveform only (original timeline).
Pipeline: whole live path re-run on degraded frames (MediaPipe → ROIs → S3+F2 skin → RGB), then
LiveEstimator web path, 8 s window, B1 pad 8. Each condition starts a fresh tracker and skin calibration.
Script: `ippg/experiments/webcam_sim_extract.py` (frames) + `webcam_sim_full.py` (scoring).

## Conditions (image level)
| name | what changes |
|---|---|
| clean | nothing (must equal the existing RGB cache exactly; checked for S5: max diff 0.0) |
| jpeg50 / jpeg20 | each frame JPEG-compressed at quality 50 / 20 (MJPEG webcams) |
| mp4v | whole clip round-tripped through OpenCV's MPEG-4 Part 2 encoder, default quality (inter-frame codec; H.264 is not available here without installing a library) |
| dark | 40% light + Gaussian sensor noise std 2 levels, rounded to 8 bits |
| lowres | 320×240 instead of 640×480 |
| shake | smooth random translation (std about 3–4 px) |
| combo | dark → shake → jpeg50 |

Limitations: no real head rotation, no lighting change on the face from moving, no auto-exposure/white balance.

## Questions and rules
**Q1 – Where does it break?** Pooled within-5 per condition, plus % of the clip with a reading
(coverage, because faces can be lost and skin can fail). "Breaks" = within-5 < 90% or coverage drops
by more than 10 points vs clean.

**Q2 – B2 on/off** and **Q3 – quality light**: same rules as `webcam_sim_cheap_criteria.md`, applied to
these conditions. A recommendation needs agreement between the cheap and the full simulation; if they
disagree, nothing is changed and the disagreement is reported.
