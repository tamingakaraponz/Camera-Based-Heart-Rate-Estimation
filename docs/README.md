# Documentation index

Most documents are in Thai. Links to `outputs/` point to generated results that are not in the repository (they contain facial data).

## reports/ — results

| File | What it covers |
|---|---|
| [ROI_MEDIAPIPE_EXPERIMENT_REPORT_TH.md](reports/ROI_MEDIAPIPE_EXPERIMENT_REPORT_TH.md) | Main report: choosing facial skin regions with MediaPipe |
| [ROI_REPORT_TH.md](reports/ROI_REPORT_TH.md) | Earlier report on skin and ROI selection |
| [ROI_CANDIDATE_SELECTION.md](reports/ROI_CANDIDATE_SELECTION.md) | Which ROI positions were chosen before video tests |
| [h264_baseline_report.md](reports/h264_baseline_report.md) | H.264 .mp4 hurts POS badly (CRF23 56.7%, CRF28 12.7%) |
| [pos_alpha_band_report.md](reports/pos_alpha_band_report.md) | Idea A: POS alpha from the pulse band — fails (rolling normalisation hurts) |
| [pos_window_hann_report.md](reports/pos_window_hann_report.md) | Ideas B + C: POS window length, Hann overlap-add — fail |
| [subband_pos_report.md](reports/subband_pos_report.md) | Sub-band POS (paper weight, fixed weight) — fails everywhere |
| [sb_weight_report.md](reports/sb_weight_report.md) | Sub-band POS with pulse-colour (Pbv) weights — fails the clean gate; measured Pbv and colour drift under compression |

## plans/ — experiment plans and implementation guides

| File | What it covers |
|---|---|
| [ROI_ABC_IMPLEMENTATION_PLAN.md](plans/ROI_ABC_IMPLEMENTATION_PLAN.md) | ROI A/B/C build and checks |
| [ROI_FOUR_METHOD_EXPERIMENT_DESIGN.md](plans/ROI_FOUR_METHOD_EXPERIMENT_DESIGN.md) | Four skin/ROI selection methods |
| [ROI_EXPERIMENT_IMPLEMENTATION_PLAN.md](plans/ROI_EXPERIMENT_IMPLEMENTATION_PLAN.md) | Revised implementation plan for the skin experiment |
| [FIVE_ROI_METHODS_BRIEF.md](plans/FIVE_ROI_METHODS_BRIEF.md) | ROI and occlusion handling brief |
| [ROI_PAIRED_TEST_PLAN_TH.md](plans/ROI_PAIRED_TEST_PLAN_TH.md) | Does the forehead help? Paired test |
| [ROI_SELECTION_REDESIGN_TH.md](plans/ROI_SELECTION_REDESIGN_TH.md) | Skin-pixel selection redesign |
| [SKIN_SELECT_ROUND3_AI_PLAN.md](plans/SKIN_SELECT_ROUND3_AI_PLAN.md) | Skin selection round 3 on six subjects |
| [SKIN_SELECT_HELDOUT_PREREG.md](plans/SKIN_SELECT_HELDOUT_PREREG.md) | Pre-registered held-out test (Subjects 9, 10, 11) |
| [PULSE_DIAGNOSTIC_BRIEF.md](plans/PULSE_DIAGNOSTIC_BRIEF.md) | Finding where the pulse signal goes wrong |
| [A1_WEB_PARITY_PLAN.md](plans/A1_WEB_PARITY_PLAN.md) | Web vs Python parity check |
| [B2_TRACKING_PLAN.md](plans/B2_TRACKING_PLAN.md) | Peak tracking plan |
| [B2_QUICK_IMPLEMENT.md](plans/B2_QUICK_IMPLEMENT.md) | Peak tracking quick-check guide |
| [KNOWN_PROBLEMS.md](plans/KNOWN_PROBLEMS.md) | **Start here:** known problems (compression, low light, S14, EMA lag ...) with evidence and next ideas |
| [POS_ALPHA_BAND_PLAN.md](plans/POS_ALPHA_BAND_PLAN.md) | Plan: choose POS alpha from the pulse band (idea A), pass rules written before running |
| [SUBBAND_POS_PLAN.md](plans/SUBBAND_POS_PLAN.md) | Plan: Sub-band POS, arms and pass rules |
| [PIPELINE_TODO.md](plans/PIPELINE_TODO.md) | Dec 2026 to-do and results |

## research/ — literature and ideas

| File | What it covers |
|---|---|
| [POS_EXPLAINED_TH.md](research/POS_EXPLAINED_TH.md) | **POS explained simply (Thai):** 5 steps, why S1/S2 look like that, how alpha cancels noise, weak points |
| [POS_DEEP_DIVE.md](research/POS_DEEP_DIVE.md) | POS technical deep dive: weak points W1–W5, ideas A–D |
| [FACIAL_SKIN_ROI_RESEARCH.md](research/FACIAL_SKIN_ROI_RESEARCH.md) | Literature on facial skin and ROI choice for iPPG |
| [FFT_COMPARISON_BRAINSTORM.md](research/FFT_COMPARISON_BRAINSTORM.md) | FFT vs sine-template ideas |
| [PIPELINE_TIMING_BRAINSTORM.md](research/PIPELINE_TIMING_BRAINSTORM.md) | Timing each pipeline stage |
