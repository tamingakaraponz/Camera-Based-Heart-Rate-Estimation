# Criteria: POS window length (idea B) and Hann overlap-add (idea C) — written before running, 2026-12-11

Script: `ippg/experiments/pos_window_hann.py`. Same data, reference and read-out as `pos_alpha_band_criteria.md`
(dev 11 × clean, jpeg50, jpeg20, mp4v, dark, lowres, shake, combo; PPG reference; raw readings; held-out untouched).

Arms (only POS changes; band-pass, B1, 8 s window, 1 s update unchanged):
- **B**: POS window 1.0, 2.4, 3.2 s (current = 1.6 s), plain overlap-add
- **C**: 1.6 s window, each window's pulse multiplied by a Hann window before overlap-add
- **B+C**: Hann overlap-add at the best B length (only if that length is not 1.6 s)

An arm **passes** only if all hold, compared with current POS (1.6 s, plain):
1. clean: pooled ±5 ≥ POS − 0.5 points, and no subject drops more than 2 points
2. bad conditions pooled (jpeg50 + jpeg20 + mp4v + dark + combo): ±5 ≥ POS + 2 points
3. shake and lowres: each drops by no more than 1 point
(No time rule: these arms cost the same as POS.)

Several pass → highest bad-condition ±5; tie within 0.5 → the one closer to current (1.6 s, plain).
None passes → keep POS; record in KNOWN_PROBLEMS.
Reported, not judged: ±3, MAE, per subject, shown-only ±5 with hide-poor.
