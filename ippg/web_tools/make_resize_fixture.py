"""Regenerate web/tests/fixtures/resize_area.json (random noise + cv2.resize INTER_AREA outputs).

    python ippg/web_tools/make_resize_fixture.py

Noise images only - no faces - so the fixture can be committed.
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # core modules live in ippg/

import base64
import json
from pathlib import Path

import cv2
import numpy as np

TARGET = Path(__file__).resolve().parents[2] / "web" / "tests" / "fixtures" / "resize_area.json"
SIZES = [(200, 90, 96, 48), (100, 120, 64, 64), (192, 96, 96, 48), (130, 70, 64, 64),
         (35, 36, 64, 64), (20, 30, 96, 48), (140, 36, 96, 48), (40, 80, 64, 64)]

rng = np.random.default_rng(7)
cases = []
for sw, sh, dw, dh in SIZES:
    img = rng.integers(0, 256, (sh, sw, 3), dtype=np.uint8)
    out = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
    cases.append({"sw": sw, "sh": sh, "dw": dw, "dh": dh,
                  "src": base64.b64encode(img.tobytes()).decode(), "out": base64.b64encode(out.tobytes()).decode()})
TARGET.parent.mkdir(parents=True, exist_ok=True)
TARGET.write_text(json.dumps({"note": f"random noise and cv2.resize(INTER_AREA) outputs, cv2 {cv2.__version__}",
                              "cases": cases}), encoding="utf-8")
print(len(cases), "cases ->", TARGET)
