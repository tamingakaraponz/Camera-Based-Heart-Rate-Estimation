"""Reference for the browser's AVI reader: frame count, size, fps and checksums of a few frames, read with OpenCV.

Writes outputs/web_prep/golden/avi_check.json (git-ignored; it comes from dataset videos).
"""

from __future__ import annotations
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # core modules live in ippg/

import json
import sys

import cv2
import numpy as np

import web_reference as web

CHECK_FRAMES = (0, 1, 700, 1549)


def main() -> None:
    subject = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    if subject in web.HELD_OUT:
        raise SystemExit("held-out subject")
    path = web.subject_folder(subject) / "vid.avi"
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    result = {"path": str(path), "frameCount": count, "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
              "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": float(capture.get(cv2.CAP_PROP_FPS)), "frames": {}}
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index in CHECK_FRAMES:
            rgb = frame[:, :, ::-1].astype(np.int64)
            weights = (np.arange(rgb.size, dtype=np.int64) % 251 + 1).reshape(rgb.shape)
            result["frames"][str(index)] = {"sum": int(rgb.sum()), "weighted": int((rgb * weights).sum()),
                                            "pixel": rgb[100, 200].tolist()}
        index += 1
    result["decoded"] = index
    out = web.OUTPUT / "golden" / "avi_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}), {k: v["pixel"] for k, v in result["frames"].items()})


if __name__ == "__main__":
    main()
