"""H.264 (.mp4) copies of a clip with PyAV/libx264, like phone recordings or chat-app uploads.

Used by webcam_sim_extract.py for the h264_* conditions. Needs `pip install av` (project .venv).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2

# condition -> libx264 settings. CRF: lower = better quality; 23 is the x264 default.
# Sizes on Subject 5 (52 s, 640x480; the .avi is 1362 MB): crf18 3.7 MB, crf23 1.1 MB, crf28 0.5 MB, crf33 0.3 MB.
H264_CONDITIONS = {
    "h264_crf13": {"crf": "13"},
    "h264_crf18": {"crf": "18"},
    "h264_crf23": {"crf": "23"},
    "h264_crf28": {"crf": "28"},
    "h264_crf33": {"crf": "33"},
}


def h264_copy(src: Path, dst: Path, condition: str) -> Path:
    settings = H264_CONDITIONS[condition]
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(dst), mode="w") as out:
        stream = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        options = {"preset": "medium"}
        if "crf" in settings:
            options["crf"] = settings["crf"]
        else:
            stream.bit_rate = settings["bitrate"]
        stream.options = options
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    cap.release()
    return dst
