"""Round 3 helper: S4 (MediaPipe Multiclass) and S5 (BiSeNet ONNX) full-frame skin masks.

Runs inference on the full video frames at the same timestamps as the Step 1 cache,
projects onto the cached ROI boxes and polygon geometry, and stores both per-frame
and every-5-frames reuse masks in outputs/skin_select/cache_neural/.
"""

from __future__ import annotations

import json
from pathlib import Path
import time as wall_clock

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

from .cache import ROI_NAMES, ROI_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_S4_MODEL = PROJECT_ROOT / "models" / "selfie_multiclass_256x256.tflite"
DEFAULT_S5_MODEL = Path(__file__).resolve().parent / "models" / "resnet18.onnx"

# MediaPipe selfie_multiclass_256x256.tflite classes:
# 0: background, 1: hair, 2: body-skin, 3: face-skin, 4: clothes, 5: others
S4_SKIN_CLASS = 3

# BiSeNet CelebAMask-HQ 19 classes:
# 0: background, 1: skin, 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye,
# 6: eye_g (eyeglasses), 7: l_ear, 8: r_ear, 9: ear_r, 10: nose,
# 11: mouth, 12: u_lip, 13: l_lip, 14: neck, 15: neck_l, 16: cloth, 17: hair, 18: hat
S5_SKIN_CLASSES = (1,)  # smooth facial skin only (excludes hair, brow, eyes, glasses, nose, lips)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _crop_mask_to_rois(
    full_mask: np.ndarray,
    boxes_frame: np.ndarray,
    geom_frame: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    out = {}
    for roi_idx, name in enumerate(ROI_NAMES):
        left, top, right, bottom = boxes_frame[roi_idx]
        w_out, h_out = ROI_SIZE[name]
        if right <= left or bottom <= top:
            out[name] = np.zeros((h_out, w_out), dtype=bool)
            continue
        sub = full_mask[top:bottom, left:right].astype(np.uint8)
        resized = cv2.resize(sub, (w_out, h_out), interpolation=cv2.INTER_NEAREST) > 0
        out[name] = resized & geom_frame[name]
    return out


class S4Runner:
    def __init__(self, model_path: Path = DEFAULT_S4_MODEL) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"S4 model not found: {model_path}")
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            output_category_mask=True,
            output_confidence_masks=False,
        )
        self._seg = mp.tasks.vision.ImageSegmenter.create_from_options(options)

    def predict_skin(self, frame_rgb: np.ndarray) -> np.ndarray:
        fh, fw = frame_rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        cls = self._seg.segment(mp_img).category_mask.numpy_view().copy()
        if cls.shape != (fh, fw):
            cls = cv2.resize(cls, (fw, fh), interpolation=cv2.INTER_NEAREST)
        return cls == S4_SKIN_CLASS

    def close(self) -> None:
        self._seg.close()


class S5Runner:
    def __init__(self, model_path: Path = DEFAULT_S5_MODEL) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"S5 model not found: {model_path}")
        self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name

    def predict_skin(self, frame_rgb: np.ndarray) -> np.ndarray:
        fh, fw = frame_rgb.shape[:2]
        inp = cv2.resize(frame_rgb, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        inp = ((inp - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)[None, ...]
        logits = self._sess.run(None, {self._in_name: inp})[0]
        cls = logits.squeeze(0).argmax(axis=0).astype(np.uint8)
        cls = cv2.resize(cls, (fw, fh), interpolation=cv2.INTER_NEAREST)
        mask = np.zeros_like(cls, dtype=bool)
        for cid in S5_SKIN_CLASSES:
            mask |= cls == cid
        return mask


def build_neural_cache(
    video_path: Path,
    cache: dict,
    geom3d: dict,
    out_path: Path,
    stride_reuse: int = 5,
    progress_every: int = 300,
) -> Path:
    """Run S4 and S5 on every video frame and save cropped ROI masks (every-1 & every-5)."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(cache["time"].size)
    found = cache["found"].astype(bool) & geom3d["found"].astype(bool)
    boxes = geom3d["boxes"]

    arrays: dict[str, np.ndarray] = {}
    for prefix in ("s4", "s4_every5", "s5", "s5_every5"):
        for name in ROI_NAMES:
            w_out, h_out = ROI_SIZE[name]
            arrays[f"{prefix}_{name}"] = np.zeros((n, h_out, w_out), dtype=bool)

    s4 = S4Runner()
    s5 = S5Runner()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        s4.close()
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    s4_times, s5_times = [], []
    last_s4_full: np.ndarray | None = None
    last_s5_full: np.ndarray | None = None
    idx = 0
    started = wall_clock.time()
    try:
        while idx < n:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if found[idx]:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                geom_frame = {name: cache[f"{name}_geom"][idx] > 0 for name in ROI_NAMES}

                t0 = wall_clock.perf_counter()
                s4_full = s4.predict_skin(frame_rgb)
                s4_times.append((wall_clock.perf_counter() - t0) * 1000.0)

                t0 = wall_clock.perf_counter()
                s5_full = s5.predict_skin(frame_rgb)
                s5_times.append((wall_clock.perf_counter() - t0) * 1000.0)

                if idx % stride_reuse == 0 or last_s4_full is None:
                    last_s4_full = s4_full
                if idx % stride_reuse == 0 or last_s5_full is None:
                    last_s5_full = s5_full

                for prefix, full_m in (
                    ("s4", s4_full),
                    ("s4_every5", last_s4_full),
                    ("s5", s5_full),
                    ("s5_every5", last_s5_full),
                ):
                    cropped = _crop_mask_to_rois(full_m, boxes[idx], geom_frame)
                    for name in ROI_NAMES:
                        arrays[f"{prefix}_{name}"][idx] = cropped[name]
            idx += 1
            if progress_every and idx % progress_every == 0:
                print(f"  neural {idx}/{n} ({wall_clock.time()-started:.1f}s)", flush=True)
    finally:
        cap.release()
        s4.close()

    np.savez_compressed(out_path, **arrays)
    meta = {
        "frames_processed": idx,
        "stride_reuse": stride_reuse,
        "s4_skin_class": S4_SKIN_CLASS,
        "s5_skin_classes": list(S5_SKIN_CLASSES),
        "s4_ms_median": float(np.median(s4_times)) if s4_times else None,
        "s4_ms_mean": float(np.mean(s4_times)) if s4_times else None,
        "s5_ms_median": float(np.median(s5_times)) if s5_times else None,
        "s5_ms_mean": float(np.mean(s5_times)) if s5_times else None,
        "seconds_total": round(wall_clock.time() - started, 1),
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Neural cache saved: {out_path} ({idx} frames, {wall_clock.time()-started:.1f}s)")
    return out_path


def load_neural_cache(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Return nested dict ``{method_key: {roi_name: bool[N, H, W]}}``."""

    with np.load(path) as stored:
        files = set(stored.files)
        out: dict[str, dict[str, np.ndarray]] = {}
        for prefix in ("s4", "s4_every5", "s5", "s5_every5"):
            out[prefix] = {}
            for name in ROI_NAMES:
                key = f"{prefix}_{name}"
                if key in files:
                    out[prefix][name] = stored[key]
    return out


def benchmark_cpu_ms(video_path: Path, frames: int = 300, warmup: int = 10) -> dict:
    """Measure isolated single-process CPU inference ms/frame for S4 and S5."""

    cap = cv2.VideoCapture(str(video_path))
    imgs = []
    for _ in range(frames + warmup):
        ok, fr = cap.read()
        if not ok:
            break
        imgs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(imgs) <= warmup:
        raise RuntimeError("Not enough frames for benchmark.")

    s4 = S4Runner()
    s5 = S5Runner()
    try:
        for fr in imgs[:warmup]:
            s4.predict_skin(fr)
            s5.predict_skin(fr)

        t4, t5 = [], []
        for fr in imgs[warmup:]:
            t0 = wall_clock.perf_counter()
            s4.predict_skin(fr)
            t4.append((wall_clock.perf_counter() - t0) * 1000.0)

            t0 = wall_clock.perf_counter()
            s5.predict_skin(fr)
            t5.append((wall_clock.perf_counter() - t0) * 1000.0)
    finally:
        s4.close()

    return {
        "frames_measured": len(t4),
        "s4_every1_median_ms": float(np.median(t4)),
        "s4_every1_mean_ms": float(np.mean(t4)),
        "s4_every1_p95_ms": float(np.percentile(t4, 95)),
        "s4_every5_amortized_median_ms": float(np.median(t4) / 5.0),
        "s4_every5_amortized_mean_ms": float(np.mean(t4) / 5.0),
        "s5_every1_median_ms": float(np.median(t5)),
        "s5_every1_mean_ms": float(np.mean(t5)),
        "s5_every1_p95_ms": float(np.percentile(t5, 95)),
        "s5_every5_amortized_median_ms": float(np.median(t5) / 5.0),
        "s5_every5_amortized_mean_ms": float(np.mean(t5) / 5.0),
    }
