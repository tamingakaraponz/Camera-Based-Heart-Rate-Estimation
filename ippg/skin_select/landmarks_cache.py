"""Round 3 helper: 3D landmark + ROI bounding-box cache and Wong-style F4 surface angle filter.

Does NOT modify or overwrite the existing Step 1 caches in outputs/skin_select/cache/.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time as wall_clock

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ippg_v2_refactored as core  # noqa: E402

from .cache import ROI_NAMES, ROI_SIZE  # noqa: E402

DEFAULT_F4_MAX_ANGLE_DEG = 60.0
_NUM_LANDMARKS = 478


def face_mesh_triangles() -> np.ndarray:
    """Return unique (a, b, c) landmark triangles from MediaPipe Face Mesh tesselation."""

    conns = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    adj: dict[int, set[int]] = {}
    for edge in conns:
        adj.setdefault(edge.start, set()).add(edge.end)
        adj.setdefault(edge.end, set()).add(edge.start)
    tris: set[tuple[int, int, int]] = set()
    for a, nbrs in adj.items():
        for b in nbrs:
            if b <= a:
                continue
            for c in nbrs & adj[b]:
                if c > b:
                    tris.add((a, b, c))
    return np.array(sorted(tris), dtype=np.int32)


def build_landmark_cache(
    video_path: Path,
    out_path: Path,
    progress_every: int = 500,
) -> Path:
    """Track 3D MediaPipe landmarks and ROI boxes for every frame and save to a new .npz."""

    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = core.IPPGConfig(show_preview=False)
    project_root = Path(__file__).resolve().parents[2]
    model_path = project_root / "models" / "face_landmarker.task"
    if not model_path.is_file():
        raise FileNotFoundError(f"Face Landmarker model not found: {model_path}")

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=config.face_detection_confidence,
        min_face_presence_confidence=config.face_presence_confidence,
        min_tracking_confidence=config.face_tracking_confidence,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        landmarker.close()
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    landmarks_list: list[np.ndarray] = []
    boxes_list: list[np.ndarray] = []
    found_list: list[bool] = []
    smoothed_3d: np.ndarray | None = None
    last_ts = -1
    frame_hw: tuple[int, int] | None = None
    roi_landmark_sets = (
        core.FOREHEAD_LANDMARKS,
        core.LEFT_CHEEK_LANDMARKS,
        core.RIGHT_CHEEK_LANDMARKS,
    )

    index = 0
    started = wall_clock.time()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            fh, fw = frame.shape[:2]
            frame_hw = (fh, fw)
            ts = max(int(round(index * 1000.0 / fps)), last_ts + 1)
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                ts,
            )
            if not res.face_landmarks:
                smoothed_3d = None
                found_list.append(False)
                landmarks_list.append(np.zeros((_NUM_LANDMARKS, 3), dtype=np.float32))
                boxes_list.append(np.zeros((3, 4), dtype=np.int32))
            else:
                pts3d = np.array(
                    [
                        [
                            np.clip(lm.x * fw, 0, fw - 1),
                            np.clip(lm.y * fh, 0, fh - 1),
                            lm.z * fw,
                        ]
                        for lm in res.face_landmarks[0]
                    ],
                    dtype=np.float32,
                )
                if smoothed_3d is None or smoothed_3d.shape != pts3d.shape:
                    smoothed_3d = pts3d
                else:
                    a = config.landmark_ema_alpha
                    smoothed_3d = a * pts3d + (1.0 - a) * smoothed_3d

                int_xy = np.rint(smoothed_3d[:, :2]).astype(np.int32)
                roi_boxes = []
                empty_poly = False
                for idx_set in roi_landmark_sets:
                    mask = np.zeros((fh, fw), dtype=np.uint8)
                    cv2.fillPoly(mask, [int_xy[idx_set]], 255)
                    try:
                        _, _, box = core._crop_from_geometry(frame, mask)
                        roi_boxes.append(box)
                    except ValueError:
                        empty_poly = True
                        break

                if empty_poly:
                    found_list.append(False)
                    landmarks_list.append(np.zeros((_NUM_LANDMARKS, 3), dtype=np.float32))
                    boxes_list.append(np.zeros((3, 4), dtype=np.int32))
                else:
                    found_list.append(True)
                    # Pad/trim to _NUM_LANDMARKS if needed
                    if smoothed_3d.shape[0] != _NUM_LANDMARKS:
                        padded = np.zeros((_NUM_LANDMARKS, 3), dtype=np.float32)
                        k = min(_NUM_LANDMARKS, smoothed_3d.shape[0])
                        padded[:k] = smoothed_3d[:k]
                        landmarks_list.append(padded)
                    else:
                        landmarks_list.append(smoothed_3d.copy())
                    boxes_list.append(np.array(roi_boxes, dtype=np.int32))

            index += 1
            if progress_every and index % progress_every == 0:
                print(f"  landmarks {index}/{total_frames}", flush=True)
    finally:
        capture.release()
        landmarker.close()

    np.savez_compressed(
        out_path,
        landmarks=np.stack(landmarks_list).astype(np.float32),
        boxes=np.stack(boxes_list).astype(np.int32),
        found=np.array(found_list, dtype=bool),
        frame_hw=np.array(frame_hw or (0, 0), dtype=np.int32),
        fps=np.array(fps, dtype=np.float64),
    )
    print(f"Landmark cache saved: {out_path} ({index} frames, {wall_clock.time()-started:.1f}s)")
    return out_path


def load_landmark_cache(path: Path) -> dict:
    with np.load(path) as stored:
        return {k: stored[k] for k in stored.files}


def triangle_angles_deg(landmarks_3d: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Angle (deg) between each 3D triangle normal and camera optical axis (0, 0, -1).

    ``landmarks_3d`` has shape [N, L, 3] (or [L, 3]) in consistent pixel units.
    Returns [N, T] (or [T]) in [0, 90].
    """

    pts = np.asarray(landmarks_3d, dtype=np.float32)
    single = pts.ndim == 2
    if single:
        pts = pts[None, ...]
    verts = pts[:, triangles, :]  # [N, T, 3, 3]
    v1 = verts[:, :, 1] - verts[:, :, 0]
    v2 = verts[:, :, 2] - verts[:, :, 0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=2)
    cos_theta = np.where(norms > 1e-8, np.abs(normals[:, :, 2]) / np.maximum(norms, 1e-8), 0.0)
    angles = np.degrees(np.arccos(np.clip(cos_theta, 0.0, 1.0)))
    return angles[0] if single else angles


def f4_real_masks(
    cache: dict,
    geom3d: dict,
    max_angle_deg: float = DEFAULT_F4_MAX_ANGLE_DEG,
    triangles: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Wong-style surface orientation filter: True where pixel tilts > ``max_angle_deg``."""

    if triangles is None:
        triangles = face_mesh_triangles()
    landmarks = geom3d["landmarks"]
    boxes = geom3d["boxes"]
    found = cache["found"].astype(bool) & geom3d["found"].astype(bool)
    n = found.size
    angles_all = triangle_angles_deg(landmarks, triangles)  # [N, T]

    out: dict[str, np.ndarray] = {}
    for roi_idx, name in enumerate(ROI_NAMES):
        w_out, h_out = ROI_SIZE[name]
        removed = np.zeros((n, h_out, w_out), dtype=bool)
        for i in np.flatnonzero(found):
            left, top, right, bottom = boxes[i, roi_idx]
            if right <= left or bottom <= top:
                continue
            sx = w_out / float(right - left)
            sy = h_out / float(bottom - top)
            tri_xy = np.empty((triangles.shape[0], 3, 2), dtype=np.float32)
            tri_xy[:, :, 0] = (landmarks[i, triangles, 0] - left) * sx
            tri_xy[:, :, 1] = (landmarks[i, triangles, 1] - top) * sy
            overlap = (
                (tri_xy[:, :, 0].max(axis=1) >= -2)
                & (tri_xy[:, :, 0].min(axis=1) <= w_out + 2)
                & (tri_xy[:, :, 1].max(axis=1) >= -2)
                & (tri_xy[:, :, 1].min(axis=1) <= h_out + 2)
            )
            angle_map = np.full((h_out, w_out), np.nan, dtype=np.float32)
            frame_angles = angles_all[i]
            for t_idx in np.flatnonzero(overlap):
                cv2.fillConvexPoly(
                    angle_map,
                    np.rint(tri_xy[t_idx]).astype(np.int32),
                    float(frame_angles[t_idx]),
                )
            removed[i] = np.isfinite(angle_map) & (angle_map > max_angle_deg)
        out[name] = removed
    return out


def time_f4_real(cache: dict, geom3d: dict, frames: int = 300, max_angle_deg: float = DEFAULT_F4_MAX_ANGLE_DEG) -> float:
    """Measure CPU ms/frame for F4 real surface orientation filtering."""

    triangles = face_mesh_triangles()
    k = min(frames, int(cache["time"].size))
    sub_cache = {"found": cache["found"][:k]}
    sub_geom = {
        "landmarks": geom3d["landmarks"][:k],
        "boxes": geom3d["boxes"][:k],
        "found": geom3d["found"][:k],
    }
    t0 = wall_clock.perf_counter()
    f4_real_masks(sub_cache, sub_geom, max_angle_deg=max_angle_deg, triangles=triangles)
    return (wall_clock.perf_counter() - t0) * 1000.0 / max(1, k)
