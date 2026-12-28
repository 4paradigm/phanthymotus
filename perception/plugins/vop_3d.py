#!/usr/bin/env python3
"""
plugins/vop_3d.py — Pure-NumPy 3D localization helpers for VOP.

Decodes aligned `image/depth-zlib` maps (640x480 little-endian uint16 mm),
validates `motus.camera/1` intrinsics (with `_rescale_K` when resolutions
differ), resolves `base_link <- camera_optical_frame` transforms from dynamic
`motus.camera_mount/1` topics, static `extrinsic` declarations, or ROS 2 `/tf`,
and back-projects eroded segmentation masks into `base_link` coordinates.

Strictly fail-closed: any missing or stale input, invalid matrix, missing K,
mismatched camera ID, or insufficient valid depth returns an explicit status
reason and no 3D pose.
"""

from __future__ import annotations

from collections import deque
import json
import math
import threading
from typing import Optional
import zlib

import numpy as np

from plugins.camera_info import SCHEMA as CAMERA_SCHEMA, _rescale_K, camera_id

DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
DEPTH_BYTES = DEPTH_WIDTH * DEPTH_HEIGHT * 2
DEPTH_FORMAT = "image/depth-zlib"

MOUNT_SCHEMA = "motus.camera_mount/1"
BASE_FRAME = "base_link"

DEFAULT_SYNC_TOLERANCE_MS = 100.0
MIN_DEPTH_M = 0.1
MAX_DEPTH_M = 10.0
MIN_VALID_DEPTH_PIXELS = 15


class DepthDecodeError(ValueError):
    """Raised when an `image/depth-zlib` payload is malformed."""


def decode_depth_zlib(payload: bytes) -> np.ndarray:
    """Decode `image/depth-zlib` into a (480, 640) float32 array in metres.

    Zero millimetres means "no reading" and is mapped to `np.nan`.
    """
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(payload, DEPTH_BYTES + 1)
    except (zlib.error, TypeError) as exc:
        raise DepthDecodeError(f"invalid zlib depth payload: {exc}") from exc

    if (len(raw) != DEPTH_BYTES or not decoder.eof
            or decoder.unconsumed_tail or decoder.unused_data):
        raise DepthDecodeError(
            f"expected {DEPTH_BYTES} bytes ({DEPTH_WIDTH}x{DEPTH_HEIGHT} uint16), "
            f"got {len(raw)}"
        )

    mm = np.frombuffer(raw, dtype="<u2").reshape(DEPTH_HEIGHT, DEPTH_WIDTH)
    metres = mm.astype(np.float32) / 1000.0
    metres[mm == 0] = np.nan
    return metres


def stamp_to_ns(header) -> Optional[int]:
    """Extract capture timestamp in nanoseconds from a ROS header, or None."""
    if header is None:
        return None
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is None or nanosec is None:
        return None
    try:
        ns = int(sec) * 1_000_000_000 + int(nanosec)
    except (TypeError, ValueError):
        return None
    return ns if ns > 0 else None


def validate_rigid_matrix(matrix) -> Optional[np.ndarray]:
    """Validate a 4x4 rigid SE(3) matrix, returning float64 ndarray or None."""
    try:
        mat = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        return None
    if not np.allclose(mat[3], (0.0, 0.0, 0.0, 1.0), atol=1e-5):
        return None
    rot = mat[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4):
        return None
    if not math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-4):
        return None
    return mat


def matrix_from_translation_quat(translation, quat_xyzw) -> Optional[np.ndarray]:
    """Build and validate a 4x4 SE(3) matrix from [tx,ty,tz] and [qx,qy,qz,qw]."""
    try:
        t = np.asarray(translation, dtype=np.float64)
        q = np.asarray(quat_xyzw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if t.shape != (3,) or q.shape != (4,):
        return None
    if not (np.isfinite(t).all() and np.isfinite(q).all()):
        return None
    norm = float(np.linalg.norm(q))
    if norm < 1e-6:
        return None
    qx, qy, qz, qw = q / norm
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    mat[0, 1] = 2.0 * (qx * qy - qz * qw)
    mat[0, 2] = 2.0 * (qx * qz + qy * qw)
    mat[1, 0] = 2.0 * (qx * qy + qz * qw)
    mat[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    mat[1, 2] = 2.0 * (qy * qz - qx * qw)
    mat[2, 0] = 2.0 * (qx * qz - qy * qw)
    mat[2, 1] = 2.0 * (qy * qz + qx * qw)
    mat[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    mat[:3, 3] = t
    return validate_rigid_matrix(mat)


def _invert_rigid(mat: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    rot_t = mat[:3, :3].T
    inv[:3, :3] = rot_t
    inv[:3, 3] = -(rot_t @ mat[:3, 3])
    return inv


def resolve_intrinsics(
    rgb_cam: dict,
    depth_cam: dict,
    depth_shape: tuple[int, int],
) -> tuple[Optional[tuple[float, float, float, float]], Optional[str]]:
    """Resolve (fx, fy, cx, cy) at `depth_shape`=(height, width), fail-closed.

    Never estimates or invents K. Rescales K via `camera_info._rescale_K` when
    the declared resolution differs from `depth_shape`.
    """
    rgb_id = camera_id(rgb_cam)
    depth_id = camera_id(depth_cam)
    if rgb_id and depth_id and rgb_id != depth_id:
        return None, "camera_id_mismatch"

    depth_h, depth_w = int(depth_shape[0]), int(depth_shape[1])
    if depth_h <= 0 or depth_w <= 0:
        return None, "invalid_depth_shape"

    chosen = None
    for candidate in (depth_cam, rgb_cam):
        if isinstance(candidate, dict) and candidate.get("K") is not None:
            schema = candidate.get("schema")
            if schema and schema != CAMERA_SCHEMA:
                continue
            chosen = candidate
            break
    if chosen is None:
        return None, "missing_intrinsics"

    K = chosen.get("K")
    decl_w, decl_h = chosen.get("width"), chosen.get("height")
    if not (decl_w and decl_h):
        return None, "missing_intrinsics"
    if (int(decl_w), int(decl_h)) != (depth_w, depth_h):
        K = _rescale_K(K, (decl_w, decl_h), (depth_w, depth_h))
    if not (isinstance(K, (list, tuple)) and len(K) == 9):
        return None, "missing_intrinsics"
    try:
        vals = [float(v) for v in K]
    except (TypeError, ValueError):
        return None, "missing_intrinsics"
    if not all(math.isfinite(v) for v in vals):
        return None, "missing_intrinsics"
    fx, fy, cx, cy = vals[0], vals[4], vals[2], vals[5]
    if fx <= 0.0 or fy <= 0.0 or abs(vals[8] - 1.0) > 1e-4:
        return None, "missing_intrinsics"
    return (fx, fy, cx, cy), None


def _parse_static_extrinsic(ext: dict) -> Optional[np.ndarray]:
    """Parse a static extrinsic dict declaring `base_link <- camera`."""
    if not isinstance(ext, dict):
        return None
    parent = ext.get("parent_frame")
    if parent and parent != BASE_FRAME:
        return None
    direction = ext.get("transform_direction")
    if direction and direction != "body_from_camera":
        return None
    unit = ext.get("length_unit")
    if unit and unit != "m":
        return None
    if "matrix" in ext and ext["matrix"] is not None:
        return validate_rigid_matrix(ext["matrix"])
    if "translation" in ext and ("rotation_xyzw" in ext or "quaternion" in ext):
        quat = ext.get("rotation_xyzw", ext.get("quaternion"))
        return matrix_from_translation_quat(ext["translation"], quat)
    return None


def extract_mount_spec(rgb_cam: dict, depth_cam: dict) -> dict:
    """Inspect camera_info declarations for dynamic mount, static extrinsic, or TF frame."""
    cams = [c for c in (depth_cam, rgb_cam) if isinstance(c, dict) and c]

    # 1. Dynamic or static `motus.camera_mount/1` declaration.
    for cam in cams:
        vendor = cam.get("vendor") if isinstance(cam.get("vendor"), dict) else {}
        mount = vendor.get("body_mount") or cam.get("body_mount")
        if not isinstance(mount, dict) or mount.get("schema") != MOUNT_SCHEMA:
            continue
        if (mount.get("parent_frame") != BASE_FRAME
                or mount.get("transform_direction") != "body_from_camera"
                or mount.get("length_unit", "m") != "m"):
            continue
        topic = mount.get("topic")
        mode = mount.get("mode") or "dynamic"
        if isinstance(topic, str) and topic.startswith("/"):
            return {"kind": "mount_topic", "topic": topic, "mode": mode, "spec": dict(mount)}
        if mode == "static" and mount.get("matrix") is not None:
            mat = validate_rigid_matrix(mount["matrix"])
            if mat is not None:
                return {"kind": "static_matrix", "matrix": mat, "tag": "static"}
            return {"kind": "invalid_static", "reason": "invalid_mount_matrix"}

    # 2. Static `extrinsic` declaration.
    for cam in cams:
        vendor = cam.get("vendor") if isinstance(cam.get("vendor"), dict) else {}
        ext = cam.get("extrinsic") or vendor.get("extrinsic")
        if isinstance(ext, dict):
            mat = _parse_static_extrinsic(ext)
            if mat is not None:
                return {"kind": "static_matrix", "matrix": mat, "tag": "static"}
            return {"kind": "invalid_static", "reason": "invalid_mount_matrix"}

    # 3. Optical frame ID for ROS 2 `/tf` / `/tf_static` fallback.
    for cam in cams:
        vendor = cam.get("vendor") if isinstance(cam.get("vendor"), dict) else {}
        frame_id = vendor.get("frame_id") or cam.get("frame_id")
        if isinstance(frame_id, str) and frame_id.strip():
            return {"kind": "tf", "camera_frame": frame_id.strip().lstrip("/")}

    return {"kind": "tf", "camera_frame": ""}


class MountBuffer:
    """Thread-safe buffer of `motus.camera_mount/1` packets."""

    def __init__(self, maxlen: int = 64):
        self._lock = threading.Lock()
        self._samples: deque[tuple[int, str, Optional[np.ndarray], Optional[str]]] = deque(maxlen=maxlen)

    def push_json(self, raw_json: str) -> None:
        try:
            packet = json.loads(raw_json)
        except (ValueError, TypeError):
            return
        if not isinstance(packet, dict) or packet.get("schema") != MOUNT_SCHEMA:
            return
        if (packet.get("parent_frame") != BASE_FRAME
                or packet.get("transform_direction") != "body_from_camera"
                or packet.get("length_unit", "m") != "m"):
            return
        mode = packet.get("mode", "dynamic")
        stamp_ns = packet.get("stamp_ns")
        if mode == "static":
            if stamp_ns is None:
                stamp_ns = 0
            elif type(stamp_ns) is not int or stamp_ns < 0:
                return
        else:
            if type(stamp_ns) is not int or stamp_ns <= 0:
                return

        status = str(packet.get("status") or "unavailable")
        mat = validate_rigid_matrix(packet.get("matrix")) if status == "available" else None
        reason = packet.get("reason")
        if status == "available" and mat is None:
            status = "invalid_matrix"
        with self._lock:
            self._samples.append((stamp_ns, status, mat, reason))

    def lookup(
        self,
        target_stamp_ns: int,
        *,
        mode: str = "dynamic",
        tolerance_ns: int = int(DEFAULT_SYNC_TOLERANCE_MS * 1_000_000),
        extra_stamp_ns: Optional[int] = None,
    ) -> tuple[Optional[np.ndarray], Optional[str]]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return None, "missing_mount"
        if mode == "static":
            _, status, mat, _ = samples[-1]
            if status == "invalid_matrix":
                return None, "invalid_mount_matrix"
            if status != "available" or mat is None:
                return None, "mount_unavailable"
            return mat, None

        best = min(samples, key=lambda item: abs(item[0] - target_stamp_ns))
        stamp_ns, status, mat, _ = best
        if abs(stamp_ns - target_stamp_ns) > tolerance_ns:
            return None, "mount_timestamp_mismatch"
        if extra_stamp_ns is not None and abs(stamp_ns - extra_stamp_ns) > tolerance_ns:
            return None, "mount_timestamp_mismatch"
        if status == "invalid_matrix":
            return None, "invalid_mount_matrix"
        if status != "available" or mat is None:
            return None, "mount_unavailable"
        return mat, None


class TFBuffer:
    """Lightweight pure-Python `/tf` and `/tf_static` buffer for `base_link <- camera`."""

    def __init__(self, per_edge_maxlen: int = 32):
        self._lock = threading.Lock()
        self._per_edge_maxlen = per_edge_maxlen
        self._static: dict[tuple[str, str], np.ndarray] = {}
        self._dynamic: dict[tuple[str, str], deque[tuple[int, np.ndarray]]] = {}

    def push_tf_message(self, msg, *, is_static: bool = False) -> None:
        transforms = getattr(msg, "transforms", None) or ()
        for tf in transforms:
            header = getattr(tf, "header", None)
            parent = str(getattr(header, "frame_id", "") or "").strip().lstrip("/")
            child = str(getattr(tf, "child_frame_id", "") or "").strip().lstrip("/")
            if not parent or not child or parent == child:
                continue
            tr = getattr(tf, "transform", None)
            if tr is None:
                continue
            t = getattr(tr, "translation", None)
            r = getattr(tr, "rotation", None)
            if t is None or r is None:
                continue
            mat = matrix_from_translation_quat(
                (t.x, t.y, t.z), (r.x, r.y, r.z, r.w)
            )
            if mat is None:
                continue
            with self._lock:
                if is_static:
                    self._static[(parent, child)] = mat
                else:
                    stamp_ns = stamp_to_ns(header)
                    if stamp_ns is None:
                        continue
                    buf = self._dynamic.get((parent, child))
                    if buf is None:
                        buf = deque(maxlen=self._per_edge_maxlen)
                        self._dynamic[(parent, child)] = buf
                    buf.append((stamp_ns, mat))

    def lookup(
        self,
        parent_frame: str,
        child_frame: str,
        target_stamp_ns: int,
        tolerance_ns: int = int(DEFAULT_SYNC_TOLERANCE_MS * 1_000_000),
    ) -> tuple[Optional[np.ndarray], Optional[str]]:
        parent = parent_frame.strip().lstrip("/")
        child = child_frame.strip().lstrip("/")
        if not parent or not child:
            return None, "missing_mount"
        if parent == child:
            return np.eye(4, dtype=np.float64), None

        with self._lock:
            static_edges = dict(self._static)
            dynamic_edges = {k: list(v) for k, v in self._dynamic.items()}

        # Build adjacency list: frame -> [(neighbor, is_static, forward_key, invert)]
        adj: dict[str, list[tuple[str, bool, tuple[str, str], bool]]] = {}
        for (p, c) in static_edges:
            adj.setdefault(p, []).append((c, True, (p, c), False))
            adj.setdefault(c, []).append((p, True, (p, c), True))
        for (p, c) in dynamic_edges:
            adj.setdefault(p, []).append((c, False, (p, c), False))
            adj.setdefault(c, []).append((p, False, (p, c), True))

        # BFS from parent to child.
        visited = {parent}
        queue_bfs: deque[tuple[str, list[tuple[bool, tuple[str, str], bool]]]] = deque([(parent, [])])
        path = None
        while queue_bfs:
            cur, steps = queue_bfs.popleft()
            for nxt, is_static, key, invert in adj.get(cur, ()):
                if nxt in visited:
                    continue
                new_steps = steps + [(is_static, key, invert)]
                if nxt == child:
                    path = new_steps
                    break
                visited.add(nxt)
                queue_bfs.append((nxt, new_steps))
            if path is not None:
                break

        if path is None:
            return None, "missing_mount"

        total = np.eye(4, dtype=np.float64)
        for is_static, key, invert in path:
            if is_static:
                edge_mat = static_edges[key]
            else:
                samples = dynamic_edges.get(key) or []
                if not samples:
                    return None, "missing_mount"
                best_ns, edge_mat = min(samples, key=lambda item: abs(item[0] - target_stamp_ns))
                if abs(best_ns - target_stamp_ns) > tolerance_ns:
                    return None, "mount_timestamp_mismatch"
            if invert:
                edge_mat = _invert_rigid(edge_mat)
            total = total @ edge_mat

        valid = validate_rigid_matrix(total)
        if valid is None:
            return None, "invalid_mount_matrix"
        return valid, None


def erode_mask_cross(mask: np.ndarray) -> np.ndarray:
    """1-pixel 4-connected binary erosion in pure NumPy to strip edge flying points."""
    if mask.ndim != 2 or mask.shape[0] < 3 or mask.shape[1] < 3:
        return np.zeros_like(mask, dtype=bool)
    m = mask.astype(bool, copy=False)
    out = np.zeros_like(m, dtype=bool)
    out[1:-1, 1:-1] = (
        m[1:-1, 1:-1]
        & m[:-2, 1:-1]
        & m[2:, 1:-1]
        & m[1:-1, :-2]
        & m[1:-1, 2:]
    )
    return out


def localize_object_3d(
    bbox_xyxy,
    rgb_shape: tuple[int, int],
    depth_m: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    body_from_camera: np.ndarray,
    depth_stamp_ns: int,
    *,
    mask_logit: Optional[np.ndarray] = None,
    mount_tag: str = "mount",
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    min_valid_pixels: int = MIN_VALID_DEPTH_PIXELS,
) -> tuple[Optional[dict], str]:
    """Compute robust 3D position and bounding size in `base_link`, fail-closed."""
    rgb_h, rgb_w = int(rgb_shape[0]), int(rgb_shape[1])
    depth_h, depth_w = int(depth_m.shape[0]), int(depth_m.shape[1])
    if rgb_h <= 0 or rgb_w <= 0 or depth_h <= 0 or depth_w <= 0:
        return None, "invalid_frame_shape"

    fx, fy, cx, cy = intrinsics
    sx = depth_w / float(rgb_w)
    sy = depth_h / float(rgb_h)

    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    dx1 = max(0, min(depth_w - 1, int(math.floor(x1 * sx))))
    dy1 = max(0, min(depth_h - 1, int(math.floor(y1 * sy))))
    dx2 = max(dx1 + 1, min(depth_w, int(math.ceil(x2 * sx))))
    dy2 = max(dy1 + 1, min(depth_h, int(math.ceil(y2 * sy))))

    roi_depth = depth_m[dy1:dy2, dx1:dx2]
    roi_h, roi_w = roi_depth.shape
    if roi_h < 3 or roi_w < 3:
        return None, "insufficient_depth_pixels"

    if mask_logit is not None and mask_logit.ndim == 2 and mask_logit.size > 0:
        mh, mw = mask_logit.shape
        my = np.clip(((np.arange(dy1, dy2) + 0.5) * mh / depth_h).astype(np.int32), 0, mh - 1)
        mx = np.clip(((np.arange(dx1, dx2) + 0.5) * mw / depth_w).astype(np.int32), 0, mw - 1)
        roi_mask = mask_logit[np.ix_(my, mx)] >= 0.0
        eroded = erode_mask_cross(roi_mask)
        mask_tag = "mask"
    else:
        eroded = np.zeros((roi_h, roi_w), dtype=bool)
        eroded[1:-1, 1:-1] = True
        mask_tag = "bbox"

    valid = (
        eroded
        & np.isfinite(roi_depth)
        & (roi_depth >= min_depth_m)
        & (roi_depth <= max_depth_m)
    )
    ys, xs = np.nonzero(valid)
    if ys.size < min_valid_pixels:
        return None, "insufficient_depth_pixels"

    z = roi_depth[ys, xs].astype(np.float64)
    u = (xs + dx1).astype(np.float64)
    v = (ys + dy1).astype(np.float64)

    # Trim depth outliers (10th-90th percentile) to suppress residual edge leaks.
    if z.size >= 20:
        lo, hi = np.percentile(z, (10.0, 90.0))
        keep = (z >= lo) & (z <= hi)
        if int(keep.sum()) >= min_valid_pixels:
            z, u, v = z[keep], u[keep], v[keep]

    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    pts_cam = np.column_stack((x_cam, y_cam, z))

    center_cam = np.median(pts_cam, axis=0)
    rot = body_from_camera[:3, :3]
    trans = body_from_camera[:3, 3]
    center_base = rot @ center_cam + trans
    pts_base = pts_cam @ rot.T + trans

    size_base = np.percentile(pts_base, 95.0, axis=0) - np.percentile(pts_base, 5.0, axis=0)
    if not (np.isfinite(center_base).all() and np.isfinite(size_base).all()):
        return None, "non_finite_pose"

    return {
        "position_in_base_m": [round(float(val), 4) for val in center_base],
        "size_m": [round(float(max(0.0, val)), 4) for val in size_base],
        "frame": "base",
        "depth_stamp_ms": int(depth_stamp_ns // 1_000_000),
        "pose_3d_source": f"depth_{mask_tag}_{mount_tag}",
        "pose_3d_status": "ok",
    }, "ok"
