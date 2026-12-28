#!/usr/bin/env python3
"""
plugins/vop_3d.py — Pure-NumPy 3D localization helpers for VOP.

Decodes aligned `image/depth-zlib` maps (640x480 little-endian uint16 mm),
verifies RGB↔depth pixel alignment and `motus.camera/1` intrinsics (with
`_rescale_K` when resolutions differ), resolves `body_from_camera` transforms
from `motus.camera_mount/1` topics or static `extrinsic` declarations, and
back-projects eroded segmentation masks into the robot base frame.

Strictly fail-closed: any missing or stale input, unregistered depth, invalid
matrix, missing K, mismatched camera ID / epoch / clock domain, or insufficient
valid depth returns an explicit status reason and no 3D pose.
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
SUPPORTED_PARENT_FRAMES = ("base_link", "base_footprint")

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


def check_depth_alignment(rgb_cam: dict, depth_cam: dict) -> Optional[str]:
    """Verify RGB↔depth pixel registration is explicitly declared; fail-closed otherwise."""
    if not isinstance(depth_cam, dict) or not depth_cam:
        return "depth_not_registered_to_color"

    vendor = depth_cam.get("vendor") if isinstance(depth_cam.get("vendor"), dict) else {}

    # Reject explicit non-registration or unverified flags first.
    if vendor.get("aligned_to_rgb") is False or vendor.get("depth_aligned_to_rgb") is False:
        return "depth_not_registered_to_color"
    reg_to_color = vendor.get("registration_to_color")
    if reg_to_color is not None and reg_to_color != "registered":
        return "depth_not_registered_to_color"
    if vendor.get("registration") == "unverified":
        return "depth_not_registered_to_color"

    # Reject non-zero pixel offset mappings (e.g. cropped/shifted RGB-to-depth)
    # rather than silently applying a scale-only ratio.
    mapping = vendor.get("rgb_pixel_mapping")
    if mapping is not None:
        if not isinstance(mapping, dict):
            return "unsupported_rgb_pixel_mapping"
        offset = mapping.get("offset")
        if offset is not None:
            try:
                if any(abs(float(v)) > 1e-6 for v in offset):
                    return "unsupported_rgb_pixel_mapping"
            except (TypeError, ValueError):
                return "unsupported_rgb_pixel_mapping"

    # Require positive proof of pixel alignment to color.
    pipeline = depth_cam.get("pipeline") or ()
    is_visual_depth = any("visual_depth" in str(stage) for stage in pipeline)
    if (vendor.get("aligned_to_rgb") is True
            or vendor.get("depth_aligned_to_rgb") is True
            or reg_to_color == "registered"
            or is_visual_depth):
        return None
    return "depth_not_registered_to_color"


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
    if not rgb_id or not depth_id or rgb_id != depth_id:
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


def _frame_origin(parent_frame: str, origin: Optional[str]) -> Optional[str]:
    if isinstance(origin, str) and origin.strip():
        return origin.strip()
    if parent_frame == "base_footprint":
        return "ground_projected"
    return None


def _parse_static_extrinsic(ext: dict) -> tuple[Optional[np.ndarray], str, Optional[str]]:
    """Parse a static extrinsic dict declaring `body_from_camera`."""
    if not isinstance(ext, dict):
        return None, "", None
    parent = ext.get("parent_frame") or "base_link"
    if parent not in SUPPORTED_PARENT_FRAMES:
        return None, "", None
    direction = ext.get("transform_direction")
    if direction and direction != "body_from_camera":
        return None, "", None
    unit = ext.get("length_unit")
    if unit and unit != "m":
        return None, "", None
    mat = None
    if "matrix" in ext and ext["matrix"] is not None:
        mat = validate_rigid_matrix(ext["matrix"])
    elif "translation" in ext and ("rotation_xyzw" in ext or "quaternion" in ext):
        quat = ext.get("rotation_xyzw", ext.get("quaternion"))
        mat = matrix_from_translation_quat(ext["translation"], quat)
    return mat, parent, _frame_origin(parent, ext.get("origin"))


def extract_mount_spec(rgb_cam: dict, depth_cam: dict) -> dict:
    """Inspect camera_info declarations for dynamic/static mount or static extrinsic."""
    cams = [c for c in (depth_cam, rgb_cam) if isinstance(c, dict) and c]

    # 1. Dynamic or static `motus.camera_mount/1` declaration.
    for cam in cams:
        vendor = cam.get("vendor") if isinstance(cam.get("vendor"), dict) else {}
        mount = vendor.get("body_mount") or cam.get("body_mount")
        if not isinstance(mount, dict) or mount.get("schema") != MOUNT_SCHEMA:
            continue
        parent = mount.get("parent_frame")
        if (parent not in SUPPORTED_PARENT_FRAMES
                or mount.get("transform_direction") != "body_from_camera"
                or mount.get("length_unit", "m") != "m"):
            continue
        vendor_frame = vendor.get("frame_id") or cam.get("frame_id")
        child_frame = mount.get("child_frame")
        if vendor_frame and child_frame and child_frame != vendor_frame:
            continue

        origin = _frame_origin(parent, mount.get("origin"))
        topic = mount.get("topic")
        mode = mount.get("mode") or "dynamic"
        if isinstance(topic, str) and topic.startswith("/"):
            epoch = mount.get("epoch") or ""
            version = mount.get("version") or ""
            clock_id = vendor.get("clock_id") or ""
            resolved_child = child_frame or vendor_frame or ""
            if mode != "static" and not all((resolved_child, epoch, version, clock_id)):
                continue
            expected = {
                "parent_frame": parent,
                "child_frame": resolved_child,
                "epoch": epoch,
                "version": version,
                "clock_id": clock_id,
                "mode": mode,
                "accuracy_validated": mount.get("accuracy_validated") is True,
            }
            return {
                "kind": "mount_topic",
                "topic": topic,
                "mode": mode,
                "parent_frame": parent,
                "frame_origin": origin,
                "expected": expected,
            }
        if mode == "static" and mount.get("matrix") is not None:
            mat = validate_rigid_matrix(mount["matrix"])
            if mat is not None:
                return {
                    "kind": "static_matrix",
                    "matrix": mat,
                    "tag": "static",
                    "parent_frame": parent,
                    "frame_origin": origin,
                    "accuracy_validated": mount.get("accuracy_validated") is True,
                }
            return {"kind": "invalid_static", "reason": "invalid_mount_matrix"}

    # 2. Static `extrinsic` declaration.
    for cam in cams:
        vendor = cam.get("vendor") if isinstance(cam.get("vendor"), dict) else {}
        ext = cam.get("extrinsic") or vendor.get("extrinsic")
        if isinstance(ext, dict):
            mat, parent, origin = _parse_static_extrinsic(ext)
            if mat is not None:
                return {
                    "kind": "static_matrix",
                    "matrix": mat,
                    "tag": "static",
                    "parent_frame": parent,
                    "frame_origin": origin,
                    "accuracy_validated": ext.get("accuracy_validated") is True,
                }
            return {"kind": "invalid_static", "reason": "invalid_mount_matrix"}

    return {"kind": "none"}


class MountBuffer:
    """Thread-safe buffer of `motus.camera_mount/1` packets validated against expected provenance."""

    def __init__(self, expected: Optional[dict] = None, maxlen: int = 64):
        self._lock = threading.Lock()
        self._expected = dict(expected or {})
        self._samples: deque[tuple[int, str, Optional[np.ndarray], Optional[str], bool]] = deque(maxlen=maxlen)

    def push_json(self, raw_json: str) -> None:
        try:
            packet = json.loads(raw_json)
        except (ValueError, TypeError):
            return
        if not isinstance(packet, dict) or packet.get("schema") != MOUNT_SCHEMA:
            return
        if (packet.get("parent_frame") not in SUPPORTED_PARENT_FRAMES
                or packet.get("transform_direction") != "body_from_camera"
                or packet.get("length_unit", "m") != "m"):
            return

        mode = packet.get("mode", self._expected.get("mode", "dynamic"))
        # Enforce provenance identity against the declared mount contract.
        for key in ("parent_frame", "child_frame", "epoch", "version"):
            exp_val = self._expected.get(key)
            if mode != "static" and not exp_val:
                return
            if exp_val and packet.get(key) != exp_val:
                return
        exp_clock = self._expected.get("clock_id")
        if mode != "static":
            if not exp_clock or packet.get("clock_id") != exp_clock:
                return
            if packet.get("stamp_source") != "measurement":
                return
        elif exp_clock and "clock_id" in packet and packet.get("clock_id") != exp_clock:
            return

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
        validated = (
            self._expected.get("accuracy_validated") is True
            and packet.get("accuracy_validated") is True
        )
        if status == "available" and mat is None:
            status = "invalid_matrix"
        with self._lock:
            self._samples.append((stamp_ns, status, mat, reason, validated))

    def lookup(
        self,
        target_stamp_ns: int,
        *,
        mode: str = "dynamic",
        tolerance_ns: int = int(DEFAULT_SYNC_TOLERANCE_MS * 1_000_000),
        extra_stamp_ns: Optional[int] = None,
    ) -> tuple[Optional[np.ndarray], bool, Optional[str]]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return None, False, "missing_mount"
        if mode == "static":
            _, status, mat, _, validated = samples[-1]
            if status == "invalid_matrix":
                return None, False, "invalid_mount_matrix"
            if status != "available" or mat is None:
                return None, False, "mount_unavailable"
            return mat, validated, None

        best = min(samples, key=lambda item: abs(item[0] - target_stamp_ns))
        stamp_ns, status, mat, _, validated = best
        if abs(stamp_ns - target_stamp_ns) > tolerance_ns:
            return None, False, "mount_timestamp_mismatch"
        if extra_stamp_ns is not None and abs(stamp_ns - extra_stamp_ns) > tolerance_ns:
            return None, False, "mount_timestamp_mismatch"
        if status == "invalid_matrix":
            return None, False, "invalid_mount_matrix"
        if status != "available" or mat is None:
            return None, False, "mount_unavailable"
        return mat, validated, None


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
    body_from_camera: Optional[np.ndarray],
    depth_stamp_ns: int,
    *,
    mask_logit: Optional[np.ndarray] = None,
    mount_tag: str = "mount",
    parent_frame: str = "base_link",
    frame_origin: Optional[str] = None,
    camera_frame_id: str = "",
    mount_accuracy_validated: Optional[bool] = None,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    min_valid_pixels: int = MIN_VALID_DEPTH_PIXELS,
) -> tuple[Optional[dict], str]:
    """Compute robust 3D position and bounding size in base or camera frame, fail-closed.

    When `body_from_camera` is provided, transforms points into the robot base
    frame (`position_in_base_m`, `frame: "base"`). When `body_from_camera` is
    `None`, stays in the camera optical frame (`position_in_camera_m`,
    `frame: "camera"`).
    """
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

    if body_from_camera is None:
        size_cam = np.percentile(pts_cam, 95.0, axis=0) - np.percentile(pts_cam, 5.0, axis=0)
        if not (np.isfinite(center_cam).all() and np.isfinite(size_cam).all()):
            return None, "non_finite_pose"
        result = {
            "position_in_camera_m": [round(float(val), 4) for val in center_cam],
            "size_m": [round(float(max(0.0, val)), 4) for val in size_cam],
            "frame": "camera",
            "depth_stamp_ms": int(depth_stamp_ns // 1_000_000),
            "pose_3d_source": f"depth_{mask_tag}_camera",
            "pose_3d_status": "ok",
        }
        if camera_frame_id:
            result["camera_frame_id"] = camera_frame_id
        return result, "ok"

    rot = body_from_camera[:3, :3]
    trans = body_from_camera[:3, 3]
    center_base = rot @ center_cam + trans
    pts_base = pts_cam @ rot.T + trans

    size_base = np.percentile(pts_base, 95.0, axis=0) - np.percentile(pts_base, 5.0, axis=0)
    if not (np.isfinite(center_base).all() and np.isfinite(size_base).all()):
        return None, "non_finite_pose"

    result = {
        "position_in_base_m": [round(float(val), 4) for val in center_base],
        "size_m": [round(float(max(0.0, val)), 4) for val in size_base],
        "frame": "base",
        "parent_frame": parent_frame,
        "depth_stamp_ms": int(depth_stamp_ns // 1_000_000),
        "pose_3d_source": f"depth_{mask_tag}_{mount_tag}",
        "pose_3d_status": "ok",
    }
    if frame_origin:
        result["frame_origin"] = frame_origin
    if mount_accuracy_validated is not None:
        result["mount_accuracy_validated"] = bool(mount_accuracy_validated)
    return result, "ok"
