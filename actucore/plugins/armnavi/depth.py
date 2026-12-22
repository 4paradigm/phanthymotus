"""Depth decoding and manipulation-grade target 3D sampling (ROS-free).

Supports `image/depth-zlib` (little-endian uint16 millimetres, 0 = invalid) at
standard 640x480 or any camera-declared `(width, height)`, plus uncompressed
`image/depth-z16`.

Zero always means "no reading", never "0 m". Every sampler returns `None` when
insufficient valid depth pixels exist inside the target box.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import zlib

import numpy as np

from .camera import Intrinsics, pixel_norm_to_camera_3d

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_PERCENTILE = 30.0
DEFAULT_INNER_CROP = 0.60
DEFAULT_MIN_VALID_RATIO = 0.08


class DepthError(ValueError):
    """Raised when a depth payload cannot be decoded."""


@dataclass(frozen=True)
class TargetDepthSample:
    """3D target reading in camera optical coordinates."""

    point_cam: np.ndarray            # (x, y, z) in camera optical frame (metres)
    depth_m: float                   # sampled surface depth along camera +Z
    extent_m: tuple[float, float]    # approximate (width_m, height_m) at depth
    valid_ratio: float               # fraction of inner-box pixels with valid depth
    center_norm: tuple[float, float] # (u_norm, v_norm) in [0, 1]


def decode_zlib(
    payload: bytes,
    *,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Decode `image/depth-zlib` into a `(H, W)` float32 array in metres (`nan` = invalid)."""
    try:
        raw = zlib.decompress(payload)
    except zlib.error as exc:
        raise DepthError(f"深度缓冲 zlib 解压失败：{exc}") from exc
    return decode_z16(raw, width=width, height=height)


def decode_z16(
    raw: bytes,
    *,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Decode raw little-endian uint16 mm buffer into `(H, W)` float32 metres (`nan` = invalid)."""
    w = int(width) if width and width > 0 else DEFAULT_WIDTH
    h = int(height) if height and height > 0 else DEFAULT_HEIGHT
    expected = w * h * 2
    if len(raw) != expected:
        # Also tolerate standard 640x480 when caller passed a different RGB size
        # without depth-specific dimensions.
        fallback = DEFAULT_WIDTH * DEFAULT_HEIGHT * 2
        if len(raw) == fallback:
            w, h = DEFAULT_WIDTH, DEFAULT_HEIGHT
        else:
            raise DepthError(
                f"深度图字节数不匹配：期望 {expected} ({w}x{h} uint16)，收到 {len(raw)}"
            )
    mm = np.frombuffer(raw, dtype="<u2").reshape(h, w)
    metres = mm.astype(np.float32) / 1000.0
    metres[mm == 0] = np.nan
    return metres


def _bbox_to_center_and_span(obj: dict) -> tuple[tuple[float, float, float, float], tuple[float, float]] | None:
    if not isinstance(obj, dict):
        return None
    bbox = obj.get("bbox_norm")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            vals = [float(b) for b in bbox]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        x1, y1, x2, y2 = vals
        x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
        return (x1, y1, x2, y2), (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    pos = obj.get("position")
    if pos is None:
        pos = [0.0, 0.0]
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        return None
    try:
        px, py = float(pos[0]), float(pos[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    u = max(0.0, min(1.0, (px + 1.0) * 0.5))
    v = max(0.0, min(1.0, (py + 1.0) * 0.5))
    half = 0.05
    return (max(0.0, u - half), max(0.0, v - half), min(1.0, u + half), min(1.0, v + half)), (u, v)


def sample_target(
    obj: dict,
    depth_m: np.ndarray,
    intrinsics: Intrinsics,
    *,
    min_depth_m: float = 0.12,
    max_depth_m: float = 3.0,
    percentile: float = DEFAULT_PERCENTILE,
    inner_crop_frac: float = DEFAULT_INNER_CROP,
    min_valid_ratio: float = DEFAULT_MIN_VALID_RATIO,
) -> TargetDepthSample | None:
    """Sample robust 3D object position in camera optical frame from VOP detection + depth map.

    Samples an inner crop of the detection box to suppress background/table
    corners, filters out-of-range and NaN pixels, and takes a lower-quartile
    depth so the foreground object surface is selected over background behind it.
    """
    if depth_m is None or depth_m.ndim != 2 or depth_m.size == 0:
        return None
    h, w = depth_m.shape
    intr = intrinsics.scaled_to(w, h)
    parsed_box = _bbox_to_center_and_span(obj)
    if parsed_box is None:
        return None
    (x1, y1, x2, y2), (cu, cv) = parsed_box

    bw = max(1e-4, x2 - x1)
    bh = max(1e-4, y2 - y1)
    crop = max(0.2, min(1.0, float(inner_crop_frac)))
    ix1 = cu - 0.5 * bw * crop
    ix2 = cu + 0.5 * bw * crop
    iy1 = cv - 0.5 * bh * crop
    iy2 = cv + 0.5 * bh * crop

    left = max(0, min(w - 1, int(ix1 * w)))
    right = max(left + 1, min(w, int(ix2 * w)))
    top = max(0, min(h - 1, int(iy1 * h)))
    bottom = max(top + 1, min(h, int(iy2 * h)))

    patch = depth_m[top:bottom, left:right]
    if patch.size == 0:
        return None
    mask = np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)
    valid = patch[mask]
    valid_ratio = float(valid.size) / float(patch.size)
    if valid.size == 0 or valid_ratio < min_valid_ratio:
        return None

    z_m = float(np.percentile(valid, percentile))
    point_cam = pixel_norm_to_camera_3d(cu, cv, z_m, intr)

    width_m = round(bw * w * z_m / intr.fx, 4)
    height_m = round(bh * h * z_m / intr.fy, 4)
    return TargetDepthSample(
        point_cam=point_cam,
        depth_m=round(z_m, 4),
        extent_m=(width_m, height_m),
        valid_ratio=round(valid_ratio, 3),
        center_norm=(cu, cv),
    )
