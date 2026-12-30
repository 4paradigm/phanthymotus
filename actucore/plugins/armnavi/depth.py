"""Depth decoding and manipulation-grade target 3D sampling (ROS-free).

Supports `image/depth-zlib` (zlib-compressed little-endian uint16 millimetres,
0 = invalid) at standard 640x480 or any camera-declared `(width, height)`.
(`image/depth-z16` as a wire format is retired in `phanthymotus-driver#419`;
`decode_z16` decodes the uncompressed uint16-mm buffer after zlib inflation.)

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
DEFAULT_MAX_FG_POINTS = 320


class DepthError(ValueError):
    """Raised when a depth payload cannot be decoded."""


@dataclass(frozen=True)
class ObjectGeometry3D:
    """Lightweight 3D principal-axis & extent summary from target foreground points."""

    major_axis_base: tuple[float, float, float]
    verticality: float                               # |major_axis_base.z| in [0, 1]
    elongation: float                                # sqrt(lambda_max / lambda_mid) >= 1.0
    extents_3d: tuple[float, float, float]           # robust (dx, dy, dz) spans in base frame
    closing_axis_base: tuple[float, float, float] | None = None
    height_above_table_m: float | None = None
    point_count: int = 0
    bounds_min_base: tuple[float, float, float] | None = None  # robust p05 [x, y, z] in base frame
    bounds_max_base: tuple[float, float, float] | None = None  # robust p95 [x, y, z] in base frame

    @property
    def lying_flat(self) -> bool:
        return self.verticality < 0.42 and self.elongation >= 1.50

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "major_axis_base": [round(float(v), 4) for v in self.major_axis_base],
            "verticality": round(float(self.verticality), 3),
            "elongation": round(float(self.elongation), 3),
            "extents_3d": [round(float(v), 4) for v in self.extents_3d],
            "lying_flat": bool(self.lying_flat),
            "point_count": int(self.point_count),
        }
        if self.closing_axis_base is not None:
            out["closing_axis_base"] = [round(float(v), 4) for v in self.closing_axis_base]
        if self.height_above_table_m is not None:
            out["height_above_table_m"] = round(float(self.height_above_table_m), 4)
        if self.bounds_min_base is not None:
            out["bounds_min_base"] = [round(float(v), 4) for v in self.bounds_min_base]
        if self.bounds_max_base is not None:
            out["bounds_max_base"] = [round(float(v), 4) for v in self.bounds_max_base]
        return out


@dataclass(frozen=True)
class TargetDepthSample:
    """3D target reading in camera optical coordinates."""

    point_cam: np.ndarray            # (x, y, z) in camera optical frame (metres)
    depth_m: float                   # sampled surface depth along camera +Z
    extent_m: tuple[float, float]    # approximate (width_m, height_m) at depth
    valid_ratio: float               # fraction of inner-box pixels with valid depth
    center_norm: tuple[float, float] # (u_norm, v_norm) in [0, 1]
    points_cam: np.ndarray | None = None  # optional (N, 3) foreground points in camera frame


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

    # Extract compact foreground 3D points inside the full detection box within a
    # tight depth slab around the sampled foreground surface (excludes far background
    # wall behind the object). Uniformly strided to <= DEFAULT_MAX_FG_POINTS so
    # downstream 3x3 PCA runs in < 0.3 ms on ARM CPUs.
    points_cam: np.ndarray | None = None
    f_left = max(0, min(w - 1, int(x1 * w)))
    f_right = max(f_left + 1, min(w, int(x2 * w)))
    f_top = max(0, min(h - 1, int(y1 * h)))
    f_bottom = max(f_top + 1, min(h, int(y2 * h)))
    full_patch = depth_m[f_top:f_bottom, f_left:f_right]
    if full_patch.size >= 16:
        z_lo = max(min_depth_m, z_m - 0.06)
        z_hi = min(max_depth_m, z_m + max(0.10, min(0.22, 0.8 * max(width_m, height_m) + 0.06)))
        fg_mask = np.isfinite(full_patch) & (full_patch >= z_lo) & (full_patch <= z_hi)
        ys, xs = np.nonzero(fg_mask)
        n_fg = int(ys.size)
        if n_fg >= 12:
            if n_fg > DEFAULT_MAX_FG_POINTS:
                idx = np.linspace(0, n_fg - 1, DEFAULT_MAX_FG_POINTS, dtype=np.int64)
                ys = ys[idx]
                xs = xs[idx]
            zs = full_patch[ys, xs].astype(np.float64)
            u_px = (xs + f_left).astype(np.float64)
            v_px = (ys + f_top).astype(np.float64)
            px = (u_px - intr.cx) * zs / intr.fx
            py = (v_px - intr.cy) * zs / intr.fy
            points_cam = np.column_stack((px, py, zs))

    return TargetDepthSample(
        point_cam=point_cam,
        depth_m=round(z_m, 4),
        extent_m=(width_m, height_m),
        valid_ratio=round(valid_ratio, 3),
        center_norm=(cu, cv),
        points_cam=points_cam,
    )


def estimate_object_geometry_3d(
    points_base: np.ndarray | None,
    *,
    table_z_m: float | None = None,
) -> ObjectGeometry3D | None:
    """Compute lightweight 3D PCA principal axis and spans from foreground points in `base`.

    Runs purely on NumPy (< 0.3 ms for ~300 points). Filters out points lying on the
    detected tabletop (`z <= table_z_m + 0.012`) when enough above-table points remain.
    """
    if points_base is None:
        return None
    pts = np.asarray(points_base, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 12:
        return None
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if pts.shape[0] < 12:
        return None

    if table_z_m is not None and math.isfinite(float(table_z_m)):
        above = pts[pts[:, 2] > float(table_z_m) + 0.012]
        if above.shape[0] >= 12:
            pts = above

    p05 = np.percentile(pts, 5.0, axis=0)
    p95 = np.percentile(pts, 95.0, axis=0)
    spans = np.maximum(0.0, p95 - p05)
    extents_3d = (float(spans[0]), float(spans[1]), float(spans[2]))

    height_above_table_m: float | None = None
    if table_z_m is not None and math.isfinite(float(table_z_m)):
        height_above_table_m = max(0.0, float(p95[2]) - float(table_z_m))

    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, pts.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # `eigh` returns eigenvalues in ascending order: index 2 is principal axis.
    lam_max = max(0.0, float(eigvals[2]))
    lam_mid = max(1e-7, float(eigvals[1]))
    elongation = math.sqrt(max(1.0, lam_max / lam_mid))
    major = eigvecs[:, 2].astype(np.float64)
    norm = float(np.linalg.norm(major))
    if norm < 1e-9:
        major = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        major = major / norm
    # Canonicalize sign so Z >= 0 (or X >= 0 when horizontal)
    if major[2] < -1e-6 or (abs(major[2]) <= 1e-6 and major[0] < 0.0):
        major = -major

    verticality = abs(float(major[2]))
    closing_axis_base: tuple[float, float, float] | None = None
    if verticality < 0.45 and elongation >= 1.45:
        hx, hy = float(major[0]), float(major[1])
        hnorm = math.hypot(hx, hy)
        if hnorm > 1e-4:
            # Horizontal closing axis perpendicular to the lying object's long axis
            cx, cy = -hy / hnorm, hx / hnorm
            if cx < 0.0 or (abs(cx) <= 1e-6 and cy < 0.0):
                cx, cy = -cx, -cy
            closing_axis_base = (cx, cy, 0.0)

    return ObjectGeometry3D(
        major_axis_base=(float(major[0]), float(major[1]), float(major[2])),
        verticality=verticality,
        elongation=elongation,
        extents_3d=extents_3d,
        closing_axis_base=closing_axis_base,
        height_above_table_m=height_above_table_m,
        point_count=int(pts.shape[0]),
        bounds_min_base=(float(p05[0]), float(p05[1]), float(p05[2])),
        bounds_max_base=(float(p95[0]), float(p95[1]), float(p95[2])),
    )


def compute_object_contact_faces(
    points_base: np.ndarray | None,
    center_base: np.ndarray | tuple[float, float, float],
    *,
    extent_2d: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Compute 3D bounding size, 2D yaw, and 5 standard contact faces (`left/right/front/back/top`)
    in the robot control frame.

    Uses robust 5th–95th percentile bounds of foreground 3D points when available,
    falling back smoothly to `extent_2d` centered at `center_base` when points are sparse.
    """
    c_in = np.asarray(center_base, dtype=np.float64).reshape(3)
    pts = (
        np.asarray(points_base, dtype=np.float64)
        if points_base is not None
        else np.empty((0, 3), dtype=np.float64)
    )
    if pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] >= 12:
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]
    else:
        pts = np.empty((0, 3), dtype=np.float64)

    yaw_deg = 0.0
    if pts.shape[0] >= 12:
        lo = np.percentile(pts, 5.0, axis=0)
        hi = np.percentile(pts, 95.0, axis=0)
        center = 0.5 * (lo + hi)
        size = np.maximum(hi - lo, 0.01)
        xy = pts[:, :2] - center[None, :2]
        cov = (xy.T @ xy) / max(1, pts.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if float(eigvals[1]) > 1e-7:
            principal = eigvecs[:, 1]
            yaw_deg = float(math.degrees(math.atan2(float(principal[1]), float(principal[0]))))
    else:
        w = max(0.02, float(extent_2d[0])) if extent_2d is not None else 0.06
        h = max(0.02, float(extent_2d[1])) if extent_2d is not None else 0.06
        center = c_in
        size = np.array([w, w, h], dtype=np.float64)
        lo = center - 0.5 * size
        hi = center + 0.5 * size

    def _face(pt: np.ndarray, normal: list[float]) -> dict[str, list[float]]:
        return {
            "point": [round(float(v), 4) for v in pt],
            "normal": normal,
        }

    faces = {
        "left": _face(np.array([center[0], hi[1], center[2]]), [0.0, 1.0, 0.0]),
        "right": _face(np.array([center[0], lo[1], center[2]]), [0.0, -1.0, 0.0]),
        "front": _face(np.array([lo[0], center[1], center[2]]), [-1.0, 0.0, 0.0]),
        "back": _face(np.array([hi[0], center[1], center[2]]), [1.0, 0.0, 0.0]),
        "top": _face(np.array([center[0], center[1], hi[2]]), [0.0, 0.0, 1.0]),
    }
    return {
        "size_m": [round(float(v), 4) for v in size],
        "yaw_deg": round(yaw_deg, 1),
        "faces_m": faces,
    }
