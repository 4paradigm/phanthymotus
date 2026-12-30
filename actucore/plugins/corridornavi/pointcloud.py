"""Point-cloud decoding and body-frame normalization for `corridornavi`.

ROS-free pure NumPy module. Consumes the Motus `sensor/pointcloud` binary
payload (`std_msgs/UInt8MultiArray`):

  Standard layout: ``<u32 point_step><u32 total_points><raw PointCloud2 bytes>``
  where the first 12 bytes of each record are little-endian ``<f32 x, y, z>``.
  Real 3D Livox PointCloud2 frames (e.g. Unitree G1 Mid-360, measured
  ``point_step = 22``) are not 4-byte aligned, so records are sliced by raw
  byte stride.

  Legacy fallback: when ``first_u32 >= 256``, falls back to the legacy
  ``<u32 count><N * 16B>`` layout matching ``agent-core/web/js/renderers/pointcloud.js``.

Fail-closed frame policy:
  When the upstream card declares a verified 3D ``motus.scan/1`` interface
  (via Agent Core ``scan_info``), its frame and optional ``mount_to_base``
  transform are used directly. Otherwise an explicit ``frame_preset`` MUST be
  selected (default is empty ``""`` so an unconfigured non-G1 robot fails
  closed at start instead of silently inverting Z).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable

import numpy as np


def _map_g1_inverted(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return x, y, -z


def _map_go2_renderer(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return -x, y, -z


def _map_as2w_renderer(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return y, -z, -x


def _map_ros_rep103(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return x, y, z


FRAME_PRESETS: dict[
    str,
    Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
] = {
    "g1_inverted": _map_g1_inverted,
    "go2_renderer": _map_go2_renderer,
    "as2w_renderer": _map_as2w_renderer,
    "ros_rep103": _map_ros_rep103,
}

# Empty default enforces explicit operator selection (or verified `motus.scan/1`).
DEFAULT_FRAME_PRESET = ""
_MIN_3D_STEP = 12
_MAX_3D_STEP = 64
_LEGACY_MIN_COUNT = 256
_VERIFIED_MOUNT_SOURCES = ("measured", "chassis_sdk", "vendor-spec", "urdf")


def is_2d_scan_interface(scan_interface: dict | None) -> bool:
    """Return True if a `motus.scan/1` declaration describes a 2D planar/polar scan."""
    if not isinstance(scan_interface, dict) or not scan_interface:
        return False
    if scan_interface.get("dimensions") == 2 or scan_interface.get("is_3d") is False:
        return True
    for key in ("scan_type", "kind", "format", "mode"):
        val = str(scan_interface.get(key) or "").lower()
        if any(tok in val for tok in ("2d", "laser_scan", "polar", "planar")):
            return True
    # Polar laser-scan metadata (angle_min / angle_increment without 3D Z)
    return "angle_increment" in scan_interface and scan_interface.get("dimensions") != 3


def has_verified_scan_frame(scan_interface: dict | None) -> bool:
    """Whether `scan_interface` carries a verified 3D `motus.scan/1` body frame or mount."""
    if not isinstance(scan_interface, dict) or scan_interface.get("schema") != "motus.scan/1":
        return False
    if is_2d_scan_interface(scan_interface):
        return False
    frame_id = str(scan_interface.get("frame_id") or "")
    mount = scan_interface.get("mount_to_base")
    if not mount and frame_id in ("base_link", "base_footprint"):
        return True
    if not isinstance(mount, dict):
        return False
    if mount.get("source") not in _VERIFIED_MOUNT_SOURCES:
        return False
    return all(
        type(mount.get(k)) in (int, float) and math.isfinite(mount[k])
        for k in ("x", "y", "yaw")
    )


def _apply_scan_mount(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scan_interface: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply verified `motus.scan/1` planar `mount_to_base` transform into `base_link`."""
    frame_id = str(scan_interface.get("frame_id") or "")
    if frame_id in ("base_link", "base_footprint"):
        return x, y, z
    mount = scan_interface.get("mount_to_base") or {}
    mx = float(mount.get("x", 0.0))
    my = float(mount.get("y", 0.0))
    myaw = float(mount.get("yaw", 0.0))
    if mx == 0.0 and my == 0.0 and myaw == 0.0:
        return x, y, z
    c, s = math.cos(myaw), math.sin(myaw)
    bx = mx + c * x - s * y
    by = my + s * x + c * y
    return bx, by, z


def decode_pointcloud(
    raw: bytes | bytearray | memoryview,
    *,
    frame_preset: str = DEFAULT_FRAME_PRESET,
    scan_interface: dict | None = None,
    max_range_m: float = 15.0,
) -> tuple[np.ndarray | None, dict]:
    """Decode 3D `sensor/pointcloud` bytes into `(N, 3)` float32 body-frame XYZ.

    Returns ``(None, info)`` on malformed, 2D, unconfigured, or truncated payloads.
    """
    if is_2d_scan_interface(scan_interface):
        return None, {"error": "2D scan_interface is not supported for 3D corridor wall fitting"}

    verified_scan = has_verified_scan_frame(scan_interface)
    mapper = FRAME_PRESETS.get(frame_preset) if frame_preset else None
    if not verified_scan:
        if not frame_preset:
            return None, {"error": "cloud_frame_preset is unset and no verified motus.scan/1 was declared"}
        if mapper is None:
            return None, {"error": f"unknown frame_preset: {frame_preset!r}"}

    if not raw or len(raw) < 12:
        return None, {"error": "empty or truncated header"}

    buf = memoryview(raw)
    first_u32 = struct.unpack_from("<I", buf, 0)[0]

    if _MIN_3D_STEP <= first_u32 <= _MAX_3D_STEP:
        point_step = int(first_u32)
        total_points = int(struct.unpack_from("<I", buf, 4)[0])
        offset = 8
        layout = "standard"
    elif first_u32 >= _LEGACY_MIN_COUNT:
        point_step = 16
        total_points = int(first_u32)
        offset = 4
        layout = "legacy"
    else:
        return None, {
            "error": (
                f"unsupported point_step={first_u32} "
                f"(expected 3D pointcloud stride {_MIN_3D_STEP}..{_MAX_3D_STEP} bytes)"
            )
        }

    if total_points <= 0:
        return np.empty((0, 3), dtype=np.float32), {
            "layout": layout,
            "point_step": point_step,
            "total_points": 0,
            "valid_points": 0,
        }

    expected_bytes = offset + total_points * point_step
    if len(buf) < expected_bytes:
        return None, {
            "error": (
                f"truncated payload: got {len(buf)} bytes, "
                f"expected >= {expected_bytes} (step={point_step}, n={total_points})"
            )
        }

    # Byte-strided slice handles unaligned steps (e.g. Livox Mid-360 step=22).
    raw_u8 = np.frombuffer(
        buf, dtype=np.uint8, count=total_points * point_step, offset=offset
    ).reshape(total_points, point_step)
    xyz_raw = np.frombuffer(
        np.ascontiguousarray(raw_u8[:, :12]), dtype="<f4"
    ).reshape(total_points, 3)

    finite = np.isfinite(xyz_raw).all(axis=1)
    if not np.any(finite):
        return np.empty((0, 3), dtype=np.float32), {
            "layout": layout,
            "point_step": point_step,
            "total_points": total_points,
            "valid_points": 0,
        }

    x0 = xyz_raw[finite, 0]
    y0 = xyz_raw[finite, 1]
    z0 = xyz_raw[finite, 2]

    if verified_scan:
        assert isinstance(scan_interface, dict)
        xb, yb, zb = _apply_scan_mount(x0, y0, z0, scan_interface)
        frame_source = "motus.scan/1"
    else:
        assert mapper is not None
        xb, yb, zb = mapper(x0, y0, z0)
        frame_source = frame_preset

    if max_range_m > 0.0:
        r2 = xb * xb + yb * yb + zb * zb
        in_range = (r2 > 1e-6) & (r2 <= max_range_m * max_range_m)
        xb, yb, zb = xb[in_range], yb[in_range], zb[in_range]

    xyz_body = np.column_stack((xb, yb, zb)).astype(np.float32, copy=False)
    return xyz_body, {
        "layout": layout,
        "point_step": point_step,
        "total_points": total_points,
        "valid_points": int(xyz_body.shape[0]),
        "frame_source": frame_source,
    }


def slice_xy(
    xyz_body: np.ndarray,
    *,
    z_min_m: float,
    z_max_m: float,
    self_radius_m: float = 0.30,
) -> np.ndarray:
    """Filter `(N, 3)` body-frame points by height band and radial self-filter."""
    if xyz_body is None or xyz_body.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    z = xyz_body[:, 2]
    r2 = xyz_body[:, 0] * xyz_body[:, 0] + xyz_body[:, 1] * xyz_body[:, 1]
    mask = (z >= z_min_m) & (z <= z_max_m) & (r2 >= self_radius_m * self_radius_m)
    if not np.any(mask):
        return np.empty((0, 2), dtype=np.float32)
    return xyz_body[mask, :2]
