"""Point-cloud decoding and body-frame normalization for `corridornavi`.

ROS-free pure NumPy module. Consumes the Motus `sensor/pointcloud` binary
payload (`std_msgs/UInt8MultiArray`):

  Standard layout: ``<u32 point_step><u32 total_points><raw PointCloud2 bytes>``
  where the first 12 bytes of each record are little-endian ``<f32 x, y, z>``.
  Unlike 2D scan parsers that assume ``point_step % 4 == 0``, real 3D Livox
  PointCloud2 frames (e.g. Unitree G1 Mid-360, measured ``point_step = 22``)
  are not 4-byte aligned, so records are sliced by raw byte stride.

  Legacy fallback: when ``first_u32 >= 256``, falls back to the legacy
  ``<u32 count><N * 16B>`` layout matching ``agent-core/web/js/renderers/pointcloud.js``.

All valid points are transformed into a standard right-handed body frame:
  ``+X = forward``, ``+Y = left``, ``+Z = up`` (metres, centred at LiDAR origin).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable

import numpy as np


# Explicit frame presets for drivers whose `sensor/pointcloud` stream does not
# carry a self-describing coordinate header. Every preset maps raw `(x, y, z)`
# into standard body `(+X forward, +Y left, +Z up)`.
#
# Verified sources:
# - `g1_inverted`: phanthymotus-driver/unitree/g1/device.py & safety_harness.py
#   + 2026-12-28 live Shanghai 009 40 m recording (gravity-aligned, +Z down,
#   floor at z_body ≈ -1.12 m).
# - `go2_renderer`: unitree/go2/lidar.py & agent-core/web/js/renderers/pointcloud.js
#   (+X back, +Y left, +Z down -> (-x, y, -z)).
# - `as2w_renderer`: unitree/as2w/lidar.py (+X down, +Y front, +Z right -> (y, -z, -x)).
# - `ros_rep103`: standard ROS REP-103 `base_link` (+X front, +Y left, +Z up).
def _map_g1_inverted(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return x, y, -z


def _map_go2_renderer(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return -x, y, -z


def _map_as2w_renderer(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return y, -z, -x


def _map_ros_rep103(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    return x, y, z


FRAME_PRESETS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
    "g1_inverted": _map_g1_inverted,
    "go2_renderer": _map_go2_renderer,
    "as2w_renderer": _map_as2w_renderer,
    "ros_rep103": _map_ros_rep103,
}

DEFAULT_FRAME_PRESET = "g1_inverted"
_MAX_REASONABLE_STEP = 256
_VERIFIED_MOUNT_SOURCES = ("measured", "chassis_sdk", "vendor-spec", "urdf")


def _apply_scan_mount(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scan_interface: dict | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply optional `motus.scan/1` planar `mount_to_base` transform if declared."""
    if not isinstance(scan_interface, dict):
        return x, y, z
    if scan_interface.get("schema") != "motus.scan/1":
        return x, y, z
    frame_id = str(scan_interface.get("frame_id") or "")
    if frame_id in ("base_link", "base_footprint"):
        return x, y, z
    mount = scan_interface.get("mount_to_base")
    if not isinstance(mount, dict):
        return x, y, z
    if mount.get("source") not in _VERIFIED_MOUNT_SOURCES:
        return x, y, z
    try:
        mx = float(mount.get("x", 0.0))
        my = float(mount.get("y", 0.0))
        myaw = float(mount.get("yaw", 0.0))
    except (TypeError, ValueError):
        return x, y, z
    if not (math.isfinite(mx) and math.isfinite(my) and math.isfinite(myaw)):
        return x, y, z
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
    """Decode `sensor/pointcloud` bytes into `(N, 3)` float32 body-frame XYZ.

    Returns ``(None, info)`` on malformed or truncated payloads (fail-closed).
    """
    mapper = FRAME_PRESETS.get(frame_preset)
    if mapper is None:
        return None, {"error": f"unknown frame_preset: {frame_preset!r}"}

    if not raw or len(raw) < 12:
        return None, {"error": "empty or truncated header"}

    buf = memoryview(raw)
    first_u32 = struct.unpack_from("<I", buf, 0)[0]

    if 12 <= first_u32 < _MAX_REASONABLE_STEP:
        point_step = int(first_u32)
        total_points = int(struct.unpack_from("<I", buf, 4)[0])
        offset = 8
        layout = "standard"
    elif first_u32 >= _MAX_REASONABLE_STEP:
        # Legacy `[uint32 count][N * 16B]` layout
        point_step = 16
        total_points = int(first_u32)
        offset = 4
        layout = "legacy"
    else:
        return None, {"error": f"invalid point_step: {first_u32}"}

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

    # When a producer explicitly declares a verified `motus.scan/1` frame,
    # points follow ROS REP-103 and carry an optional mount transform.
    if (
        isinstance(scan_interface, dict)
        and scan_interface.get("schema") == "motus.scan/1"
    ):
        xb, yb, zb = _apply_scan_mount(x0, y0, z0, scan_interface)
    else:
        xb, yb, zb = mapper(x0, y0, z0)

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
        "frame_preset": frame_preset,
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
