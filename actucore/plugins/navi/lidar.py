"""2D LiDAR scan parsing and `base_link` projection for `navi`.

ROS-free pure NumPy module so scan decoding, mount transforms, chassis
self-filtering, and angular downsampling can be unit-tested offline.

Output convention matches `navi/reactive.py` throughout:
an `(N, 2)` float64 array of `[forward_m, right_m]` obstacle points in
`base_link` (x forward, right = -y_left).
"""

from __future__ import annotations

import math
import struct

import numpy as np

DEFAULT_SELF_FILTER_BOX = {
    "front": 0.30,
    "rear": 0.30,
    "half_width": 0.28,
}


def _extract_polar(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return `(angles_rad, distances_m)` from Slamtec or ROS LaserScan JSON."""
    if not isinstance(payload, dict):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # 1. Slamtec format: {"laser_points": [{"angle": rad, "distance": m, "valid": bool}, ...]}
    pts = payload.get("laser_points")
    if pts is None and isinstance(payload.get("data"), list):
        pts = payload.get("data")
    if isinstance(pts, list) and pts:
        angles = []
        dists = []
        for item in pts:
            if not isinstance(item, dict):
                continue
            if item.get("valid") is False:
                continue
            ang = item.get("angle")
            dist = item.get("distance")
            if (isinstance(ang, bool) or isinstance(dist, bool)
                    or not isinstance(ang, (int, float))
                    or not isinstance(dist, (int, float))):
                continue
            a, d = float(ang), float(dist)
            if math.isfinite(a) and math.isfinite(d) and d > 0.0:
                angles.append(a)
                dists.append(d)
        return np.asarray(angles, dtype=np.float64), np.asarray(dists, dtype=np.float64)

    # 2. Standard ROS LaserScan JSON: {"angle_min": ..., "angle_increment": ..., "ranges": [...]}
    ranges = payload.get("ranges")
    angle_min = payload.get("angle_min")
    angle_inc = payload.get("angle_increment")
    if (isinstance(ranges, list) and ranges
            and isinstance(angle_min, (int, float)) and not isinstance(angle_min, bool)
            and isinstance(angle_inc, (int, float)) and not isinstance(angle_inc, bool)):
        raw_d = np.array(
            [float(r) if (isinstance(r, (int, float)) and not isinstance(r, bool)) else np.nan
             for r in ranges],
            dtype=np.float64,
        )
        raw_a = float(angle_min) + np.arange(len(ranges), dtype=np.float64) * float(angle_inc)
        valid = np.isfinite(raw_d) & np.isfinite(raw_a) & (raw_d > 0.0)
        for name, op in (("range_min", np.greater_equal), ("range_max", np.less_equal)):
            bound = payload.get(name)
            if type(bound) in (int, float) and math.isfinite(bound):
                valid &= op(raw_d, bound)
        return raw_a[valid], raw_d[valid]

    return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)


def _filter_and_bin(
    forward: np.ndarray,
    right: np.ndarray,
    dists: np.ndarray,
    *,
    raw_count: int,
    verified_mount: bool,
    max_range_m: float,
    min_range_m: float,
    box: dict | None,
    bin_deg: float,
) -> tuple[np.ndarray, dict]:
    """Apply range filtering, chassis self-filtering, and angular binning."""
    empty = np.empty((0, 2), dtype=np.float64)
    box = box if isinstance(box, dict) else DEFAULT_SELF_FILTER_BOX
    front_self = max(0.0, float(box.get("front", DEFAULT_SELF_FILTER_BOX["front"])))
    rear_self = max(0.0, float(box.get("rear", DEFAULT_SELF_FILTER_BOX["rear"])))
    half_w_self = max(0.0, float(box.get("half_width", DEFAULT_SELF_FILTER_BOX["half_width"])))

    # A valid distant return also observes the near corridor along that ray,
    # although it must not be inserted as a near-field obstacle.
    usable = dists >= min_range_m
    forward = forward[usable]
    right = right[usable]
    near = dists[usable] <= max_range_m
    if forward.size == 0:
        return empty, {"raw_count": raw_count, "kept_count": 0, "verified_mount": verified_mount}

    # Remove self-hits inside the robot footprint box.
    inside_self = (
        (forward >= -rear_self)
        & (forward <= front_self)
        & (np.abs(right) <= half_w_self)
    )
    keep = ~inside_self
    forward = forward[keep]
    right = right[keep]
    near = near[keep]
    if forward.size == 0:
        return empty, {"raw_count": raw_count, "kept_count": 0, "verified_mount": verified_mount}

    # Angular binning (nearest point per bin) to bound downstream compute.
    if bin_deg > 0.0:
        bin_rad = math.radians(bin_deg)
        bearings = np.arctan2(right, forward)
        bins = np.floor((bearings + math.pi) / bin_rad).astype(np.int32)
        radii = np.hypot(forward, right)
        order = np.lexsort((radii, bins))
        bins_s = bins[order]
        first = np.empty(bins_s.size, dtype=bool)
        first[0] = True
        first[1:] = bins_s[1:] != bins_s[:-1]
        picked = order[first]
        forward = forward[picked]
        right = right[picked]
        near = near[picked]

    points = np.column_stack((forward, right)).astype(np.float64, copy=False)
    obstacles = points[near]
    return obstacles, {
        "raw_count": raw_count, "kept_count": len(obstacles),
        "verified_mount": verified_mount, "far_returns": points[~near],
    }


_VERIFIED_MOUNT_SOURCES = ("measured", "slamtec_chassis", "chassis_sdk", "vendor-spec", "urdf")


def _parse_scan_interface(iface: dict | None, *, frame_id: str | None = None):
    """Extract `(mx, my, myaw, verified_mount, frame_id, self_box)` from a `motus.scan/1` dict."""
    iface = iface if isinstance(iface, dict) else {}
    eff_frame = iface.get("frame_id") or frame_id or ""
    mount = iface.get("mount_to_base") if isinstance(iface.get("mount_to_base"), dict) else {}
    mx = float(mount.get("x", 0.0)) if isinstance(mount.get("x"), (int, float)) else 0.0
    my = float(mount.get("y", 0.0)) if isinstance(mount.get("y"), (int, float)) else 0.0
    myaw = float(mount.get("yaw", 0.0)) if isinstance(mount.get("yaw"), (int, float)) else 0.0
    verified_mount = (
        iface.get("schema") == "motus.scan/1"
        and mount.get("source") in _VERIFIED_MOUNT_SOURCES
        and all(type(mount.get(k)) in (float, int) and math.isfinite(mount[k])
                for k in ("x", "y", "yaw"))
    ) or (not mount and eff_frame in ("base_link", "base_footprint"))
    box = iface.get("self_filter_box") if isinstance(iface.get("self_filter_box"), dict) else None
    return mx, my, myaw, verified_mount, eff_frame, box


def parse_scan(
    payload: dict,
    *,
    max_range_m: float = 6.0,
    min_range_m: float = 0.05,
    default_self_box: dict | None = None,
    bin_deg: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """Parse a 2D scan JSON payload into `base_link` `[forward_m, right_m]` points.

    Returns `(points_Nx2, meta)`.
    """
    empty = np.empty((0, 2), dtype=np.float64)
    angles, dists = _extract_polar(payload)
    raw_count = int(dists.size)
    if raw_count == 0:
        return empty, {"raw_count": 0, "kept_count": 0, "verified_mount": False}

    iface = payload.get("scan_interface") if isinstance(payload, dict) else None
    frame_id = payload.get("frame_id") if isinstance(payload, dict) else None
    mx, my, myaw, verified_mount, _, box = _parse_scan_interface(iface, frame_id=frame_id)
    ang_base = angles + myaw
    forward = mx + dists * np.cos(ang_base)
    right = -(my + dists * np.sin(ang_base))
    return _filter_and_bin(
        forward, right, dists,
        raw_count=raw_count, verified_mount=verified_mount,
        max_range_m=max_range_m, min_range_m=min_range_m,
        box=box if box is not None else default_self_box, bin_deg=bin_deg,
    )


def parse_pointcloud(
    raw: bytes | bytearray | memoryview,
    *,
    scan_interface: dict | None = None,
    max_range_m: float = 6.0,
    min_range_m: float = 0.05,
    default_self_box: dict | None = None,
    bin_deg: float = 2.0,
    z_min_m: float = -0.25,
    z_max_m: float = 1.20,
) -> tuple[np.ndarray, dict]:
    """Parse Motus `sensor/pointcloud` UInt8MultiArray bytes into `[forward_m, right_m]` points.

    Binary layout: `<u32 step><u32 N>` followed by `N` records of `step` bytes
    whose first 3 float32 fields are `(x_forward, y_left, z_up)` in meters
    (e.g. `step=16` `<f32 x, y, z, intensity>` or `step=12` `<f32 x, y, z>`).

    Because the binary payload carries no frame ID or extrinsic mount,
    `verified_mount` defaults to `False` (fail-closed) unless an explicit
    producer `scan_interface` declares a verified `motus.scan/1` mount or
    `frame_id` in `base_link`/`base_footprint`.
    """
    empty = np.empty((0, 2), dtype=np.float64)
    if not raw or len(raw) < 8:
        return empty, {"raw_count": 0, "kept_count": 0, "verified_mount": False}
    buf = memoryview(raw)
    step, count = struct.unpack_from("<II", buf, 0)
    if step < 12 or step % 4 != 0 or count == 0 or len(buf) < 8 + count * step:
        return empty, {"raw_count": 0, "kept_count": 0, "verified_mount": False}

    mx, my, myaw, verified_mount, frame_id, box = _parse_scan_interface(scan_interface)

    cols = step // 4
    arr = np.frombuffer(buf, dtype="<f4", count=count * cols, offset=8).reshape(count, cols)
    x = arr[:, 0].astype(np.float64)
    y = arr[:, 1].astype(np.float64)
    z = arr[:, 2].astype(np.float64)
    valid = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
             & (z >= z_min_m) & (z <= z_max_m))
    x = x[valid]
    y = y[valid]
    raw_count = int(x.size)
    if raw_count == 0:
        return empty, {"raw_count": 0, "kept_count": 0, "verified_mount": verified_mount}

    # If the producer declared a sensor-local frame with mount_to_base, transform
    # into base_link; if frame_id is already base_link/base_footprint, points are
    # already body-aligned.
    if frame_id not in ("base_link", "base_footprint") and (mx != 0.0 or my != 0.0 or myaw != 0.0):
        c, s = math.cos(myaw), math.sin(myaw)
        bx = mx + c * x - s * y
        by = my + s * x + c * y
        x, y = bx, by

    forward = x
    right = -y
    dists = np.hypot(forward, right)
    return _filter_and_bin(
        forward, right, dists,
        raw_count=raw_count, verified_mount=verified_mount,
        max_range_m=max_range_m, min_range_m=min_range_m,
        box=box if box is not None else default_self_box, bin_deg=bin_deg,
    )


def nose_points(depth: dict | None, rear: float) -> np.ndarray:
    """Express a scan in the nose frame used by swept-footprint checks."""
    points = (depth or {}).get("lidar_points")
    if points is None or not len(points):
        return np.empty((0, 2), dtype=float)
    return points - np.array([rear / 2., 0.])


def _all_verified_points(depth: dict | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `(near_points, all_points)` when `depth` carries a verified-mount scan."""
    if not depth or not depth.get("lidar_verified_mount"):
        return None, None
    near_pts = depth.get("lidar_points")
    if near_pts is None:
        return None, None
    far_pts = depth.get("lidar_far_returns")
    all_pts = (np.vstack((near_pts, far_pts))
               if (far_pts is not None and len(far_pts)) else near_pts)
    return near_pts, all_pts


def total_verified_returns(depth: dict | None) -> int:
    _, all_pts = _all_verified_points(depth)
    return int(len(all_pts)) if all_pts is not None else 0


def covers_forward(depth: dict | None, *, half_width: float, stop_m: float) -> bool:
    """Does this body-aligned scan sample across the forward stopping corridor?

    An observed obstacle remains useful even on a partial scan, but widening
    head gaze needs additional evidence on both sides and through the middle.
    Use the current, motion-compensated points, not the advertised scanner FOV.
    """
    _, points = _all_verified_points(depth)
    if points is None or len(points) < 6:
        return False
    half_angle = math.atan2(half_width, stop_m)
    angles = np.arctan2(points[:, 1], points[:, 0])
    # Each quarter of the forward corridor needs a return. Four bins (~13 deg
    # each) catch rear/side-only scans and central blind spots while tolerating
    # a narrow open-doorway ray beyond max range.
    counts, _ = np.histogram(angles, bins=4, range=(-half_angle, half_angle))
    return bool(counts.all())


def rear_clear_for_reverse(depth: dict | None, *, rear: float, half_width: float,
                           back_stop_m: float = 0.55) -> bool:
    """Is the rear corridor observed by verified LiDAR AND clear for a short reverse?"""
    near_pts, all_pts = _all_verified_points(depth)
    if all_pts is None or len(all_pts) < 6:
        return False
    # Check rear-sector return coverage so an occluded rear is never assumed clear.
    rear_angles = np.arctan2(all_pts[:, 1], -all_pts[:, 0])
    half_angle = math.atan2(half_width, back_stop_m)
    counts, _ = np.histogram(rear_angles, bins=4, range=(-half_angle, half_angle))
    if not bool(counts.all()):
        return False
    # Check no near-field obstacle sits in the rear stopping strip.
    if len(near_pts):
        f, r = near_pts[:, 0], near_pts[:, 1]
        rear_bumper = rear / 2.0
        blocked = (
            (f <= -0.10)
            & (f >= -(rear_bumper + back_stop_m))
            & (np.abs(r) <= half_width)
        )
        if blocked.any():
            return False
    return True


def mask_target_legs(points: np.ndarray, target_forward: float, target_right: float,
                     radius_m: float = 0.55) -> np.ndarray:
    """Drop LiDAR returns belonging to the tracked target's own legs/footprint."""
    if points is None or len(points) == 0:
        return points
    df = points[:, 0] - target_forward
    dr = points[:, 1] - target_right
    return points[(df * df + dr * dr) > (radius_m * radius_m)]
