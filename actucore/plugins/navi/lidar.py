"""2D LiDAR scan parsing and `base_link` projection for `navi`.

ROS-free pure NumPy module so scan decoding, mount transforms, chassis
self-filtering, and angular downsampling can be unit-tested offline.

Output convention matches `navi/reactive.py` throughout:
an `(N, 2)` float64 array of `[forward_m, right_m]` obstacle points in
`base_link` (x forward, right = -y_left).
"""

from __future__ import annotations

import math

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
        valid = np.isfinite(raw_d) & (raw_d > 0.0)
        return raw_a[valid], raw_d[valid]

    return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)


def parse_scan(
    payload: dict,
    *,
    max_range_m: float = 6.0,
    min_range_m: float = 0.05,
    default_self_box: dict | None = None,
    bin_deg: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """Parse a 2D scan payload into `base_link` `[forward_m, right_m]` points.

    Returns `(points_Nx2, meta)`.
    """
    empty = np.empty((0, 2), dtype=np.float64)
    angles, dists = _extract_polar(payload)
    raw_count = int(dists.size)
    if raw_count == 0:
        return empty, {"raw_count": 0, "kept_count": 0, "verified_mount": False}

    iface = payload.get("scan_interface") if isinstance(payload, dict) else None
    iface = iface if isinstance(iface, dict) else {}
    mount = iface.get("mount_to_base") if isinstance(iface.get("mount_to_base"), dict) else {}
    mx = float(mount.get("x", 0.0)) if isinstance(mount.get("x"), (int, float)) else 0.0
    my = float(mount.get("y", 0.0)) if isinstance(mount.get("y"), (int, float)) else 0.0
    myaw = float(mount.get("yaw", 0.0)) if isinstance(mount.get("yaw"), (int, float)) else 0.0
    verified_mount = bool(
        iface.get("schema") == "motus.scan/1"
        and mount.get("source") in ("measured", "slamtec_chassis", "urdf")
    )

    box = iface.get("self_filter_box") if isinstance(iface.get("self_filter_box"), dict) else None
    if box is None:
        box = default_self_box if isinstance(default_self_box, dict) else DEFAULT_SELF_FILTER_BOX
    front_self = max(0.0, float(box.get("front", DEFAULT_SELF_FILTER_BOX["front"])))
    rear_self = max(0.0, float(box.get("rear", DEFAULT_SELF_FILTER_BOX["rear"])))
    half_w_self = max(0.0, float(box.get("half_width", DEFAULT_SELF_FILTER_BOX["half_width"])))

    # Range filter.
    in_range = (dists >= min_range_m) & (dists <= max_range_m)
    angles = angles[in_range]
    dists = dists[in_range]
    if dists.size == 0:
        return empty, {"raw_count": raw_count, "kept_count": 0, "verified_mount": verified_mount}

    # Transform to base_link (x forward, y left) -> reactive [forward, right].
    ang_base = angles + myaw
    forward = mx + dists * np.cos(ang_base)
    left = my + dists * np.sin(ang_base)
    right = -left

    # Remove self-hits inside the robot footprint box.
    inside_self = (
        (forward >= -rear_self)
        & (forward <= front_self)
        & (np.abs(right) <= half_w_self)
    )
    keep = ~inside_self
    forward = forward[keep]
    right = right[keep]
    if forward.size == 0:
        return empty, {"raw_count": raw_count, "kept_count": 0, "verified_mount": verified_mount}

    # Angular binning (nearest point per bin) to bound downstream compute.
    if bin_deg > 0.0:
        bin_rad = math.radians(bin_deg)
        bearings = np.arctan2(right, forward)
        bins = np.floor((bearings + math.pi) / bin_rad).astype(np.int32)
        radii = np.hypot(forward, right)
        # Sort by (bin, radius) and keep the closest point in each bin.
        order = np.lexsort((radii, bins))
        bins_s = bins[order]
        first = np.empty(bins_s.size, dtype=bool)
        first[0] = True
        first[1:] = bins_s[1:] != bins_s[:-1]
        picked = order[first]
        forward = forward[picked]
        right = right[picked]

    points = np.column_stack((forward, right)).astype(np.float64, copy=False)
    return points, {
        "raw_count": raw_count,
        "kept_count": int(points.shape[0]),
        "verified_mount": verified_mount,
    }


def mask_target_legs(points: np.ndarray, target_forward: float, target_right: float,
                     radius_m: float = 0.40) -> np.ndarray:
    """Drop LiDAR returns belonging to the tracked target's own legs/footprint."""
    if points is None or len(points) == 0:
        return points
    df = points[:, 0] - target_forward
    dr = points[:, 1] - target_right
    return points[(df * df + dr * dr) > (radius_m * radius_m)]
