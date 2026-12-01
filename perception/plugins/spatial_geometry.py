"""Depth projection and foreground selection for calibrated RGB-D."""

import zlib

import numpy as np


def project_depth(payload, calibration):
    depth = calibration["depth"]
    rgb = calibration["rgb"]
    if any(any(camera["coeffs"]) for camera in (depth, rgb)):
        raise ValueError("This replay requires zero-distortion profiles")
    raw = np.frombuffer(zlib.decompress(payload), dtype="<u2")
    if raw.size != depth["height"] * depth["width"]:
        raise ValueError("Unexpected depth frame byte count")
    v, u = np.nonzero(raw.reshape(depth["height"], depth["width"]))
    z = raw[v * depth["width"] + u] * calibration["depth_scale_m"]
    rotation = np.asarray(calibration["rotation_column_major"]).reshape(3, 3, order="F")
    tx, ty, tz = calibration["translation_m"]
    x = (u - depth["ppx"]) * z / depth["fx"]
    y = (v - depth["ppy"]) * z / depth["fy"]
    # Applying three explicit dot products avoids BLAS thread overhead for Nx3.
    rgb_z = x * rotation[2, 0] + y * rotation[2, 1] + z * rotation[2, 2] + tz
    valid = (rgb_z > 0.15) & (rgb_z < 8.0)
    x, y, z, rgb_z = x[valid], y[valid], z[valid], rgb_z[valid]
    rgb_x = x * rotation[0, 0] + y * rotation[0, 1] + z * rotation[0, 2] + tx
    rgb_y = x * rotation[1, 0] + y * rotation[1, 1] + z * rotation[1, 2] + ty
    points = np.column_stack((rgb_x, rgb_y, rgb_z))
    pixels = points[:, :2] / points[:, 2:3] * [rgb["fx"], rgb["fy"]] + [rgb["ppx"], rgb["ppy"]]
    return points, pixels


def foreground_points(points, pixels, bbox, depth_band):
    x1, y1, x2, y2 = bbox
    half_core = np.asarray([x2 - x1, y2 - y1]) * 0.2
    center = np.asarray([(x1 + x2) / 2, (y1 + y2) / 2])
    u, v = pixels.T
    mask = (u >= x1) & (u < x2) & (v >= y1) & (v < y2)
    region, projected = points[mask], pixels[mask]
    seed = region[(abs(projected - center) <= half_core).all(axis=1), 2]
    if seed.size < 20:
        return None, "insufficient_seed"
    foreground = region[abs(region[:, 2] - np.median(seed)) <= depth_band]
    if foreground.shape[0] < 20:
        return None, "insufficient_foreground"
    return foreground, "valid"
