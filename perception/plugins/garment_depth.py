"""RGB-D estimates for garment landmarks. Read-only, no motion.

The V4L2 color frame and the RealSense depth frame are separate streams. The
depth card publishes the factory depth intrinsics, the color intrinsics and the
depth-to-color extrinsics; this module projects native depth points into the
color image before sampling around a color landmark. Only points with valid
depth and a flat local surface are reported.
"""
from collections import deque
import zlib

import cv2
import numpy as np

# Color is 10 fps over V4L2 and depth is 6-15 fps from the SDK; a static garment
# tolerates a quarter-second pairing window.
SKEW_NS = 250_000_000
TTL_NS = 1_500_000_000
MAX_DEPTH_BYTES = 5 * 1024 * 1024


def _matrix(values, shape, name):
    m = np.asarray(values, dtype=float)
    if m.shape != shape or not np.isfinite(m).all():
        raise ValueError(f"Invalid {name}")
    return m


def calibration(cal, size):
    """Validate one depth-card calibration payload for a color frame size."""
    if not isinstance(cal, dict):
        raise ValueError("Missing depth calibration")
    depth, color = cal.get("depth"), cal.get("color")
    extr = cal.get("depth_to_color") or {}
    if not isinstance(depth, dict) or not isinstance(color, dict):
        raise ValueError("Depth calibration has no color/depth intrinsics")
    for kind, intr in (("depth", depth), ("color", color)):
        _matrix(intr.get("K"), (9,), f"{kind} K")
        coefficients = intr.get("D", [])
        if len(coefficients) not in (0, 4, 5, 8, 12, 14):
            raise ValueError(f"Unsupported {kind} distortion")
        if not np.isfinite(np.asarray(coefficients, float)).all():
            raise ValueError(f"Invalid {kind} distortion")
        width, height = intr.get("width"), intr.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or not (
                0 < width <= 4096 and 0 < height <= 4096):
            raise ValueError(f"Invalid {kind} size")
    if [color["width"], color["height"]] != list(size):
        raise ValueError("Depth calibration does not match the color frame size")
    if extr.get("rotation_order", "column-major") != "column-major":
        raise ValueError("Unsupported depth-to-color rotation order")
    if extr.get("translation_unit", "m") != "m":
        raise ValueError("Unsupported depth-to-color translation unit")
    _matrix(extr.get("rotation"), (9,), "depth-to-color rotation")
    _matrix(extr.get("translation"), (3,), "depth-to-color translation")
    return depth, color, extr


def decode(payload, cal):
    depth, _, _ = calibration(cal, (cal["color"]["width"], cal["color"]["height"]))
    width, height = depth["width"], depth["height"]
    if not 0 < len(payload) <= MAX_DEPTH_BYTES:
        raise ValueError("Invalid depth frame size")
    size = 2 * width * height
    try:
        inflater = zlib.decompressobj()
        raw = inflater.decompress(payload, size + 1)
        if len(raw) > size or inflater.unconsumed_tail:
            raise ValueError("Invalid compressed depth frame")
        raw += inflater.flush(size + 1 - len(raw))
    except zlib.error as exc:
        raise ValueError("Invalid compressed depth frame") from exc
    if len(raw) != size:
        raise ValueError("Depth frame size mismatch")
    return np.frombuffer(raw, "<u2").reshape(height, width)


def projected(depth_mm, cal):
    """Project native depth pixels into the color image.

    Returns the distorted color pixel coordinates and the colour-frame Z in
    millimetres for every valid depth sample.
    """
    depth, color, extr = calibration(cal, (cal["color"]["width"], cal["color"]["height"]))
    z = depth_mm
    if z.shape != (depth["height"], depth["width"]) or z.dtype != np.uint16:
        raise ValueError("Depth frame does not match the calibration")
    v, u = np.nonzero(z)
    if not len(z[v, u]):
        return np.empty((0, 2)), np.empty((0,))
    d = z[v, u].astype(np.float64)
    k = np.asarray(depth["K"], float)
    xyz = np.stack([(u - k[2]) * d / k[0], (v - k[5]) * d / k[4], d], axis=1)
    rotation = np.asarray(extr["rotation"], float).reshape(3, 3, order="F")
    translation = np.asarray(extr["translation"], float) * 1000
    colour = xyz @ rotation.T + translation
    visible = colour[:, 2] > 0
    colour = colour[visible]
    if not len(colour):
        return np.empty((0, 2)), np.empty((0,))
    kc = np.asarray(color["K"], float).reshape(3, 3)
    dc = np.asarray(color.get("D") or [0, 0, 0, 0, 0], float)
    pixels, _ = cv2.projectPoints(colour, np.zeros(3), np.zeros(3), kc, dc)
    return pixels.reshape(-1, 2), colour[:, 2]


def visible_cuffs(c):
    x, y, w, h = cv2.boundingRect(c)
    poly = cv2.approxPolyDP(c, .017*h, True).reshape(-1, 2)
    points = {}
    for side, sign in (("left", -1), ("right", 1)):
        seams = []
        for u, v in zip(poly, np.roll(poly, 1, axis=0)):
            dx, dy = abs(u-v)
            if (.09*h < dy < .38*h and dx < .9*dy and max(u[1], v[1]) < y+.53*h
                    and min(sign*(u[0]-x-w/2), sign*(v[0]-x-w/2)) > .30*w):
                seams.append((dy, (u+v)/2))
        if seams:
            mid = max(seams, key=lambda item: item[0])[1]
            points[side+"_sleeve_tip"] = c[np.argmin(((c-mid)**2).sum(1))].tolist()
    return points


def measure(data, payload, cal):
    """Sample depth around detected color landmarks. Returns pixels and optical mm."""
    c = np.int32(data.get("outline_px", [])).reshape(-1, 2)
    if data.get("status") == "review_candidates":
        points = {**data.get("references_px", {}), **data.get("candidates_px", {})}
        if data.get("collar_px") is not None:
            points["collar"] = data["collar_px"]
    elif data.get("edges") == ["top"] and len(c) >= 3:
        points = visible_cuffs(c)
    else:
        return {}, {}
    w, h = data["image_size"]
    depth, color, _ = calibration(cal, (w, h))
    if len(c) < 3:
        return {}, {}
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [c], 1)
    uv, z = projected(decode(payload, cal), cal)
    u, v = uv[:, 0], uv[:, 1]
    kc = np.asarray(color["K"], float).reshape(3, 3)
    dc = np.asarray(color.get("D") or [0, 0, 0, 0, 0], float)
    result = {}
    for key, (i, j) in points.items():
        # Sample inside the fabric; back-project along the original landmark ray.
        dx = (1 if str(key).startswith("left") else -1) * max(4, round(.009*w))
        if key == "collar" or str(key).endswith("shoulder"):
            dx = 0
        dy = 0 if str(key).endswith("sleeve_tip") else round(.014*h)
        if str(key).endswith("hem"):
            dy = -dy
        near = ((u-i-dx)**2+(v-j-dy)**2 <= 49) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        samples = z[near][mask[v[near].astype(int), u[near].astype(int)] > 0]
        if len(samples) < 10 or np.ptp(np.percentile(samples, [10, 90])) > 14:
            continue
        ray = cv2.undistortPoints(np.array([[i, j]], np.float64), kc, dc).reshape(2)
        result[key] = (np.array([ray[0], ray[1], 1.0]) * np.median(samples)).round(2).tolist()
    return points, result


class Stability:
    def __init__(self):
        self.history = {}
        self.last = None

    def update(self, ts, raw):
        if self.last is not None and not 0 < ts-self.last < TTL_NS:
            self.history.clear()
            if ts <= self.last:
                return {}
        self.last = ts
        stable = {}
        for name in set(self.history)-set(raw):
            del self.history[name]
        for name, xyz in raw.items():
            q = self.history.setdefault(name, deque(maxlen=5))
            if q and np.linalg.norm(np.median(q, axis=0)-xyz) > 20:
                q.clear()
            q.append(xyz)
            if len(q) >= 3 and np.max(np.ptp(q, axis=0)) <= 16:
                stable[name] = np.median(q, axis=0).round(1).tolist()
        return stable
