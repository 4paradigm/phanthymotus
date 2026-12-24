"""Rectified RGB-D bottle axis + v1 RGB-only fallback in base_Link (m)."""
import math

import numpy as np
from PIL import Image


RADIUS, HEIGHT = .032, .2315  # calibrated Baisuishan dimensions (m)
LOW_ROI = [.30, -.055, .52, .27]
HIGH_ROI = [.58, .0, .75, .23]


def _transform(value):
    t = np.asarray(value, dtype=float).reshape(4, 4)
    r = t[:3, :3]
    if (not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0):
        raise ValueError("invalid camera transform")
    return t


def _extrinsics(cal):
    if "T_base_from_cam" in cal:
        return _transform(cal["T_base_from_cam"])
    # DACH joint origins in base_Link, SDK order [pitch, yaw], radians. A wrist
    # D405 needs its actual base transform, never a guessed head-camera offset.
    pitch, yaw = cal["head_q"]
    if not (-math.pi/4 <= pitch <= math.pi/3 and abs(yaw) <= math.pi/2):
        raise ValueError("head joints out of range")
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    head = np.eye(4)
    head[:3, 3] = [.04656, .00009, .26915] + rot @ [.051, .03, .097]
    c, s = math.cos(pitch), math.sin(pitch)
    head[:3, :3] = rot @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    if "T_head_from_cam" not in cal:
        raise ValueError("head_q requires the calibrated optical-to-head-pitch mount")
    return head @ _transform(cal["T_head_from_cam"])


def _runs(mask, gap):
    indices = np.flatnonzero(mask)
    if len(indices):
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1):
            yield int(run[0]), int(run[-1])


def _colored_bodies(mask):
    """Eight-connected components of horizontal runs; discard isolated JPEG speckle."""
    h, w = mask.shape
    rows = [[(l, r) for l, r in _runs(row, 1) if r - l >= 2] for row in mask]
    for i, row in enumerate(rows):
        while row:
            stack, spans = [(i, *row.pop())], []
            while stack:
                y, left, right = stack.pop()
                spans.append((y, left, right))
                for j in (y-1, y+1):
                    if 0 <= j < h:
                        for lo, hi in rows[j][:]:
                            if lo <= right+1 and hi >= left-1:
                                rows[j].remove((lo, hi))
                                stack.append((j, lo, hi))
            top, a, b = min(spans)
            base, c, d = max(spans)
            if top == 0 or base == h-1 or base - top < 5:
                continue
            # Use body width, not the bounding box of a perspective-slanted axis.
            width = float(np.percentile([r-l+1 for _, l, r in spans], 65))
            if 5 <= width <= w/3 and .60*width <= base-top <= 9*width:
                yield ((c+d)/2, base), ((a+b)/2, top), width, True, 1., True


def _silhouettes(rgb):
    """Find persistent side edges, then measure the rim and foot, not the cap centroid."""
    h, w = rgb.shape[:2]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    blue = (b > 75) & (b - r > 35) & (b - g > 12)
    crimson = (r > 80) & (r - b > 35) & (g < .55*r)  # not ochre or yellow
    color = blue | crimson
    yield from _colored_bodies(color)
    gray = (r + 2*g + b) // 4
    edge = np.zeros_like(color)
    edge[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2]) >= 25
    mask = edge | color | (gray < np.percentile(gray, 80) - 42)
    columns = list(_runs(mask.sum(axis=0) >= max(3, h // 30), max(2, w // 120)))
    # Clear bodies often leave two disjoint thin lines. Also try their union.
    spans = columns + [(a[0], b[1]) for a, b in zip(columns, columns[1:]) if b[1] - a[0] < w // 3]
    for left, right in spans:
        width = right - left + 1
        if not 5 <= width <= w // 3:
            continue
        strip = mask[:, left:right+1]
        for top, base in _runs(strip.sum(axis=1) >= 2, max(3, h // 40)):
            height = base - top
            if top <= 0 or base >= h-1 or not 1.25*width <= height <= 9*width:
                continue
            body = strip[top:base+1]
            middle = body[height//3:]
            spans_px = width - middle.argmax(axis=1) - middle[:, ::-1].argmax(axis=1)
            sides = (spans_px >= width * .55) & middle.any(axis=1)
            if sides.mean() < .45:
                continue
            # The fallback is for neutral/clear bodies, not rejected colored clutter.
            if (np.ptp(rgb[top+height//3:base+1, left:right+1], axis=2) > 45).mean() > .25:
                continue
            cap = color[top:top+height//3, left:right+1]
            has_cap = cap.sum() >= max(5, .025 * cap.size)
            def center(region):
                xs = np.flatnonzero(region.any(axis=0))
                return left + (int(xs[0]) + int(xs[-1])) / 2
            rim = center(cap if has_cap else body[:max(2, height//10)])
            foot = center(body[-max(2, height//10):])
            yield (foot, base), (rim, top), float(np.median(spans_px[sides])), has_cap, float(sides.mean()), False


def _centers(body, roi):
    """Vote for cylinder axes, not the centroid of the visible front surface."""
    step = .002
    lo, hi = roi.T
    size = np.ceil((hi - lo) / step).astype(int) + 1
    if np.prod(size) > 2_000_000:
        raise ValueError("depth ROI too large")
    angles = np.arange(64) * (math.pi / 32)
    ring = RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))
    # Bound work even for dense clutter in the workspace.
    samples = body[::max(1, len(body) // 5000 + 1)]
    bins = np.rint((samples[:, None] + ring - lo) / step).astype(int).reshape(-1, 2)
    bins = bins[((bins >= 0) & (bins < size)).all(axis=1)]
    votes = np.zeros(size, dtype=int)
    np.add.at(votes, tuple(bins.T), 1)
    padded = np.pad(votes, 1)
    votes = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).sum(axis=(2, 3))
    for _ in range(8):
        i, j = np.unravel_index(votes.argmax(), votes.shape)
        if votes[i, j] < 20:
            break
        yield lo + step * np.array([i, j])
        votes[max(0, i-20):i+21, max(0, j-20):j+21] = 0


def _fit(body, seed):
    """Robust radial fit; a weak radius prior stabilizes partial arcs."""
    center, radius = seed.copy(), RADIUS
    for _ in range(5):
        delta = body - center
        dist = np.linalg.norm(delta, axis=1)
        keep = np.abs(dist - radius) < .005
        if keep.sum() < 30:
            return None
        normal = delta[keep] / dist[keep, None]
        jac = np.column_stack((normal, np.ones(len(normal))))
        penalty = .15 * len(normal)
        lhs = jac.T @ jac + np.diag([0, 0, penalty])
        rhs = jac.T @ (dist[keep] - radius) + [0, 0, penalty*(RADIUS-radius)]
        if np.linalg.cond(lhs) > 100:
            return None
        update = np.linalg.solve(lhs, rhs)
        center += update[:2]
        radius += update[2]
        if abs(radius - RADIUS) > .004 or np.linalg.norm(center-seed) > .009:
            return None
    # Require curved support on both flanks, not a tangent plane.
    if np.linalg.norm(normal.mean(axis=0)) > .91:
        return None
    return center, float(radius)


def _rim_contrast(rgb, rows, cols):
    """Measure local RGB jumps across depth silhouette boundaries, including the cap."""
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[rows, cols] = True
    edges = []
    for axis in (0, 1):
        y, x = np.nonzero(np.diff(mask, axis=axis))
        dy, dx = int(axis == 0), int(axis == 1)
        valid = (y >= dy) & (x >= dx) & (y+2*dy < mask.shape[0]) & (x+2*dx < mask.shape[1])
        y, x = y[valid], x[valid]
        jumps = rgb[y-dy, x-dx].astype(float) - rgb[y+2*dy, x+2*dx]
        edges.extend(np.abs(jumps).max(axis=1))
    return float(np.percentile(edges, 85)) if edges else 0.


def _depth(data, rgb, origin, rays, table, roi):
    path = data["frame"]["depth_path"]
    if not path.endswith(".npy"):
        raise ValueError("expected .npy optical depth")
    depth = np.load(path, mmap_mode="r", allow_pickle=False)
    if depth.shape != rgb.shape[:2] or depth.dtype.kind != "f":
        raise ValueError("expected aligned floating point Z map")
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth < 3))
    if not len(x):
        raise ValueError("empty depth map")
    z = depth[y, x].astype(float)
    xyz = origin + z[:, None] * (x[:, None]*rays[:, 0] + y[:, None]*rays[:, 1] + rays[:, 2])
    xy, h = xyz[:, :2], xyz[:, 2] - table
    # Keep the whole surface even for an axis just inside the requested ROI.
    lo, hi = roi.T
    keep = ((xy > lo-.04) & (xy < hi+.04)).all(axis=1) & (h > .004) & (h < .26)
    xy, h, y, x = xy[keep], h[keep], y[keep], x[keep]
    body = (h >= .018) & (h <= .157)
    candidates = []
    for seed in _centers(xy[body], roi):
        fit = _fit(xy[body], seed)
        if fit is None:
            continue
        center, radius = fit
        if np.any(center < lo) or np.any(center > hi):
            continue
        dist = np.linalg.norm(xy-center, axis=1)
        wall = body & (np.abs(dist-radius) < .0035)
        if wall.sum() < 40 or np.ptp(h[wall]) < .065:
            continue
        inside = dist < radius + .004
        height = float(np.percentile(h[inside], 99.5))
        cap = np.linalg.solve(rays, np.r_[center, table+HEIGHT] - origin)
        u, v = cap[:2] / cap[2]
        clipped = not (0 <= u < rgb.shape[1] and 0 <= v < rgb.shape[0])
        if clipped and height < HEIGHT and height > .105:
            height = HEIGHT  # calibrated prior, only for an out-of-view top
        if abs(height-HEIGHT) > .012:
            continue
        contrast = _rim_contrast(rgb, y[inside], x[inside])
        if contrast < 9:
            continue
        candidates.append({"target_pose": [*center.tolist(), table + height/2],
                           "confidence": float(.80 + .16*min(1., contrast/40) - .10*clipped),
                           "bottle_height_m": height, "bottle_radius_m": radius,
                           "method": "depth_cylinder_rgb_rim", "depth_fused": True,
                           "rim_contrast": contrast, "height_prior": clipped,
                           "wall_inliers": int(wall.sum())})
    if not candidates:
        raise ValueError("no supported upright RGB-D bottle in calibrated ROI")
    if len(candidates) > 1:
        raise ValueError("ambiguous bottles; narrow the plane ROI")
    return candidates[0]


def solve(data):
    cal = data["calibration"]
    k = np.asarray(cal["K"], dtype=float).reshape(3, 3)
    if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("invalid rectified camera intrinsics")
    t = _extrinsics(cal)
    origin, rays = t[:3, 3], t[:3, :3] @ np.linalg.inv(k)
    table = data.get("low_table_z_m", -.435)
    if not math.isfinite(table) or origin[2] <= table:
        raise ValueError("camera must be above the table")
    roi = data.get("roi_xy_m")
    if roi is not None:
        if len(roi) == 4:
            roi = [[roi[0], roi[2]], [roi[1], roi[3]]]
        roi = np.asarray(roi, dtype=float).reshape(2, 2)
        if not np.isfinite(roi).all() or np.any(roi[:, 0] >= roi[:, 1]):
            raise ValueError("invalid plane ROI")
    with Image.open(data["frame"]["path"]) as image:
        if image.width * image.height > 8_500_000:
            raise ValueError("frame too large")
        if (cal.get("width", image.width), cal.get("height", image.height)) != image.size:
            raise ValueError("calibration resolution mismatch")
        rgb = np.asarray(image.convert("RGB"))
    if data["frame"].get("depth_path"):
        if roi is None:
            bounds = HIGH_ROI if abs(table + .1445) < .01 else LOW_ROI
            roi = np.array(bounds).reshape(2, 2).T
        return _depth(data, rgb, origin, rays, table, roi)
    stats = data.get("depth_stats") or {}
    depth = stats.get("median_m")  # optical Z at the foot, not range along the ray
    fraction = stats.get("valid_fraction")
    candidates = []
    for foot, rim, pixels, cap, support, colored in _silhouettes(rgb):
        bottom, top = (rays @ [u, v, 1] for u, v in (foot, rim))
        if bottom[2] >= -1e-5 or np.linalg.norm(top[:2]) < 1e-5:
            continue
        scale = float((table - origin[2]) / bottom[2])
        reliable = (type(depth) in (int, float) and depth > 0 and abs(depth - scale) < .03
                    and type(fraction) in (int, float) and .5 <= fraction <= 1 and not stats.get("hole"))
        if reliable:
            scale = .8 * scale + .2 * depth
        xy = origin[:2] + scale * bottom[:2]
        # Convert the body width at mid-depth, not the foreshortened base alone.
        top_projection = top[:2] / (top[:2] @ top[:2])
        distance = (xy - origin[:2]) @ top_projection
        radius = float(pixels * (scale + distance) / (4 * k[0, 0]))
        rim_xy = xy
        if colored:
            # v is maximal on the near tangent of the base ellipse, not the axis.
            grad_v = t[:2, 1] - ((foot[1] - k[1, 2]) / k[1, 1]) * t[:2, 2]
            norm = np.linalg.norm(grad_v)
            if norm < 1e-6:
                continue
            offset = radius * grad_v / norm
            xy = xy - offset
            rim_xy = xy - offset  # the topmost pixel is on the opposite tangent
            distance = (rim_xy - origin[:2]) @ top_projection
        if roi is not None and not ((roi[:, 0] <= xy) & (xy <= roi[:, 1])).all():
            continue
        height = float(origin[2] + distance * top[2] - table)
        miss = np.linalg.norm(origin[:2] + distance * top[:2] - rim_xy)
        if (distance <= 0 or not .11 <= height <= .4 or not .015 <= radius <= .065
                or miss > radius or not 3 <= height/radius <= 14):
            continue
        candidates.append({"target_pose": [*xy.tolist(), table + height/2],
                           "confidence": float(.35 + .3*support + .25*cap + .05*reliable),
                           "bottle_radius_m": radius, "bottle_height_m": height,
                           "method": "rgb_plane_ray_fusion", "depth_fused": reliable,
                           "base_pixel": foot, "top_pixel": rim})
    if not candidates:
        raise ValueError("no supported upright bottle in calibrated ROI")
    best = max(candidates, key=lambda c: c["confidence"])
    if any(best["confidence"] - c["confidence"] < .1
           and math.dist(best["target_pose"], c["target_pose"]) > best["bottle_radius_m"] for c in candidates):
        raise ValueError("ambiguous bottles; narrow the plane ROI")
    return best
