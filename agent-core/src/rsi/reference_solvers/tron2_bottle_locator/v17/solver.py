"""Offline, rectified pinhole bottle and slot observations in base_Link metres."""
import math
from itertools import chain

import numpy as np
from PIL import Image


RADIUS = .031  # seed only; fit the observed cylinder, not its front surface
SHORT = (.155, .200, .026, .035)
TALL = (.210, .245, .028, .036)


def _transform(value):
    t = np.asarray(value, dtype=float).reshape(4, 4)
    r = t[:3, :3]
    if (not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0):
        raise ValueError("invalid camera transform")
    return t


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
                rim = [r-l+1 for y, l, r in spans if y <= top+.1*(base-top)]
                yield ((c+d)/2, base), ((a+b)/2, top), width, True, 1., float(np.percentile(rim, 90))/width


def _color_masks(r, g, b):
    # Signed channels: preserve the daylight masks and keep dark chromatic caps.
    red = (((r > 80) & (r - b > 35) & (g < .55*r))
           | ((r >= 35) & (r >= 2.*np.maximum(1, g)) & (r >= 1.55*np.maximum(1, b))
              & (r - np.maximum(g, b) >= 16)))
    blue = (((b > 75) & (b - r > 35) & (b - g > 12))
            | ((b >= 35) & (b >= 1.8*np.maximum(1, r)) & (b >= 1.25*np.maximum(1, g))
               & (b - r >= 16)))
    return red, blue


def _silhouettes(rgb):
    """Find persistent side edges, then measure the rim and foot, not the cap centroid."""
    h, w = rgb.shape[:2]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    red, blue = _color_masks(r, g, b)
    color = red | blue
    yield from _colored_bodies(color)
    gray = (r + 2*g + b) // 4
    edge = np.zeros_like(color)
    edge[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2]) >= 25
    mask = edge | color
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
            if (np.ptp(rgb[top+height//3:base+1, left:right+1], axis=2) > 45).mean() > .55:
                continue
            cap = color[top:top+height//3, left:right+1]
            has_cap = cap.sum() >= max(5, .025 * cap.size)
            def center(region):
                xs = np.flatnonzero(region.any(axis=0))
                return left + (int(xs[0]) + int(xs[-1])) / 2
            rim = center(cap if has_cap else body[:max(2, height//10)])
            foot = center(body[-max(2, height//10):])
            yield (foot, base), (rim, top), float(np.median(spans_px[sides])), has_cap, float(sides.mean()), 0.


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
    for _ in range(32):
        i, j = np.unravel_index(votes.argmax(), votes.shape)
        if votes[i, j] < 20:
            break
        yield lo + step * np.array([i, j])
        votes[max(0, i-16):i+17, max(0, j-16):j+17] = 0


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
        penalty = .006 * len(normal)
        lhs = jac.T @ jac + np.diag([0, 0, penalty])
        rhs = jac.T @ (dist[keep] - radius) + [0, 0, penalty*(RADIUS-radius)]
        if np.linalg.cond(lhs) > 180:
            return None
        update = np.linalg.solve(lhs, rhs)
        center += update[:2]
        radius += update[2]
        if abs(radius - RADIUS) > .007 or np.linalg.norm(center-seed) > .009:
            return None
    # Require curved support on both flanks, not a tangent plane.
    if np.linalg.norm(normal.mean(axis=0)) > .90:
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


def _candidate(xy, table, height, radius, red, blue, neutral, method, confidence):
    low, high, small, large = SHORT if height < .205 else TALL
    if not (low <= height <= high and small <= radius <= large):
        return None
    if not (red if height < .205 else blue or neutral):
        return None
    return {"target_pose": [*xy.tolist(), float(table + height/2)],
            "bottle_height_m": float(height), "bottle_radius_m": float(radius),
            "method": method, "confidence": float(confidence)}


def _appearance(pixels):
    red, blue = _color_masks(*pixels.astype(np.int16).T)
    return red.mean() > .01, blue.mean() > .01, (np.ptp(pixels, axis=1) < 40).mean() > .85


def _cloud(depth, origin, rays):
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth < 3))
    xyz = origin + depth[y, x, None] * (x[:, None]*rays[:, 0] + y[:, None]*rays[:, 1] + rays[:, 2])
    keep = (xyz[:, 0] > .12) & (xyz[:, 0] < .9) & (np.abs(xyz[:, 1]) < .53)
    return xyz[keep], y[keep], x[keep]


def _cylinders(rgb, cloud, table, origin):
    xyz, y, x = cloud
    h = xyz[:, 2] - table
    keep = (h > .004) & (h < .255)
    xy, h, y, x = xyz[keep, :2], h[keep], y[keep], x[keep]
    # Fit below the shoulder even for the shortest supported bottle.
    body = (h >= .012) & (h <= .108)
    roi = np.array([[.20, .81], [-.41, .41]])
    for seed in _centers(xy[body], roi):
        fit = _fit(xy[body], seed)
        if fit is None:
            continue
        center, radius = fit
        dist = np.linalg.norm(xy-center, axis=1)
        wall = body & (np.abs(dist-radius) < .0035)
        if wall.sum() < 40 or not np.histogram(h[wall], bins=[.012, .035, .06, .085, .108])[0].all():
            continue
        # The central front stripe is one fitted radius closer to the camera
        # than the axis. Reject inconsistent depth instead of grasping that skin.
        ray = center - origin[:2]
        if np.linalg.norm(ray) < .05:
            continue
        ray /= np.linalg.norm(ray)
        flank = (xy[wall] - center) @ [-ray[1], ray[0]]
        front = (xy[wall] - center) @ ray
        stripe = (np.abs(flank) < radius*.15) & (front < 0)
        if stripe.sum() >= 5:
            shift = np.median(front[stripe] + np.sqrt(radius**2 - flank[stripe]**2))
            if abs(shift) > .0025:
                continue
            center = center + shift*ray
            dist = np.linalg.norm(xy-center, axis=1)
        inside = dist < radius + .004
        high = float(np.percentile(h[inside], 99.5))
        # Quantize the cap plane, not a high noise quantile, to sensor millimetres.
        plane = h[inside & (np.abs(h-high) < .002)]
        if len(plane) < 5:
            continue
        height = round(float(np.median(plane)), 3)
        # Require both a centered cap and connecting neck above the wall;
        # an isolated high outlier cannot turn a fallen object into a bottle.
        cap = inside & (h >= height - .012)
        if cap.sum() < 6 or np.median(dist[cap]) > .023 or not (inside & (h > .125) & (h < height-.015)).any():
            continue
        contrast = _rim_contrast(rgb, y[inside], x[inside])
        if contrast < 9:
            continue
        color = _appearance(rgb[y[inside], x[inside]])
        yield _candidate(center, table, height, radius, *color, "rgbd_cylinder", .8 + .16*min(1., contrast/40))


def _xy_bins(xy, step):
    cells = {}
    for i, cell in enumerate(np.floor(xy / step).astype(int).tolist()):
        cells.setdefault(tuple(cell), []).append(i)
    return cells


def _components(xy, step, minimum):
    """Indices of eight-connected XY components; counts are returns, not cells."""
    cells = _xy_bins(xy, step)
    while cells:
        first, indices = cells.popitem()
        stack = [first]
        while stack:
            x, y = stack.pop()
            for i in (x-1, x, x+1):
                for j in (y-1, y, y+1):
                    nearby = cells.pop((i, j), None)
                    if nearby:
                        indices.extend(nearby)
                        stack.append((i, j))
        if len(indices) >= minimum:
            yield np.asarray(indices)


def _cap_clusters(points):
    for indices in _components(points[:, :2], .006, 15):
        yield points[indices]


def _cap_anchored_bottles(rgb, cloud, table, origin):
    """A D455 can see through the water between the opaque label and cap."""
    xyz, rows, cols = cloud
    h = xyz[:, 2] - table
    top = (h >= .145) & (h <= .250)
    lower = xyz[(h >= .010) & (h <= .088), :2]
    if top.sum() < 15 or len(lower) < 40:
        return
    red, blue = _color_masks(*rgb[rows[top], cols[top]].astype(np.int16).T)
    high = xyz[top]
    for mask, family, fallback in ((red, SHORT, .031), (blue, TALL, .032)):
        for cap in _cap_clusters(high[mask]):
            height = round(float(np.percentile(cap[:, 2] - table, 95)), 3)
            if not family[0] <= height <= family[1]:
                continue
            axis = np.median(cap[:, :2], axis=0)
            if np.median(np.linalg.norm(cap[:, :2] - axis, axis=1)) > .022:
                continue
            body = lower[np.linalg.norm(lower - axis, axis=1) < .042]
            if len(body) < 40:
                continue
            # A partial cap faces the camera. Prefer a supported lower arc to
            # the nominal 8 mm correction for the visible half of a 28 mm cap.
            ray = axis - origin[:2]
            center = axis + .008*ray / max(np.linalg.norm(ray), 1e-9)
            radius = fallback
            fit = _fit(body, axis) or _fit(body, center)
            if fit is not None and np.linalg.norm(fit[0] - axis) <= .014:
                center, radius = fit
                radius = np.clip(radius, family[2], family[3])
            if not (.20 < center[0] < .81 and abs(center[1]) < .41):
                continue
            confidence = .86 + .045*(min(1., len(cap)/100) + min(1., len(body)/200))
            yield _candidate(center, table, height, radius, family == SHORT, family == TALL,
                             False, "rgbd_cap_body", confidence)


def _silhouette_candidates(rgb, table, origin, rays, t, k):
    for foot, rim, pixels, cap, support, rim_ratio in _silhouettes(rgb):
        bottom, top = (rays @ [u, v, 1] for u, v in (foot, rim))
        if bottom[2] >= -1e-5 or np.linalg.norm(top[:2]) < 1e-5:
            continue
        scale = (table - origin[2]) / bottom[2]
        xy = origin[:2] + scale * bottom[:2]
        projection = top[:2] / (top[:2] @ top[:2])
        distance = (xy - origin[:2]) @ projection
        radius = pixels * (scale + distance) / (4 * k[0, 0])
        rim_xy = xy
        if rim_ratio:
            # The lowest pixel on a solid cylinder is on the front tangent.
            grad = t[:2, 1] - ((foot[1] - k[1, 2]) / k[1, 1]) * t[:2, 2]
            if np.linalg.norm(grad) < 1e-6:
                continue
            offset = radius * grad / np.linalg.norm(grad)
            xy = xy - offset
            rim_xy = xy - offset * (.5 if rim_ratio < .69 else 1.)
            distance = (rim_xy - origin[:2]) @ projection
        height = origin[2] + distance * top[2] - table
        miss = np.linalg.norm(origin[:2] + distance * top[:2] - rim_xy)
        if distance <= 0 or miss > .018 or not (.2 < xy[0] < .81 and abs(xy[1]) < .41):
            continue
        left = max(0, int(min(foot[0], rim[0])-pixels/2))
        right = int(max(foot[0], rim[0])+pixels/2)+1
        colors = _appearance(rgb[rim[1]:foot[1]+1, left:right].reshape(-1, 3))
        yield _candidate(xy, table, height, radius, *colors, "rgb_plane", .46+.2*support+.09*cap)


def _pixels(points, origin, projection, shape):
    p = (points - origin) @ projection.T
    if (p[:, 2] <= .01).any():
        return None
    u, v = np.rint(p[:, :2] / p[:, 2:]).astype(int).T
    if u.min() < 0 or v.min() < 0 or u.max() >= shape[1] or v.max() >= shape[0]:
        return None
    return v, u


def _select(candidates, cloud, low, bottom, lip, rgb, projection, origin):
    choices = []
    for c in candidates:
        x, y, _ = c["target_pose"]
        h, r = c["bottle_height_m"], c["bottle_radius_m"]
        outside = x+r+.010 < lip
        c["reachable"] = .30 <= x <= .66 and -.05 <= y <= .30
        c["clearance_ok"] = outside or (h < .210 and low+h+.03535+.010 < bottom-1e-9)
        yaw = math.atan2(y - .16758, x)
        u_rad = np.array([math.cos(yaw), math.sin(yaw)])
        u_lat = np.array([-u_rad[1], u_rad[0]])
        neighbors = [other["target_pose"][:2] for other in candidates if other is not c]
        delta = np.asarray(neighbors).reshape(-1, 2) - [x, y]
        gaps = np.linalg.norm(delta, axis=1)
        gap = min(gaps, default=1.)
        along, perp = delta @ u_rad, np.abs(delta @ u_lat)
        min_gaps = np.where((along > .028) & (perp > r+.020), .063, .072)
        isolated = np.all((gaps >= min_gaps) & ((gaps >= .090) | (along > .025) | (perp > r+.026)))
        if cloud is not None:
            xyz = cloud[0]
            # The fingers approach from the shoulder. The pull then heads
            # toward the clear-side waypoint, not a disk behind the bottle.
            mask = (xyz[:, 2] > low+.012) & (xyz[:, 2] < bottom-.009)
            offsets = xyz[mask, :2] - [x, y]
            dist = np.linalg.norm(offsets, axis=1)
            along = offsets @ u_rad
            approach = ((along >= -.085) & (along <= 0.) & (np.abs(offsets @ u_lat) < r+.025)
                        & (dist > r+.008))
            pull = np.array([min(.415, lip-r-.025, x)-x, .12-y])
            t = np.clip((offsets @ pull) / max(pull @ pull, 1e-12), 0., 1.)
            to_path = np.linalg.norm(offsets - t[:, None]*pull, axis=1)
            corridor = (t > .05) & (to_path < r+.028) & (dist > r+.012)
            clutter = approach | corridor
            if c["reachable"] and h < .19 and low+h+.057+.015 < bottom-1e-9 and np.count_nonzero(clutter) >= 8:
                # The short-bottle carry in v20 can clear a fallen neighbor.
                # Check finger height, palm and the lifted cylinder against every return.
                z = xyz[mask, 2][clutter] - low
                palm = np.hypot(np.maximum(.112+along[clutter], 0.), np.maximum(h/2-z, 0.))
                carried = np.hypot(np.maximum(to_path[clutter]-r, 0.), np.maximum(.057-z, 0.))
                isolated = isolated and np.all((z < h/2-.025) & (palm >= .048) & (carried >= .010))
                if isolated:
                    c["needs_raised_pull"] = True
            else:
                isolated = isolated and np.count_nonzero(clutter) < 8
        else:
            # RGB cannot measure arbitrary obstacles. Reject obscured flanks
            # rather than assuming that no second bottle means a clear grasp.
            lateral = np.array([origin[1]-y, x-origin[0]])
            lateral /= max(np.linalg.norm(lateral), 1e-6)
            for side in (-1, 1):
                strip = np.array([[*([x, y]+side*d*lateral), low+z] for d in (r+.012, r+.022, r+.03)
                                  for z in np.linspace(.008, .115, 20)])
                pixels = _pixels(strip, origin, projection, rgb.shape)
                if pixels is None or np.ptp(rgb[pixels], axis=0).max() > 35:
                    isolated = False
        c["isolated"] = bool(isolated)
        if c["isolated"] and c["reachable"] and c["clearance_ok"]:
            choices.append((min(.2, gap), outside, c["confidence"], -abs(y-.12), c))
    return choices


def _under_upright(xy, high):
    """Count high returns exactly within 45 mm, bounding dense-bin comparisons."""
    veto = np.zeros(len(xy), dtype=bool)
    if len(high) < 5:
        return veto
    bins = _xy_bins(high, .045)
    for (x, y), indices in _xy_bins(xy, .045).items():
        nearby = [i for a in (x-1, x, x+1) for b in (y-1, y, y+1)
                  for i in bins.get((a, b), ())]
        if len(nearby) < 5:
            continue
        neighbors = high[nearby]
        for start in range(0, len(indices), 128):
            batch = indices[start:start+128]
            counts = np.zeros(len(batch), dtype=int)
            for j in range(0, len(neighbors), 512):
                delta = xy[batch, None, :] - neighbors[j:j+512]
                counts += np.count_nonzero(np.sum(delta**2, axis=2) <= .045**2, axis=1)
                if np.all(counts >= 5):
                    break
            veto[batch] = counts >= 5
    return veto


def _axes(xy):
    centered = xy - xy.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    minor, major = np.ptp(centered @ axes, axis=0)
    return major, minor, axes[:, 1]


def _fallen_footprint(points, center, axis, radius, height):
    offsets = points[:, :2] - center
    along = np.abs(offsets @ axis)
    perp = np.abs(offsets @ [-axis[1], axis[0]])
    own = (along <= height/2 + .018) & (perp <= radius + .018)
    return along, perp, own


def _select_hook_y(points, center, axis, radius, height, upright_xy):
    """Prefer the original v16 hook; only search exposed ends when its dive is blocked."""
    x, y, h = points.T
    half_length = height / 2
    c, s = axis if axis[0] >= 0. else -axis
    _, _, own = _fallen_footprint(points, center, axis, radius, height)
    raised = ~own & (h > .024)

    def rear_at(yh):
        dy = yh - center[1]
        end = (half_length - s*dy)/c if c > 1e-8 else math.inf
        side = (radius + math.copysign(1., s)*c*dy)/abs(s) if abs(s) > 1e-8 else math.inf
        return center[0] + min(end, side)

    def clear(rear, xe, yh, width):
        pocket = raised & (x >= rear + .008) & (x <= xe + .018) & (np.abs(y - yh) < width)
        return np.count_nonzero(pocket) < 10

    nominal = min(center[1] + height/4, max(center[1], .035)) if abs(s) >= .55 else center[1] + s*half_length
    rear = rear_at(nominal)
    if clear(rear, min(.690, max(.575, rear + .060)), nominal, .032):
        return nominal, False
    if abs(s) < .55:
        return None

    # The tighter dive is only safe with the matching pull lane and v18 approach.
    lane = raised & (x >= .38) & (x < center[0] - .020)
    tried = [nominal]
    for d in (0., .015, -.015, .030, -.030, .045, -.045, .060, -.060, .070, -.070, .075, -.075):
        yh = center[1] + d
        if not -.02 <= yh <= .24 or abs(d) > abs(s)*(half_length - .010):
            continue
        if any(abs(yh - prev) < .004 for prev in tried):
            continue
        tried.append(yh)
        if any(ux > .50 and abs(yh - uy) < .105 for ux, uy in upright_xy):
            continue
        rear = rear_at(yh)
        xe = min(.690, max(.575, rear + .045))
        if rear <= center[0] - radius or xe - rear < .020:
            continue
        if clear(rear, xe, yh, .028) and np.count_nonzero(lane & (np.abs(y - yh) < .032)) < 10:
            return round(float(yh), 4), True
    return None


def _fallen_isolated(points, center, axis, radius, height, extract):
    x, y, h = points.T
    along, perp, own = _fallen_footprint(points, center, axis, radius, height)
    if extract:
        # A bottle aligned with the pull axis extends into its own corridor.
        half_length = height / 2.0
        blocked = (~own & (x >= .38) & (x < center[0] - .030)
                   & (np.abs(y - center[1]) < .060) & (h > .024))
        if np.count_nonzero(blocked) >= 15:
            return False
        # A deep rear end can force a pinch instead of the narrow hook.
        if center[0] + abs(axis[0])*half_length > .675:
            jaw = (~own & (along <= .055) & (perp > radius+.016)
                   & (perp < radius+.062) & (h > .024))
            return np.count_nonzero(jaw) < 10
        # The shared pull corridor is clear; emit checks the hook dive separately.
        return True
    # Discard low stereo table bleed, but keep testing both jaw clearances.
    blocked = (along <= .045) & (perp > radius + .018) & (perp < radius + .048) & (h > .024)
    return np.count_nonzero(blocked) < 10


def _fallen_bottles(rgb, cloud, low, bottom, lip, upright_xy):
    """Recover horizontal axes only on the low table after upright selection fails."""
    xyz, rows, cols = cloud
    x, y, z = xyz.T
    h = z - low
    band = ((h >= .012) & (h <= .082) & (x >= .25) & (x <= .82)
            & (y >= -.15) & (y <= .35))
    ids = np.flatnonzero(band)
    for center in upright_xy:
        ids = ids[np.linalg.norm(xyz[ids, :2] - center, axis=1) >= .065]
    high = xyz[(h >= .115) & (h <= .255), :2]
    ids = ids[~_under_upright(xyz[ids, :2], high)]
    if len(ids) < 55:
        return []
    xy, heights = xyz[ids, :2], h[ids]
    r, g, b = rgb[rows[ids], cols[ids]].astype(np.int16).T
    red, _ = _color_masks(r, g, b)
    # Blue lobby LEDs tint white labels. Only fallen blue bottles need saturation.
    fallen_blue = (b > 75) & (b - r > 35) & (b - g > 20)
    obstacles = xyz[(h > .012) & (z < bottom - .009)].copy()
    obstacles[:, 2] -= low
    results = []

    def emit(center, axis, is_red, n_col, n_fg, *, cap_body=None) -> bool:
        radius, height = (.031, .178) if is_red else (.032, .220)
        if cap_body is not None:
            # The cap midpoint is 10 mm inboard. A rolled label changes which
            # part of the body is visible, not the distance to its center.
            center = center - (height/2 - .010)*axis
            offsets = xy[cap_body] - center
            near = ((np.abs(offsets @ axis) <= .015)
                    & (np.abs(offsets @ [-axis[1], axis[0]]) <= radius))
            if np.count_nonzero(near) < 5:
                return False
        if any(math.dist(center, c["target_pose"][:2]) < .050 for c in results):
            return False
        x, y = center.tolist()
        extract = x > .460
        isolated = _fallen_isolated(obstacles, center, axis, radius, height, extract)
        hook = None
        if isolated and extract and x + abs(axis[0])*height/2 <= .675:
            hook = _select_hook_y(obstacles, center, axis, radius, height, upright_xy)
            isolated = hook is not None
        candidate = {
            "pose_type": "fallen", "bottle_yaw_rad": math.atan2(axis[1], axis[0]) % math.pi,
            "needs_extract": extract, "target_pose": [x, y, low+radius],
            "bottle_height_m": height, "bottle_radius_m": radius,
            "method": "rgbd_fallen_cluster", "reachable": .35 <= x <= .700 and -.02 <= y <= .24,
            "clearance_ok": True, "isolated": bool(isolated),
            "confidence": min(.96, .86+.05*min(1., n_col/100)+.05*min(1., n_fg/200)),
        }
        if hook is not None and hook[1]:
            candidate["hook_y_m"] = hook[0]
        results.append(candidate)
        return True

    # Keep a colored patch on a different body from acting as a loose cap.
    # A compact cap may itself have >=80 returns, so exclude cap-sized islands.
    foreground = np.flatnonzero(heights >= .015)
    owner = np.full(len(ids), -1, dtype=int)
    bodies = []
    for indices in _components(xy[foreground], .010, 80):
        group = foreground[indices]
        hp95 = np.percentile(heights[group], 95)
        if .048 <= hp95 <= .082:
            if np.ptp(xy[group], axis=0).max() >= .055:
                owner[group] = len(bodies)
            bodies.append((group, hp95))

    paired = np.zeros(len(ids), dtype=bool)

    def match_cap(source, base, caps, minimum, *, label=False):
        closest, limit = None, .145
        source_id = owner[source].max()
        for cap, tip in caps:
            # A low cap can have more pixels than a turned label strip and must still match.
            if paired[cap].any() or (label and len(cap) >= max(40, len(source)) and np.percentile(heights[cap], 95) >= .048):
                continue
            cap_id = owner[cap].max()
            if cap_id >= 0 and cap_id != source_id:
                continue
            delta = tip - base
            length = np.linalg.norm(delta)
            if minimum <= length <= limit:
                unit = delta/length
                # In a merged pile the nearest cap may belong to another bottle.
                off = xy[foreground] - (base + tip)*.5
                bridge = ((np.abs(off @ unit) <= .020)
                          & (np.abs(off @ [-unit[1], unit[0]]) <= .031))
                if np.count_nonzero(bridge) < 5:
                    continue
                closest, limit = (cap, tip, unit), length
        return closest

    # Resolve same-color label/cap pairs first, even across transparent PET.
    for color in (red, fallen_blue):
        pixels = np.flatnonzero(color)
        parts, caps = [], []
        # 5 mm bins keep adjacent red caps and labels separate across clear PET.
        for indices in _components(xy[pixels], .005, 15):
            part = pixels[indices]
            hp95 = np.percentile(heights[part], 95)
            span = np.ptp(xy[part], axis=0)
            if .020 <= hp95 <= .070 and span.max() < .055:
                caps.append((part, np.median(xy[part], axis=0)))
            if len(part) >= 40 and .048 <= hp95 <= .082:
                parts.append((part, span))
        if color is red:
            red_caps = caps
        # Rank all label/cap edges before a larger label can claim its neighbor's cap.
        nominal = .118 if color is red else .135
        edges = []
        for label, span in parts:
            front = xy[label]
            if span[0] > .080 or span.min() > .085:
                front = front[front[:, 0] <= front[:, 0].min()+.055]
            base = np.median(front, axis=0)
            body_id = owner[label].max()
            left = float(xy[label, 0].min())
            for cap, tip in caps:
                # A single candidate reuses the same ownership and bridge checks.
                match = match_cap(label, base, [(cap, tip)], .070, label=True)
                if match is None:
                    continue
                cap_id = owner[cap].max()
                same_owner = 0 if cap_id >= 0 and cap_id == body_id else 1
                key = (abs(np.linalg.norm(tip - base) - nominal), same_owner, -len(label), left)
                edges.append((key, label, body_id, match))
        for _, label, body_id, (cap, tip, axis) in sorted(edges, key=lambda edge: edge[0]):
            if paired[label].any() or paired[cap].any():
                continue
            count = len(label) + len(cap)
            body = bodies[body_id][0] if body_id >= 0 else label
            if emit(tip, axis, color is red, count, count, cap_body=body):
                paired[label] = paired[cap] = True

    # A rolled white back label can have almost no useful color. Associate a
    # loose red cap with the front body before falling back to ridge geometry.
    for group, hp95 in sorted(bodies, key=lambda item: xy[item[0], 0].min()):
        if paired[group].any():
            continue
        major, minor, axis = _axes(xy[group])
        merged = minor > .088 or major > .260
        # Match caps and count color on the exposed bottle, not the whole pile.
        active = group[xy[group, 0] <= xy[group, 0].min()+.060] if merged else group
        base = np.median(xy[active], axis=0)
        nr = np.count_nonzero(red[active])
        match = match_cap(active, base, red_caps, .065)
        if match is not None:
            cap, tip, cap_axis = match
            if not merged or tip[0] <= base[0]+.055:
                count = nr + np.count_nonzero(~np.isin(cap, active))
                if emit(tip, cap_axis, True, count, len(active), cap_body=active):
                    paired[group] = paired[cap] = True
                continue
        is_red = nr >= 15
        n_col = nr if is_red else np.count_nonzero(fallen_blue[active])
        if not is_red and n_col < 20:
            continue
        if merged:
            ridge = active[heights[active] >= max(.028, hp95-.022)]
            if len(ridge) < 2:
                continue
            length, _, axis = _axes(xy[ridge])
            if not length:
                continue
            center = base
        elif .095 <= major <= .260 and .035 <= minor <= .088:
            ridge = group[heights[group] >= max(.028, hp95-.022)]
            center = np.median(xy[ridge if len(ridge) else group], axis=0)
        else:
            continue
        emit(center, axis, is_red, n_col, len(active))
    return results


def _slot_state(xy, upper, lip, height, rgb, depth, cloud, origin, projection):
    if cloud is not None:
        xyz = cloud[0]
        above = (xyz[:, 2] > upper + .020) & (xyz[:, 2] < upper + .32)
        if (np.linalg.norm(xyz[above, :2] - xy, axis=1) < .059).sum() >= 8:
            return "occupied"

    def sample(points, color=False):
        pixels = _pixels(points, origin, projection, rgb.shape)
        if pixels is None:
            return None
        if depth is None or color:
            return rgb[pixels].astype(float)
        # RealSense no-returns reduce coverage, not clearance. Match _cloud.
        z = depth[pixels].astype(float)
        z = np.where((z > 0) & (z < 3), z, np.nan)
        return z - (points - origin) @ projection[2]

    # Observe the footprint and swept cylinder; a missing or foreground
    # return is not evidence of a clear surface. Allow sparse depth speckle.
    dx, dy = np.mgrid[-10:11, -10:11] * .004
    disk = dx**2 + dy**2 <= .04**2
    foot = np.column_stack((dx[disk]+xy[0], dy[disk]+xy[1], np.full(disk.sum(), upper)))
    base = sample(foot)
    volume = sample(np.vstack([foot[::5] + [0, 0, h] for h in np.linspace(.015, height, 14)]))
    if base is None or volume is None:
        return "unknown"
    if depth is not None:
        # A transparent object can return valid plane depth behind its label.
        patch = sample(foot, color=True)
        if (np.ptp(patch, axis=0).max() > 90
                or (np.abs(base) < .018).mean() < .88 or np.sum(base < -.022) >= 5
                or np.isfinite(volume).mean() < .88 or np.sum(volume < -.022) >= 5):
            return "unknown"
    else:
        # No depth: require a visible step exactly at the calibrated shelf
        # edge, plus an uninterrupted continuation of its colour through the slot.
        edge = np.column_stack((np.full(21, lip), np.linspace(-.04, .04, 21)+xy[1], np.full(21, upper)))
        front, back = sample(edge-[.009, 0, 0]), sample(edge+[.009, 0, 0])
        if front is None or back is None:
            return "unknown"
        color = np.median(base, axis=0)
        if (np.median(np.abs(front-back).max(axis=1)) < 22
                or np.abs(np.vstack((back, base, volume))-color).max() > 18):
            return "unknown"
    return "free"


def _slots(values):
    coords = np.asarray(values, dtype=float)
    if not len(coords):
        return []
    if coords.shape != (len(coords), 2) or not np.isfinite(coords).all():
        raise ValueError("expected finite slot xy pairs")
    return coords.tolist()


def _verify(data, candidates):
    pose, height, radius = data["verify_pose"], data["bottle_height_m"], data["bottle_radius_m"]
    # Allow only floating-point roundoff at the inclusive dimension limits.
    matches = [c for c in candidates if math.dist(c["target_pose"], pose) <= .025
               and (height < .205) == (c["bottle_height_m"] < .205)
               and abs(height-c["bottle_height_m"]) <= .015 + 1e-12
               and abs(radius-c["bottle_radius_m"]) <= .006 + 1e-12]
    match = matches[0] if len(matches) == 1 else None
    return {"status": "verified" if match else "not_verified", "upright": bool(match),
            "target_pose": match["target_pose"] if match else None, "confidence": match["confidence"] if match else 0,
            "candidates": candidates}


def _arm_candidates(arm, upright, cloud, low, bottom, lip, rgb, projection, origin):
    # Reflect the camera too: projecting a reflected point must give the same pixel.
    sign = 1 if arm == "left" else -1
    mirror = [1, sign, 1]
    seen = [dict(c, target_pose=(np.asarray(c["target_pose"])*mirror).tolist()) for c in upright]
    if sign < 0 and cloud is not None:
        cloud = cloud[0]*mirror, *cloud[1:]
    choices = _select(seen, cloud, low, bottom, lip, rgb, projection*mirror, origin*mirror)
    ranked = [((1, gap, outside, conf, distance), c) for gap, outside, conf, distance, c in choices]
    if cloud is not None:
        centers = [c["target_pose"][:2] for c in seen]
        fallen = _fallen_bottles(rgb, cloud, low, bottom, lip, centers)
        for c in fallen:
            if c["reachable"] and c["isolated"] and c["clearance_ok"]:
                x = c["target_pose"][0]
                ranked.append(((0, not c["needs_extract"], -x, c["confidence"]), c))
        seen.extend(fallen)
    if sign < 0:
        for c in seen:
            c["target_pose"][1] *= -1
            if "bottle_yaw_rad" in c:
                c["bottle_yaw_rad"] = (math.pi - c["bottle_yaw_rad"]) % math.pi
            if "hook_y_m" in c:
                c["hook_y_m"] *= -1
    return seen, ranked


def solve(data):
    cal = data["calibration"]
    k = np.asarray(cal["K"], dtype=float).reshape(3, 3)
    if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("invalid rectified camera intrinsics")
    t = _transform(cal["T_base_from_cam"])
    origin, rays = t[:3, 3], t[:3, :3] @ np.linalg.inv(k)
    low = data.get("table_z_m", data.get("low_table_z_m", -.440))
    upper = data.get("upper_z_m", -.175)
    lip = data.get("overhang_x_m", .560)
    bottom = data.get("overhang_bottom_z_m", -.191)
    if not all(map(math.isfinite, (low, upper, lip, bottom))) or not (low < bottom <= upper < origin[2]):
        raise ValueError("invalid shelf or camera height")
    arm = data.get("arm", "auto")
    surface = data.get("place_surface", "upper")
    if (arm not in ("auto", "left", "right") or surface not in ("upper", "low")
            or data.get("mode", "locate") not in ("locate", "verify")):
        raise ValueError("unsupported arm, surface or mode")
    verify = data.get("mode") == "verify"
    table = low
    if verify:
        support = data["verify_pose"][2] - data["bottle_height_m"]/2
        table = min((low, upper), key=lambda z: abs(support-z))
    with Image.open(data["frame"]["path"]) as image:
        if image.width * image.height > 8_500_000:
            raise ValueError("frame too large")
        if (cal.get("width", image.width), cal.get("height", image.height)) != image.size:
            raise ValueError("calibration resolution mismatch")
        rgb = np.asarray(image.convert("RGB"))
    depth = cloud = None
    path = data["frame"].get("depth_path")
    if path:
        if not path.endswith(".npy"):
            raise ValueError("expected .npy optical depth")
        depth = np.load(path, mmap_mode="r", allow_pickle=False)
        if depth.shape != rgb.shape[:2] or depth.dtype.kind != "f":
            raise ValueError("expected aligned floating point Z map")
        cloud = _cloud(depth, origin, rays)
        # First hit wins within 40 mm: retain the full cylinder whenever available.
        hits = chain(_cylinders(rgb, cloud, table, origin), _cap_anchored_bottles(rgb, cloud, table, origin))
    else:
        hits = _silhouette_candidates(rgb, table, origin, rays, t, k)
    candidates = []
    for hit in hits:
        if hit and all(math.dist(hit["target_pose"][:2], c["target_pose"][:2]) > .04 for c in candidates):
            candidates.append(hit)

    projection = np.linalg.inv(rays)
    tidy = surface == "low"
    support = low if tidy else upper
    defaults = ([[.58, y] for y in (.20, .12, .04, -.04, -.12, -.20)] if tidy
                else [[.63, .20], [.64, .105], [.64, .01], [.63, -.08]])
    slots = _slots(data.get("slots_xy_m", defaults))
    reserved = _slots(data.get("reserved_slots_xy_m", []))
    centers = [c["target_pose"][:2] for c in candidates] if table == support else []
    if depth is None and table != support:
        centers = [c["target_pose"][:2] for c in _silhouette_candidates(rgb, support, origin, rays, t, k) if c]
    spacing = .075 if tidy else .090
    # The counter above a low slot is not itself an object on the low table.
    slot_cloud = (cloud[0][cloud[0][:, 2] < bottom-.009],) if tidy and cloud is not None else cloud
    slot_cache = {}

    def slot_state(height):
        if height in slot_cache:
            return slot_cache[height]
        occupied, unknown, free = [], [], []
        for xy in slots:
            if any(math.dist(xy, other) < spacing for other in reserved + centers):
                occupied.append(xy)
                continue
            state = _slot_state(xy, support, lip, height, rgb, depth, slot_cloud, origin, projection)
            if state == "occupied":
                occupied.append(xy)
            elif state == "unknown" or (tidy and depth is None):
                unknown.append(xy)
            else:
                free.append(xy)
        info = {"occupied_slots": occupied, "unknown_slots": unknown}
        free = [xy for xy in free if all(math.dist(xy, p) >= spacing for p in occupied + unknown)]
        slot_cache[height] = info, free
        return info, free

    if verify:
        height = data["bottle_height_m"]
        info, _ = slot_state(height)
        if "return_xy_m" in data:
            # A reverse pick is not permission to lower onto a now-obstructed table.
            xy = _slots([data["return_xy_m"]])[0]
            info["return_free"] = depth is not None and _slot_state(
                xy, low, lip, height, rgb, depth, cloud, origin, projection) == "free"
        return {**info, **_verify(data, candidates)}

    def organized(c):
        return (tidy and c.get("pose_type") != "fallen"
                and any(math.dist(c["target_pose"][:2], xy) < .055 for xy in slots))

    arms = ("left", "right") if arm == "auto" else (arm,)
    ranked, views = [], {}
    for side in arms:
        seen, choices = _arm_candidates(side, candidates, cloud, low, bottom, lip, rgb, projection, origin)
        views[side] = seen
        ranked.extend((key, side, c) for key, c in choices if not organized(c))
    ranked.sort(key=lambda item: item[0], reverse=True)  # Stable: left wins ties.
    for _, side, c in ranked:
        height, radius = c["bottle_height_m"], c["bottle_radius_m"]
        info, free = slot_state(height)
        sign = 1 if side == "left" else -1
        free = [xy for xy in free if -.10 <= sign*xy[1] <= .30]
        if tidy:
            free = [xy for xy in free if .45 <= xy[0] <= .66 and math.dist(c["target_pose"][:2], xy) >= .085
                    and (xy[0]+radius+.010 < lip or (height < .21 and low+height+.03535+.010 < bottom-1e-9))]
        else:
            free = [xy for xy in free if lip+radius+.010 <= xy[0] <= .70]
        if not free:
            continue
        if side == "right" or tidy:
            free.sort(key=lambda xy: (sign*xy[1] < 0, abs(xy[1]-c["target_pose"][1])))
        if tidy:
            info["place_surface"] = "low"
        seen = views[side]
        if c.get("pose_type") != "fallen":
            c["pose_type"] = "upright"
            seen = seen[:len(candidates)]
        return {**info, **c, "arm": side, "table_z_m": low, "place_pose": [*free[0], support+height/2],
                "candidates": seen}

    _, side, fallback = ranked[0] if ranked else (None, max(views, key=lambda a: len(views[a])), None)
    info, _ = slot_state(fallback["bottle_height_m"] if fallback else .245)
    status = "no_slot" if fallback else "blocked" if any(not organized(c) for c in views[side]) else "no_target"
    return {**info, "status": status, "candidates": views[side], "target_pose": None, "confidence": 0}
