"""Reading distances out of whatever depth source is wired to the card.

Three shapes reach this card and only the first is precise:

  `image/depth-zlib`   zlib of 640x480 little-endian uint16 millimetres, 0
                       meaning "no reading". Published by perception's
                       `visual_depth` (monocular) and by the RealSense driver
                       (a real depth camera), so one decoder serves both.
  `data/json`          `visual_depth`'s summary — three numbers, one per
                       vertical third. Enough to avoid a wall, not enough to
                       say how far away the chair is.
  nothing              the card refuses to start.

Deliberately free of the plugin and of ROS: a zlib buffer in, numbers out, so
the geometry is testable without a camera. The encoder's contract is mirrored
rather than imported — `perception/plugins/visual_depth.py::encode_depth` is in
a different bundle and a different image, and a test that needs both installed
is a test nobody runs.

── the rule that runs through all of it ─────────────────────────────────────

**Zero means "no reading", never "zero metres".** The encoder writes 0 for
anything out of range, and an obstacle at 0.0 m is the most alarming thing a
navigation policy can be told. Every function here filters invalid samples
before doing arithmetic, and returns `None` rather than a number when nothing
valid is left — the same null-versus-zero distinction `motus.odom/1` is built
around, for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import zlib

import numpy as np

# Fixed by the renderer and by the encoder — see perception's visual_depth.
WIDTH = 640
HEIGHT = 480

# Percentile used for "how far is the thing in this box". Not the minimum: a
# monocular depth map has a scatter of near-zero outliers on every object edge,
# and one of them would report the target a metre closer than it is. Not the
# mean either: a box around a chair contains a great deal of floor and wall.
TARGET_PERCENTILE = 25

# Percentile for "how close is the nearest obstacle in this band". Lower,
# because here the near tail is the signal rather than the noise — the same
# choice, and the same number, perception's own `summarize_depth` makes.
OBSTACLE_PERCENTILE = 5

# Bands, left to right. Named rather than indexed so a caller cannot get the
# order wrong, and matching `visual_depth`'s summary keys so the degraded path
# and the precise path are interchangeable.
BANDS = ("left", "center", "right")

# Rows to consider when looking for obstacles: the middle band of the image.
# The top of a frame is ceiling and sky, the bottom is the floor directly under
# the robot — both are always "close" and neither is something to steer around.
OBSTACLE_ROW_SPAN = (0.35, 0.85)


class DepthError(ValueError):
    """A depth payload that cannot be decoded into a map."""


def observation_ms(depth, fallback=None):
    """First receipt of the pixels used by this observation."""
    return (depth or {}).get("frame_id", fallback)


def geometry_ms(depth, fallback=None):
    """Best available host-time reference for the original image geometry."""
    depth = depth or {}
    return depth.get("capture_ms") or depth.get("obstacle_driver_ms") or observation_ms(depth, fallback)


def image_time_bound_ms(depth, fallback=None):
    """The image existed by this host time, even when its source clock is unmapped."""
    stamp = geometry_ms(depth, fallback)
    if not depth or depth.get("capture_ms") or depth.get("obstacle_driver_ms"):
        return stamp
    pair = depth.get("target_observation")
    if (pair is not None and depth.get("source_key") is not None and depth["source_key"] == pair.source_key
            and depth.get("source_stamp_ns") is not None
            and depth["source_stamp_ns"] == pair.depth.get("source_stamp_ns") == pair.detections.get("source_stamp_ns")
            and pair.detector_receipt_ms is not None and stamp is not None):
        return min(stamp, pair.detector_receipt_ms)
    return stamp


def state_ms(depth, fallback=None):
    """Time of the measured state to which these pixels can be registered."""
    candidate = (depth or {}).get("compensation")
    return candidate.reference_ms if candidate is not None else geometry_ms(depth, fallback)


def state_deadline_ms(depth, age_ms, fallback=None):
    candidate = (depth or {}).get("compensation")
    stamp = observation_ms(depth, fallback)
    if stamp is None:
        return None
    deadline = stamp + age_ms
    return min(deadline, candidate.deadline_ms) if candidate is not None else deadline


def opening_lateral_shift(before, after, fx, cx, cy):
    """Measure lateral displacement from two unambiguous, level doorway edges."""
    row = round(cy)
    if before.shape != after.shape or not 0 <= row < before.shape[0]:
        return None
    edges = []
    for frame in (before, after):
        band = max(1, frame.shape[0] // 40)
        line = np.median(frame[max(0, row - band):row + band + 1], axis=0)
        with np.errstate(invalid="ignore"):
            jump = np.diff(line)
        near = np.minimum(line[:-1], line[1:])
        candidates = np.flatnonzero(np.isfinite(jump) & (near > 0.) & (abs(jump) >= .25))
        candidates = candidates[np.argsort(near[candidates])]
        if len(candidates) < 2 or (len(candidates) > 2 and near[candidates[2]] - near[candidates[1]] < .15):
            return None
        left, right = sorted(candidates[:2])
        ranges = near[[left, right]]
        if jump[left] <= 0. or jump[right] >= 0. or abs(ranges[0] - ranges[1]) > .08:
            return None
        edges.append((ranges, (np.array([left, right]) + .5 - cx) * ranges / fx))
    (first_range, first), (last_range, last) = edges
    delta = last - first
    # Both edges must support the same lateral motion without changing depth.
    if np.max(abs(last_range - first_range)) > .02 or abs(delta[0] - delta[1]) > .01:
        return None
    return float(delta.mean())


def decode(payload: bytes) -> np.ndarray:
    """A `image/depth-zlib` buffer as a 640x480 float array of metres.

    Invalid samples come back as `np.nan`, not 0.0, so any arithmetic on them
    propagates instead of quietly reading as "touching the robot".
    """
    try:
        raw = zlib.decompress(payload)
    except zlib.error as exc:
        raise DepthError(f"not a zlib buffer: {exc}") from exc

    expected = WIDTH * HEIGHT * 2
    if len(raw) != expected:
        # Refused rather than reshaped. The renderer silently drops a short
        # buffer and shows a blank panel with nothing in any log; a consumer
        # that steers a robot must not inherit that behaviour.
        raise DepthError(
            f"expected {expected} bytes ({WIDTH}x{HEIGHT} uint16), got {len(raw)}")

    millimetres = np.frombuffer(raw, dtype="<u2").reshape(HEIGHT, WIDTH)
    metres = millimetres.astype(np.float32) / 1000.0
    metres[millimetres == 0] = np.nan
    return np.frombuffer(metres.tobytes(), dtype=metres.dtype).reshape(metres.shape)



def has_valid_returns(frame: np.ndarray | None) -> bool:
    return frame is not None and bool((np.isfinite(frame) & (frame > 0.)).any())


def _valid(patch: np.ndarray) -> np.ndarray:
    return patch[np.isfinite(patch) & (patch > 0)]


def _box_slices(shape, bbox_norm):
    height, width = shape
    x1, y1, x2, y2 = bbox_norm
    left = max(0, min(width - 1, int(x1 * width)))
    right = max(left + 1, min(width, int(x2 * width)))
    top = max(0, min(height - 1, int(y1 * height)))
    bottom = max(top + 1, min(height, int(y2 * height)))
    return slice(top, bottom), slice(left, right)


def box_median(depth_m, bbox_norm):
    valid = _valid(depth_m[_box_slices(depth_m.shape, bbox_norm)])
    return float(np.median(valid)) if valid.size else None


def box_median_agrees(depth_m, bbox_norm, expected, tolerance):
    median = box_median(depth_m, bbox_norm)
    return median is not None and abs(median - expected) <= tolerance


def sample_box(depth_m: np.ndarray, bbox_norm) -> float | None:
    """Representative optical depth in a normalized detection box."""
    valid = _valid(depth_m[_box_slices(depth_m.shape, bbox_norm)])
    if valid.size == 0:
        return None
    return round(float(np.percentile(valid, TARGET_PERCENTILE)), 3)


@dataclass(frozen=True)
class CropMask:
    """Owned native-depth pixels selected through a registered detector view."""

    top: int
    left: int
    shape: tuple
    pixels: bytes

    def apply(self, image):
        mask = np.frombuffer(self.pixels, dtype=bool).reshape(self.shape)
        rows = slice(self.top, self.top + self.shape[0])
        cols = slice(self.left, self.left + self.shape[1])
        if image[rows, cols].shape != mask.shape:
            return np.full_like(image, np.nan)
        result = np.full_like(image, np.nan)
        result[rows, cols] = np.where(mask, image[rows, cols], np.nan)
        return result


def unproject_pixel(u: float, v: float, z: float, *, fx: float, fy: float,
                    cx: float, cy: float) -> tuple[float, float, float]:
    """Pinhole sample in optical axes (right, down, forward), using axial depth."""
    return (u - cx) * z / fx, (v - cy) * z / fy, z


@dataclass(frozen=True)
class TargetProjection:
    """Optical rays mapped to horizontal forward/left displacements from the lens."""

    fx: float
    cx: float
    fy: float = 1.
    cy: float = 0.
    rotation: tuple = ((0., 0., 1.), (-1., 0., 0.))

    def point(self, u, v, z):
        x, y, z = unproject_pixel(u, v, z, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy)
        return tuple(a * x + b * y + c * z for a, b, c in self.rotation)


def front_surface(depth_m, bbox_norm, intrinsics, ground=None):
    """Level-camera compatibility result for a coherent surface."""
    projection = TargetProjection(*intrinsics.for_width(depth_m.shape[1]))
    sample, _ = _person_surface(depth_m, bbox_norm, projection, ground)
    return np.array(projection.point(*sample)) if sample is not None else None


def person_box_measurement(depth_m, box, intrinsics, ground=None):
    """Level-camera box optical Z and independent front in forward/left metres."""
    projection = TargetProjection(*intrinsics.for_width(depth_m.shape[1]))
    x0, y0, x1, y1 = box
    h, w = depth_m.shape
    sample, front = target_samples(depth_m, box, ((x0 + x1) * w / 2, (y0 + y1) * h / 2),
                                   projection, ground, person=True)
    return (sample[2] if sample else None,
            np.array(projection.point(*front)) if front else None)


def target_samples(image, box, pixel, projection, ground=None, *, person=False):
    """Measured pixel nearest the box percentile, and independent coherent person front."""
    rows, cols = _box_slices(image.shape, box)
    patch = image[rows, cols]
    valid = np.isfinite(patch) & (patch > 0.)
    if person and ground is not None:
        valid &= ~ground[rows, cols]
    if not valid.any():
        return None, None
    z = round(float(np.percentile(patch[valid], TARGET_PERCENTILE)), 3)
    front, split = _person_surface(image, box, projection, ground) if person else (None, None)
    if split is not None and z < split:
        return front, front
    # Percentiles can interpolate. Select the closest supporting depth and break
    # ties by image distance to the detector centre, then raster order.
    difference = np.where(valid, np.abs(patch - z), np.inf)
    yy, xx = np.nonzero(difference == difference.min())
    u, v = pixel
    i = np.argmin((xx + cols.start - u) ** 2 + (yy + rows.start - v) ** 2)
    return (int(xx[i]) + cols.start, int(yy[i]) + rows.start, float(patch[yy[i], xx[i]])), front


def _person_surface(depth_m, bbox_norm, projection, ground):
    rows, cols = _box_slices(depth_m.shape, bbox_norm)
    patch = depth_m[rows, cols]
    if min(patch.shape) < 3:
        return None, None
    valid = np.isfinite(patch) & (patch > 0.)
    if ground is not None:
        valid &= ~ground[rows, cols]
    windows = np.lib.stride_tricks.sliding_window_view(np.where(valid, patch, np.nan), (3, 3))
    low = windows.min(axis=(-2, -1))
    high = windows.max(axis=(-2, -1))
    supported = high - low <= .08
    if not supported.any():
        return None, None
    centre = windows[:, :, 1, 1]
    u = np.arange(cols.start + 1, cols.stop - 1)
    v = np.arange(rows.start + 1, rows.stop - 1)[:, None]
    forward, left = projection.point(u, v, 1.)
    horizontal_range = np.where(supported, centre * np.hypot(forward, left), np.inf)
    row, col = np.unravel_index(np.argmin(horizontal_range), horizontal_range.shape)
    middle = centre.shape[0] // 2
    bottom = 3 * centre.shape[0] // 4
    occluded_below = None
    if middle > 0 and row >= middle:
        # A low occluder can enter a person's box without belonging to the
        # person. Require a separate measured upper surface, and for a near
        # layer extending above the bottom quarter, evidence at a lower
        # corner where the occluder continues out of the detection box.
        edge = bottom if row >= bottom else middle
        upper = centre[:edge][supported[:edge]]
        if upper.size >= 9 and float(np.percentile(upper, TARGET_PERCENTILE) - centre[row, col]) > .60:
            ordered = np.sort(centre[supported])
            gaps = np.flatnonzero(np.diff(ordered) > .40)
            for gap in gaps:
                split = ordered[gap + 1]
                if centre[row, col] < split <= upper.min():
                    if row < bottom and not np.any(supported[-1, [0, -1]] & (centre[-1, [0, -1]] < split)):
                        continue
                    occluded_below = split
                    horizontal_range[centre < split] = np.inf
                    row, col = np.unravel_index(np.argmin(horizontal_range), horizontal_range.shape)
                    break
            if occluded_below is None and row >= bottom:
                lower = _wide_lower_occluder(depth_m, ground, rows, cols, centre, supported, row, col)
                if lower is not None:
                    horizontal_range[lower] = np.inf
                    row, col = np.unravel_index(np.argmin(horizontal_range), horizontal_range.shape)
                    occluded_below = float(centre[row, col])
    return (cols.start + col + 1, rows.start + row + 1, float(centre[row, col])), occluded_below


def _wide_lower_occluder(depth_m, ground, rows, cols, centre, supported, row, col):
    """Recognize a lower occluder whose sloped top bridges the global depth gap."""
    near = centre[row, col]
    middle = len(centre) // 2
    upper = centre[:middle][supported[:middle]]
    if upper.size < 9 or upper.min() - near <= .40:
        return None
    y, x = rows.start + row + 1, cols.start + col + 1
    width = cols.stop - cols.start
    for end in (cols.start - width // 2, cols.stop - 1 + width // 2):
        if not 0 <= end < depth_m.shape[1]:
            continue
        strip = np.s_[y - 1:y + 2, min(x, end):max(x, end) + 1]
        if ground is not None and ground[strip].any():
            continue
        band = depth_m[strip]
        if not np.all((band > 0.) & (np.abs(band - near) <= .08)):
            continue
        # A separate hand or foot in the box keeps its own standoff constraint.
        layer = supported & (centre < near + .40)
        layer[:middle] = False
        return _connected_surface(layer, row, col)
    return None


def _connected_surface(mask, row, col):
    """Four-connected component of coherent samples, filled one scanline at a time."""
    found = np.zeros_like(mask)
    pending = [(row, col)]
    while pending:
        y, x = pending.pop()
        if found[y, x]:
            continue
        line = mask[y]
        left = np.flatnonzero(~line[:x])
        right = np.flatnonzero(~line[x:])
        lo = left[-1] + 1 if left.size else 0
        hi = x + right[0] if right.size else len(line)
        found[y, lo:hi] = True
        for other in (y - 1, y + 1):
            if 0 <= other < len(mask):
                run = mask[other, lo:hi] & ~found[other, lo:hi]
                starts = np.flatnonzero(run & ~np.r_[False, run[:-1]])
                pending.extend((other, lo + i) for i in starts)
    return found


def sample_point(depth_m: np.ndarray, position, window: float = 0.05) -> float | None:
    """Distance at a centre point, sampling a small window around it.

    The degraded path, used when vop is publishing without `bbox`. `position`
    is vop's centre-relative pair in -1..1. A window rather than one pixel
    because a single sample of a monocular depth map is noise.
    """
    return sample_box(depth_m, point_window(depth_m.shape, position, window))


def point_window(shape, position, window=0.05):
    """Normalized support of the point-only detector depth sample."""
    height, width = shape
    x, y = position
    half_w, half_h = window, window * width / height
    return ((x + 1) / 2 - half_w, (y + 1) / 2 - half_h,
            (x + 1) / 2 + half_w, (y + 1) / 2 + half_h)


def nearest_by_band(depth_m: np.ndarray) -> dict:
    """Closest obstacle in each vertical third, or None where nothing is valid.

    Restricted to `OBSTACLE_ROW_SPAN`: the floor under the robot's feet is
    always the closest thing in the frame and is never what it should turn to
    avoid.
    """
    height, width = depth_m.shape

    top = int(height * OBSTACLE_ROW_SPAN[0])
    bottom = int(height * OBSTACLE_ROW_SPAN[1])
    rows = depth_m[top:bottom, :]

    out = {}
    edges = [round(i * width / len(BANDS)) for i in range(len(BANDS) + 1)]
    for i, name in enumerate(BANDS):
        valid = _valid(rows[:, edges[i]:edges[i + 1]])
        out[name] = (round(float(np.percentile(valid, OBSTACLE_PERCENTILE)), 3)
                     if valid.size else None)
    return out


def bands_from_summary(summary: dict) -> dict:
    """The same three numbers out of `visual_depth`'s json summary.

    The degraded path. `visual_depth` already computed these with the same
    percentile over the whole frame height, so they are slightly more
    pessimistic than `nearest_by_band` — it has no way to exclude the floor.
    Kept anyway: a card with only the summary wired can still avoid a wall.
    """
    regions = (summary or {}).get("nearest_by_region") or {}
    return {name: regions.get(name) for name in BANDS}


# ── the corridor: what the robot will actually drive through ─────────────────


_GROUND_TOLERANCE_M = 0.025
_MIN_OBSTACLE_HEIGHT_M = .20


def _floor_seed(depth_m, horizontal, vertical):
    """Identify a broadly supported floor in this rectified optical depth frame.

    Fit Y = a*X + b*Z + c from below the obstacle crop. The camera coordinates
    have positive Y down. A plausible floor is below the camera, roughly
    horizontal, and has support both across the image and along depth.
    """
    height, width = depth_m.shape
    fx, cx = horizontal.for_width(width)
    source_height, fy, cy = vertical
    scale = height / source_height
    fy, cy = fy * scale, (cy + 0.5) * scale - 0.5
    u = (np.arange(width) - cx) / fx
    v = (np.arange(height) - cy) / fy

    bottom = slice(int(height * OBSTACLE_ROW_SPAN[1]), height, 4)
    columns = slice(width // 16, width - width // 16, 4)
    seed = depth_m[bottom, columns]
    count = seed.shape[1]
    narrow = max(2, count // 8)
    quarter = max(narrow, count // 4)
    valid = np.isfinite(seed) & (seed > 0.10) & (seed < 4.0)
    if min(seed.shape) < 3 or valid.sum() < 6:
        return None
    x = (u[columns][None, :] * seed)[valid]
    y = (v[bottom][:, None] * seed)[valid]
    z = seed[valid]
    points = np.column_stack((x, z, np.ones_like(z)))

    if not (np.isfinite(points).all() and np.isfinite(y).all()):
        return None

    positions = np.nonzero(valid)[1]
    all_points = np.ones(len(z), dtype=bool)

    def on_ground(distance):
        # Be stricter above the plane to retain low obstacles.
        return (distance >= -0.020) & (distance <= _GROUND_TOLERANCE_M)

    def fit(inliers, *, near_thirds=(0, 1, 2), visible_span=None,
            window_halves=False, near_wall=False):
        start, end = visible_span or (0, seed.shape[1])
        visible = (positions >= start) & (positions < end)
        min_inliers = 0.6 * seed.shape[0] * (end - start)
        inliers = inliers & visible
        if np.count_nonzero(inliers) < 3:
            return None
        first_tolerance = _GROUND_TOLERANCE_M if near_thirds is None else 0.05
        for tolerance in (first_tolerance, _GROUND_TOLERANCE_M, _GROUND_TOLERANCE_M):
            try:
                a, b, c = np.linalg.lstsq(points[inliers], y[inliers], rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
            inliers = visible & (np.abs(a * x + b * z + c - y) <= tolerance)
            if inliers.sum() < min_inliers:
                return None
        if not (0.15 <= c <= 2.0 and np.hypot(a, b) <= 0.5):
            return None
        near, far = np.percentile(z[inliers], [10, 90])
        if far - near < 0.1:
            return None
        support = np.zeros_like(valid)
        support[valid] = inliers
        thirds = np.array_split(support, 3, axis=1)
        if window_halves:
            if any(part.mean() < 0.65 for part in np.array_split(support[:, start:end], 2, axis=1)):
                return None
        elif near_thirds is None:
            if sum(third.mean() >= 0.50 for third in thirds) < 2:
                return None
        elif any(thirds[third].mean() < 0.65 for third in near_thirds):
            return None

        def residual(rows, cols):
            return (v[rows, None] - a * u[None, cols] - b) * depth_m[rows, cols] - c

        # Verify the fit farther into the scene to reject a raised platform
        # occupying most of the bottom band. Only project the sampled columns
        # until a candidate passes the checks.
        far_end = 0.78 if visible_span is not None else 0.7375
        far_start = int(height * 0.69)
        sampled = residual(slice(far_start, None), columns)
        far_count = int(height * far_end) - far_start
        if near_wall:
            # A close back wall can hide the original verification band.
            # Require measured foreground or floor throughout that occluded
            # region, then verify a disjoint strip of the original height
            # immediately above the near fit.
            end_row = bottom.start - far_start
            if not 0 < far_count < end_row:
                return None
            upper = sampled[:end_row - far_count]
            explained = np.isfinite(upper) & ((upper < -2 * _GROUND_TOLERANCE_M) | on_ground(upper))
            if any(part.mean() < .80 for part in np.array_split(explained, 3, axis=1)):
                return None
            farther = on_ground(sampled[end_row - far_count:end_row])
        else:
            farther = on_ground(sampled[:far_count])
        far_thirds = np.array_split(farther, 3, axis=1)
        verified = near_thirds if visible_span is not None else (0, 1, 2)
        if window_halves:
            far_support = [part.mean() for part in np.array_split(farther[:, start:end], 2, axis=1)]
            if min(far_support) < .06 or max(far_support) < .35:
                return None
        else:
            far_support = [far_thirds[third].mean() for third in verified]
        one_far_side = sum(support >= 0.06 for support in far_support) < 2
        if one_far_side and max(far_support) < 0.35:
            return None
        # Veto a substantial measured surface below the proposed floor.
        # This rejects a raised platform even if its top fits one patch.
        below = sampled > 2 * _GROUND_TOLERANCE_M
        if end - start <= quarter and below[:, start:end].mean() >= .12:
            return None
        if any(third.mean() >= 0.12 for third in np.array_split(below, 3, axis=1)):
            return None
        keep_columns = None
        if visible_span is not None:
            # Each excluded side must show a foreground occlusion. Returns
            # below the candidate can reveal a raised platform.
            occlusion_margin = 2 * _GROUND_TOLERANCE_M
            for excluded in (slice(0, start), slice(end, seed.shape[1])):
                side = sampled[bottom.start - far_start::bottom.step, excluded]
                if not side.size:
                    continue
                observed = valid[:, excluded]
                foreground = observed & (side < -occlusion_margin)
                below = observed & (side > occlusion_margin)
                if (observed.mean() >= .20 and foreground.mean() < .2) or below.mean() >= .2:
                    return None
            # The occluded sides did not verify this plane. Keep their returns
            # available to obstacle detection even if they touch the plane.
            keep_columns = np.ones(width, dtype=bool)
            if start:
                keep_columns[:columns.start + start * columns.step] = False
            if end < seed.shape[1]:
                keep_columns[columns.start + end * columns.step:] = False
            if end - start <= quarter:
                # The edge of a narrow window can still include a jamb.
                # A return where the jamb crosses the plane is not floor.
                keep_columns &= on_ground(residual(bottom, slice(None))).mean(axis=0) >= .65
                if not keep_columns.any():
                    return None
        ground = on_ground(residual(slice(None), slice(None)))
        if keep_columns is not None:
            ground[:, ~keep_columns] = False
        normal = np.array([a, -1., b, c]) / np.linalg.norm([a, -1., b])
        errors = (a * x[inliers] + b * z[inliers] + c - y[inliers]) * -normal[1]
        scatter = max(.001, 1.4826 * np.median(abs(errors - np.median(errors))))
        return normal, ground, scatter, near, far

    ground = fit(all_points)
    if ground is not None:
        return ground

    # A foreground box can bias the seed fit even when most samples are floor.
    # Seed from the outside of the image and verify against the full bottom band.
    third = seed.shape[1] // 3
    left, right = positions < third, positions >= 2 * third
    for outside in (left | right, left, right):
        ground = fit(outside, near_thirds=(0, 2))
        if ground is not None:
            return ground

    # A box against one side can hide most of that third. Require the same
    # plane in the centre and the other side, both in the seed and farther away.
    visible_spans = (((0, 1), (0, seed.shape[1] - third)),
                     ((1, 2), ((seed.shape[1] + 2) // 3, seed.shape[1])))
    for near_thirds, span in visible_spans:
        ground = fit(all_points, near_thirds=near_thirds, visible_span=span)
        if ground is not None:
            return ground

    # A near box can bias the full-width fit. Seed hypotheses on narrow
    # strips farther out, then verify them against the independent near band.
    farther_rows = slice(int(height * 0.72), bottom.start, 4)
    farther = depth_m[farther_rows, columns]
    farther_x = u[columns] * farther
    farther_y = v[farther_rows, None] * farther
    for patch in np.array_split(np.arange(farther.shape[1]), 6):
        patch_z = farther[:, patch]
        usable = np.isfinite(patch_z) & (patch_z > .10) & (patch_z < 4.)
        patch_z = patch_z[usable]
        if patch_z.size < 12 or np.ptp(patch_z) < .15:
            continue
        patch_points = np.column_stack((farther_x[:, patch][usable], patch_z,
                                       np.ones_like(patch_z)))
        patch_y = farther_y[:, patch][usable]
        a, b, c = np.linalg.lstsq(patch_points, patch_y, rcond=None)[0]
        if np.mean(np.abs(patch_points @ (a, b, c) - patch_y) <= _GROUND_TOLERANCE_M) < .80:
            continue
        ground = fit(np.abs(a * x + b * z + c - y) <= _GROUND_TOLERANCE_M,
                     near_thirds=None)
        if ground is not None:
            return ground

    # Mixed centre returns can bias a fit even when the outer third is clear.
    # Verify the centre and the visible side, including a check for lower surfaces.
    for (near_thirds, span), edge in zip(visible_spans, (left, right)):
        ground = fit(edge, near_thirds=near_thirds, visible_span=span)
        if ground is not None:
            return ground

    # A wide obstacle can cover the centre and leave a continuous strip on
    # only one side. Require support in both halves of that strip and leave
    # all returns on the occluded side available to obstacle detection.
    visible = 2 * count // 5
    for edge, span in ((left, (0, visible)), (right, (count - visible, count))):
        ground = fit(edge, visible_span=span, window_halves=True)
        if ground is not None:
            return ground

    # Two foreground surfaces can leave a continuous strip of floor in the
    # middle. Apply the same support checks and require occlusion on both sides.
    start = (count - visible) // 2
    ground = fit(all_points, visible_span=(start, start + visible),
                 window_halves=True)
    if ground is not None:
        return ground

    # An oblique view can leave a narrower floor strip away from the centre.
    # Keep the same near/far checks and retain all depth outside the strip.
    if count <= narrow:
        return None
    last = count - narrow
    for start in (0, *range(1, last, max(1, narrow // 8)), last):
        ground = fit(all_points, visible_span=(start, start + narrow),
                     window_halves=True)
        if ground is not None:
            return ground

    # Far floor can be visible on the inner part of an edge strip while its
    # outer rays are occluded. Validate both halves across the whole strip.
    for start in (0, count - quarter):
        ground = fit(all_points, visible_span=(start, start + quarter),
                     window_halves=True)
        if ground is not None:
            return ground
    return fit(all_points, near_wall=True)


@dataclass(frozen=True, eq=False)
class SurfaceEvidence:
    """One exposure in optical coordinates. A supported plane has n·p + d = height."""
    ground: np.ndarray
    obstacle: np.ndarray
    unknown: np.ndarray
    height_m: np.ndarray
    height_sigma_m: np.ndarray
    ground_planes: np.ndarray
    ground_support: np.ndarray
    source_stamp_ns: int | None
    pose_frame: tuple | None
    capture_transform: np.ndarray | None
    weak_points: np.ndarray
    weak_plane_ids: np.ndarray
    ground_reference: np.ndarray  # measured optical XYZ, supporting plane and height sigma
    ground_reference_stamps: np.ndarray
    calibration: tuple
    revision: object = field(default_factory=object, init=False, repr=False)

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                # The projection and target mask cross timer threads. A bytes
                # owner also prevents a consumer from re-enabling writes.
                backing = getattr(value.base, "base", None)
                if not isinstance(backing, bytes) or value.flags.writeable:
                    frozen = np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
                    object.__setattr__(self, name, frozen)


def _vertical_structure(z, fy, u, v, up):
    """Contiguous, near-constant range along a vertical line at several baselines.

    The endpoints span at least a few centimetres at their measured range.
    A single column can support a post. Never bridge missing rows.
    """
    rows = z.shape[0]
    hits = np.zeros(z.shape, bool)
    tilted = abs(up[2]) > 1e-6 or abs(up[0]) > 1e-6
    # Geometric spacing bounds the work while giving both close walls and
    # distant slender posts a baseline appropriate to their angular size.
    for length in (4, 8, 16, 32, 64, 128):
        if rows <= length:
            break
        first, last = z[:-length], z[length:]
        span = length * first / fy
        with np.errstate(invalid="ignore"):
            delta = last - first
            vertical = abs(delta) <= .27 * span
            if tilted:
                # Measure the direction of the sampled 3-D segment against
                # body up. A pitched camera sees changing Z on a vertical face.
                dx = u * delta
                dy = v[:-length] * delta + (length / fy) * last
                rise = up[0]*dx + up[1]*dy + up[2]*delta
                # An oblique side face may span a diagonal along the wall.
                # Keep the optical face when it spans actual body height.
                vertical &= abs(rise) >= .018
                vertical |= dx*dx + dy*dy + delta*delta <= (1. + .27**2) * rise*rise
            line = (span >= .018) & ((span < .036) | (length == 4)) & vertical
        if not line.any():
            continue
        # Inspect original rows, including intermediate holes. Processing only
        # plausible columns keeps a one-pixel post inexpensive.
        active = np.flatnonzero(line.any(axis=0))
        count = len(active)
        # Walls commonly cover a contiguous column range. Keep those arrays as
        # row-major views instead of repeatedly gathering full-height columns.
        if active[-1] - active[0] + 1 == count:
            active = slice(active[0], active[-1] + 1)
        a, b, supported = first[:, active], last[:, active], line[:, active]
        delta, tolerance = b - a, .003 + .001*a
        for i in range(1, length):
            expected = a + delta * (i/length)
            supported &= abs(z[i:rows-length+i, active] - expected) <= tolerance
        # A difference array paints each confirmed line without resampling Z.
        starts = np.zeros((rows+1, count), np.int16)
        starts[:rows-length] += supported
        starts[length+1:] -= supported
        hits[:, active] |= np.cumsum(starts[:-1], axis=0) > 0
    return hits


def _bounded_step_top(top, ground, z, height, sigma):
    """A low raised strip bounded on both sides by independently measured lower floor."""
    if not top.any():
        return top
    # A floor fluctuation can span the whole tolerance band. Each visible
    # side of a foreground step must exceed that band including uncertainty.
    lower = height - 2*sigma
    upper = height + 2*sigma
    left = (top[:, 1:] & ground[:, :-1] & (z[:, 1:] < z[:, :-1])
            & (lower[:, 1:] - upper[:, :-1] > 2*_GROUND_TOLERANCE_M))
    right = (top[:, :-1] & ground[:, 1:] & (z[:, :-1] < z[:, 1:])
             & (lower[:, :-1] - upper[:, 1:] > 2*_GROUND_TOLERANCE_M))
    if not left.any() or not right.any():
        return np.zeros_like(top)
    starts = top.copy()
    starts[:, 1:] &= ~top[:, :-1]
    runs = np.cumsum(starts, dtype=np.int32).reshape(top.shape)
    bounded = np.intersect1d(runs[:, 1:][left], runs[:, :-1][right])
    return top & np.isin(runs, bounded)


def _floor_domain(z, measured, horizontal):
    # Bin measured floor in optical X/Z. A bounded neighbourhood lets nearby
    # observations support the ground beneath a small foreground occluder.
    cell_size = .20
    horizon = 16.  # Only local support is used for navigating the near grid.
    radius = int(horizon / cell_size)
    safe = np.isfinite(z) & (z > 0.) & (z <= horizon) & (abs(horizontal) < horizon)
    iz = np.where(safe, z / cell_size, 0).astype(int)
    ix = np.where(safe, horizontal / cell_size + radius, 0).astype(int)
    bins = np.zeros((radius + 1, 2*radius + 1), bool)
    source = measured & safe
    bins[iz[source], ix[source]] = True
    padded = np.pad(bins, 2)
    rows, columns = bins.shape
    nearby = np.logical_or.reduce([padded[r:r+rows, c:c+columns]
                                   for r in range(5) for c in range(5)
                                   if (r-2)**2 + (c-2)**2 <= 4])
    return nearby[iz, ix] & safe


def _local_ramps(z, x, y, root, height, sigma, support, ground, planes):
    """Extend the near floor over sloping patches with a measured, continuous join."""
    rows, cols = z.shape
    stride = max(12, cols // 20)
    for left in range(0, cols, max(6, stride // 2)):
        region = np.s_[:, left:left+stride]
        h = height[region]
        # Only fit a second surface where a transition is visible along range.
        candidate = (h > .018) & (h < .55)
        if candidate.sum() < 40:
            continue
        sample = np.s_[::3, ::3]
        selected = candidate[sample]
        if selected.sum() < 9:
            continue
        zs = z[region][sample][selected]
        if np.ptp(zs) < .30:
            continue
        xs, ys = x[region][sample][selected], y[region][sample][selected]
        points = np.column_stack((xs, zs, np.ones_like(zs)))
        coefficients = np.linalg.lstsq(points, ys, rcond=None)[0]
        residual = points @ coefficients - ys
        if np.percentile(abs(residual), 80) > .012:
            continue
        a, b, d = coefficients
        normal = np.array([a, -1., b, d]) / np.linalg.norm([a, -1., b])
        if abs(normal[2] - root[2]) < .045 or np.dot(normal[:3], root[:3]) < .92:
            continue
        predicted = normal[0]*x[region] + normal[1]*y[region] + normal[2]*z[region] + normal[3]
        on_ramp = abs(predicted) < .018
        join = ground[region] & on_ramp & (z[region] >= zs.min() - .25) & (z[region] <= zs.min())
        if join.sum() < 8:
            continue
        # Only extend up a measured run connected to a join in that column.
        # A neighbouring column cannot bridge a hole under a raised tread.
        runs = np.cumsum(~on_ramp, axis=0)
        connected = np.maximum.accumulate(np.where(join, runs, -1)[::-1], axis=0)[::-1] == runs
        extent = on_ramp & connected & (z[region] <= zs.max() + .05)
        if not extent.any():
            continue
        support[region][extent] = len(planes)
        height[region][extent] = predicted[extent]
        sigma[region][extent] = max(.003, 1.4826*np.median(abs(residual)))
        ground[region][extent] = abs(predicted[extent]) + 2*sigma[region][extent] <= .025
        planes.append(normal)


_SURFACE_PRIOR_AGE_NS = 500_000_000


def _registered_transform(previous, transform, pose_frame, stamp):
    if (previous is None or transform is None or previous.capture_transform is None
            or previous.pose_frame != pose_frame or previous.source_stamp_ns is None
            or stamp is None or not 0 < stamp - previous.source_stamp_ns <= _SURFACE_PRIOR_AGE_NS):
        return None
    return np.linalg.solve(transform, previous.capture_transform)


def _floor_reference(previous, relative, stamp):
    if relative is None:
        return np.empty((0, 8), np.float32), np.empty(0, np.int64)
    fresh = previous.ground_reference_stamps >= stamp - _SURFACE_PRIOR_AGE_NS
    reference = previous.ground_reference[fresh]
    reference[:, :3] = reference[:, :3] @ relative[:3, :3].T + relative[:3, 3]
    reference[:, 3:7] = reference[:, 3:7] @ np.linalg.inv(relative)
    return reference, previous.ground_reference_stamps[fresh]


def _check_ground_prior(reference, x, y, z, height, sigma, ground):
    """Veto false free only over the measured footprint of a registered floor."""
    if not len(reference) or not ground.any():
        return
    points = reference[:, :3]
    # The earlier observations can be at different pixels now. Compare in
    # horizontal 3-D bins, retaining the original point-to-plane uncertainty.
    inside = (points[:, 2] > 0.) & (points[:, 2] < 16.) & (abs(points[:, 0]) < 16.)
    if not inside.any():
        return
    cell_size = .10
    bins = np.full((161, 321), -1, np.int32)
    before = points[inside]
    bins[(before[:, 2]/cell_size).astype(int), (before[:, 0]/cell_size + 160).astype(int)] = np.flatnonzero(inside)
    r, c = np.nonzero(ground & (z < 16.) & (abs(x) < 16.))
    ids = bins[(z[r, c]/cell_size).astype(int), (x[r, c]/cell_size + 160).astype(int)]
    match = ids >= 0
    ids, r, c = ids[match], r[match], c[match]
    prior = reference[ids, 3:7]
    h = prior[:, 0]*x[r, c] + prior[:, 1]*y[r, c] + prior[:, 2]*z[r, c] + prior[:, 3]
    disagreement = abs(h - height[r, c])
    conflict = disagreement > .012 + 2*(sigma[r, c] + reference[ids, 7])
    r, c = r[conflict], c[conflict]
    sigma[r, c] = np.maximum(sigma[r, c], disagreement[conflict]/2)
    ground[r, c] = False


def _registered_weak(previous, relative, points, plane_ids, planes, fx, cx, fy, cy, shape):
    confirmed = np.zeros(len(points), bool)
    if relative is None or not len(previous.weak_points) or not len(points):
        return confirmed
    prior = previous.weak_points @ relative[:3, :3].T + relative[:3, 3]
    # A prior floor is only a local prior at an actual prior measurement.
    # Check both its registered height and the new independently fitted plane.
    old_planes = previous.ground_planes[previous.weak_plane_ids] @ np.linalg.inv(relative)
    keep = np.isfinite(prior).all(axis=1) & (prior[:, 2] > .05)
    prior, old_planes = prior[keep], old_planes[keep]
    r = np.rint(cy + fy * prior[:, 1] / prior[:, 2]).astype(int)
    c = np.rint(cx + fx * prior[:, 0] / prior[:, 2]).astype(int)
    inside = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    r, c, prior, old_planes = r[inside], c[inside], prior[inside], old_planes[inside]
    lookup = np.full(shape, -1, np.int32)
    rr = np.rint(cy + fy * points[:, 1] / points[:, 2]).astype(int)
    cc = np.rint(cx + fx * points[:, 0] / points[:, 2]).astype(int)
    lookup[rr, cc] = np.arange(len(points))
    ids = lookup[r, c]
    match = ids >= 0
    ids, prior, old_planes = ids[match], prior[match], old_planes[match]
    current = points[ids]
    measured = np.linalg.norm(current - prior, axis=1) < .008 + .003 * current[:, 2]
    delta = planes[plane_ids[ids]] - old_planes
    agree = abs((delta[:, :3] * current).sum(axis=1) + delta[:, 3]) < .012
    confirmed[ids[measured & agree]] = True
    return confirmed


def surface_calibration(horizontal, vertical, geometry):
    return (horizontal, vertical, None if geometry is None else
            (geometry.base_from_optical.tobytes(), geometry.height))


def capture_transform_for(geometry, pose, stamp):
    if (pose is None or geometry is None or stamp is None
            or stamp <= 0 or pose.stamp_ms != stamp // 10**6):
        return None
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    world = np.array([[c, -s, 0, pose.x], [s, c, 0, pose.y], [0, 0, 1, 0], [0, 0, 0, 1]])
    return world @ geometry.base_from_optical


def classify_surface(depth_m, horizontal, vertical, *, geometry, previous=None, pose=None,
                     source_stamp_ns=None):
    """Classify original depth endpoints against bounded local support in this exposure."""
    rows, cols = depth_m.shape
    fx, cx = horizontal.for_width(cols)
    source_height, fy, cy = vertical
    fy, cy = fy * rows/source_height, (cy + .5) * rows/source_height - .5
    u = ((np.arange(cols) - cx) / fx).astype(np.float32)
    v = ((np.arange(rows) - cy) / fy).astype(np.float32)[:, None]
    valid = np.isfinite(depth_m) & (depth_m > 0.)
    z = np.where(valid, depth_m, np.nan).astype(np.float32, copy=False)
    support = np.full(z.shape, -1, np.int16)
    height = np.full(z.shape, np.nan, np.float32)
    sigma = np.full(z.shape, np.inf, np.float32)
    ground = np.zeros(z.shape, bool)
    planes = []
    up = geometry.base_from_optical[2, :3] if geometry is not None else np.array([0., -1., 0.])
    vertical_face = _vertical_structure(z, fy, u, v, up)
    transform = capture_transform_for(geometry, pose, source_stamp_ns)
    pose_frame = pose.frame if transform is not None else None
    relative = _registered_transform(previous, transform, pose_frame, source_stamp_ns)
    reference, reference_stamps = _floor_reference(previous, relative, source_stamp_ns)
    seed = _floor_seed(z, horizontal, vertical)
    if seed is not None and seed[0][:3] @ up < .80:
        seed = None
    weak = np.zeros(z.shape, bool)
    obstacle = vertical_face
    if seed is not None:
        root, literal, scatter, near, far = seed
        planes.append(root)
        x, y = u*z, v*z
        ray = root[0]*u + root[1]*v + root[2]
        residual = ray*z + root[3]
        # A vertical wall intersecting the fitted plane is not evidence of
        # floor at that range. Preserve only genuinely measured floor support.
        literal &= valid & ~vertical_face
        padded_floor = np.pad(literal, 1)
        across = padded_floor[1:-1, :-2] | padded_floor[1:-1, 2:]
        along = padded_floor[:-2, 1:-1] | padded_floor[2:, 1:-1]
        literal &= across & along
        domain = _floor_domain(z, literal, x)
        support[domain] = 0
        height[domain] = residual[domain]
        leverage = np.maximum(0., np.maximum(near-z, z-far))
        error = (scatter + abs(ray)*(.002 + .001*z*z)
                 + .0015*z + .001*leverage/max(.10, far-near))
        sigma[domain] = error[domain]
        ground = literal & domain & (abs(height) + 2*sigma <= _GROUND_TOLERANCE_M)
        _local_ramps(z, x, y, root, height, sigma, support, ground, planes)
        _check_ground_prior(reference, x, y, z, height, sigma, ground)
        lower = height - 2*sigma
        # A coherent patch of measured, raised surface. A single row outlier
        # or isolated pixel cannot demonstrate a solid top.
        elevated = lower > .012
        padded = np.pad(elevated, 1)
        neighbours = sum(padded[i:i+rows, j:j+cols].astype(np.uint8)
                         for i in range(3) for j in range(3))
        # Compare the vertical depth gradient to the local floor. A receding
        # ramp beyond a hole without a verified join is ambiguous, not a wall.
        stable = np.zeros(z.shape, bool)
        delta = abs(residual[2:] - residual[:-2])
        stable[1:-1] = (delta < .0008 + .045 * abs(z[2:] - z[:-2])) & elevated[2:] & elevated[:-2]
        top = elevated & (neighbours >= 6) & stable
        # In front of the measured near-floor seed, a short depth layer
        # must have its own support; nearby background rays do not corroborate it.
        rr, cc = np.nonzero(top & (z < near))
        if len(rr):
            votes = np.zeros(len(rr), np.uint8)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    yy = np.clip(rr + dr, 0, rows-1)
                    xx = np.clip(cc + dc, 0, cols-1)
                    dz = abs(z[yy, xx] - z[rr, cc])
                    tolerance = .0008 + .045*np.minimum(dz, .20) + np.minimum(sigma[yy, xx], sigma[rr, cc])
                    votes += (elevated[yy, xx] & (support[yy, xx] == support[rr, cc])
                              & (abs(height[yy, xx] - height[rr, cc]) <= tolerance)
                              & (yy == rr+dr) & (xx == cc+dc))
            top[rr, cc] = votes >= 6
        obstacle = (vertical_face & (~domain | (height > .003))) | top
        weak = (support >= 0) & ~ground & ~obstacle & (height > .009) & (lower > 0.)
    wr, wc = np.nonzero(weak) if transform is not None else (np.array([], int), np.array([], int))
    wz = z[wr, wc]
    points = np.column_stack((wz*u[wc], wz*v[wr, 0], wz))
    planes = np.asarray(planes, dtype=float).reshape(-1, 4)
    ids = support[wr, wc]
    repeated = _registered_weak(previous, relative, points,
                                ids, planes, fx, cx, fy, cy, z.shape)
    obstacle[wr[repeated], wc[repeated]] = True
    if len(planes):
        # Height is normal to the local plane. Both chassis limits are
        # vertical; a face outside measured floor support has no height datum.
        vertical_cosine = (planes[:, :3] @ up).astype(np.float32)[support]
        raised = height >= _MIN_OBSTACLE_HEIGHT_M * vertical_cosine
        # Apply the ground margin in the band's measured floor support.
        # Camera-only geometry cannot certify clearance at the chassis flanks.
        floor_band = np.s_[int(rows * OBSTACLE_ROW_SPAN[1]):]
        keep = (support[floor_band] < 0) | raised[floor_band] | vertical_face[floor_band]
        keep |= _bounded_step_top(top[floor_band] & ~raised[floor_band], ground[floor_band],
                                  z[floor_band], height[floor_band], sigma[floor_band])
        if geometry is not None and geometry.camera_approx and geometry.half_width is not None:
            keep |= abs(x[floor_band]) > geometry.half_width
        obstacle[floor_band] &= keep
        if geometry is not None and geometry.height is not None:
            obstacle &= ~(height > (geometry.height + .05) * vertical_cosine)
    obstacle &= valid & ~ground
    if transform is not None and ground.any():
        row_step, col_step = max(1, rows//48), max(1, cols//64)
        gr, gc = np.nonzero(ground[::row_step, ::col_step])
        gr, gc = gr*row_step, gc*col_step
        measured = np.column_stack((x[gr, gc], y[gr, gc], z[gr, gc],
                                    planes[support[gr, gc]], sigma[gr, gc])).astype(np.float32)
        # Keep one observation per horizontal support bin. Only a newly
        # accepted ground measurement supersedes the old source and its age.
        reference = np.concatenate((measured, reference))
        reference_stamps = np.concatenate((np.full(len(measured), source_stamp_ns, np.int64),
                                           reference_stamps))
        bins = np.floor(reference[:, (0, 2)] / .10).astype(np.int32)
        _, keep = np.unique(bins, axis=0, return_index=True)
        reference, reference_stamps = reference[keep], reference_stamps[keep]
    return SurfaceEvidence(ground, obstacle, ~(ground | obstacle), height, sigma, planes, support,
                           source_stamp_ns, pose_frame, transform, points, ids, reference, reference_stamps,
                           surface_calibration(horizontal, vertical, geometry))


def ground_mask(depth_m, horizontal, vertical):
    evidence = classify_surface(depth_m, horizontal, vertical, geometry=None)
    return evidence.ground if evidence.ground.any() else None


def _mounted_corridor(image, geometry, evidence, half_width, reference, offset):
    """Classified returns inside a body-forward strip, in optical-axis-equivalent range."""
    from .local_path import intrinsics_for, optical_points_in_grid

    height, width = image.shape
    fx, cx, fy, cy = intrinsics_for(geometry, height, width)
    mount = geometry.base_from_optical
    axial_forward = mount[0, 2]
    if axial_forward <= 1e-6:
        return None, 0.
    top, bottom = (int(height * bound) for bound in OBSTACLE_ROW_SPAN)

    def endpoints(mask):
        rr, cc = np.nonzero(mask)
        z = image[rr, cc]
        f, r = optical_points_in_grid(geometry, (cc-cx)/fx*z, (rr-cy)/fy*z, z)
        valid = np.isfinite(z) & (z > 0.) & (f >= 0.) & (np.abs(r-offset) <= half_width)
        # Consumers reconstruct the native plane from its optical-axis
        # equivalent. Preserve that existing scalar convention.
        return (f[valid] - mount[0, 3]) / axial_forward, r[valid]

    ranges, _ = endpoints(evidence.obstacle)
    if ranges.size:
        clearance = max(0., float(ranges.min()))
    else:
        ranges, right = endpoints(evidence.ground)
        boundaries = np.linspace(offset-half_width, offset+half_width, 4)
        extents = []
        for lo, hi in zip(boundaries, boundaries[1:]):
            depths = ranges[(ranges > 0.) & (right >= lo) & (right <= hi)]
            if depths.size < 16:
                break
            extents.append(float(np.percentile(depths, 80)))
        clearance = min(extents) if len(extents) == 3 else None

    # Project an entire upright cross-section of the drive corridor into
    # this exposure, including parts outside the imager. A rolled camera
    # can sample lateral width along its image rows instead of its columns.
    reference = max(1e-6, reference)
    forward = reference * axial_forward
    count = max(1, min(2*width, int(np.ceil(2*half_width*fx / forward))))
    right = offset - half_width + (np.arange(count)+.5)*(2*half_width/count)
    left = -right - mount[1, 3]
    up = reference * (mount[2, 2] - (np.arange(top, bottom)[:, None]-cy)/fy)
    def optical(axis):
        return mount[0, axis]*forward + mount[1, axis]*left + mount[2, axis]*up
    z = optical(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        u, v = fx*optical(0)/z + cx, fy*optical(1)/z + cy
    visible = (z > 0.) & (u >= -.5) & (u < width-.5) & (v >= -.5) & (v < height-.5)
    cols = np.rint(np.where(visible, u, 0.)).astype(int).clip(0, width-1)
    rows = np.rint(np.where(visible, v, 0.)).astype(int).clip(0, height-1)
    samples = image[rows, cols]
    supported = evidence.ground[rows, cols] | evidence.obstacle[rows, cols]
    coverage = float(np.mean(visible & supported & np.isfinite(samples) & (samples > 0.))) if visible.size else 0.
    return (round(float(clearance), 3) if clearance is not None else None), round(coverage, 3)


def corridor(depth_m: np.ndarray, *, half_width_m: float, half_fov_rad: float,
             reference_m: float, lateral_offset_m: float = 0.0,
             intrinsics=None, ground=None, evidence=None, geometry=None):
    """Nearest obstacle inside a metric corridor, and how much of it was measured.

    Returns `(clearance_m | None, coverage)`. With floor returns only, clearance
    is bounded by their observed depth across the corridor. `coverage` is the fraction of the frame
    region the corridor occupies at `reference_m` that carries a real reading.

    ── why this exists, and why `nearest_by_band` is not enough ─────────────

    A band is a fixed slice of the *image*, so it covers a different width of
    the *world* at every distance. With a 63° lens the centre third spans
    `0.204 × distance` either side of the axis:

        at 0.8 m   ±0.16 m      at 1.1 m   ±0.22 m      at 2.0 m   ±0.41 m

    A humanoid is about ±0.18 m wide at the shoulders before any margin. So the
    band is **narrower than the robot below about a metre** — which is to say
    below the distance at which anything is decided — and wider than it beyond,
    where it only causes needless slowing. The near case is how a shoulder
    clips a doorframe while the depth map reports the way ahead as clear: the
    obstacle was in the frame, in the left third, and the left third has never
    stopped forward motion.

    So the test is metric: convert each pixel's column to a lateral offset at
    its own measured depth, and keep what lies inside the robot's width.

    `coverage` reports how much of that corridor has a valid depth return.

    The denominator is the image region the corridor would occupy at
    `reference_m` (pass the distance you care about — the stop distance).
    Reporting it separately rather than folding it into the clearance keeps the
    two questions apart: "how far is the nearest thing I can see" and "how much
    of what I need to see can I see at all".

    `lateral_offset_m` shifts the corridor sideways, **right-positive** to match
    `position[0]` from vop. That is how a sidestep is checked: the question is
    not whether the way ahead is clear but whether the way the robot is about to
    move into is.
    """
    if (evidence is not None and geometry is not None and geometry.horizontal is not None
            and geometry.vertical is not None and not np.array_equal(geometry.base_from_optical[:2],
                ((0., 0., 1., 0.), (-1., 0., 0., 0.)))):
        return _mounted_corridor(depth_m, geometry, evidence, half_width_m, reference_m, lateral_offset_m)
    height, width = depth_m.shape

    top = int(height * OBSTACLE_ROW_SPAN[0])
    bottom = int(height * OBSTACLE_ROW_SPAN[1])
    rows = depth_m[top:bottom, :]

    # Right-positive ray tangents. Optical Z converts them to lateral metres.
    if intrinsics is None:
        cx = (width - 1) / 2.0
        step = 2.0 * np.tan(half_fov_rad) / width
    else:
        fx, cx = intrinsics.for_width(width)
        step = 1.0 / fx
    tangent = (np.arange(width) - cx) * step

    lateral = tangent[None, :] * rows
    inside = np.abs(lateral - lateral_offset_m) <= half_width_m
    returns = np.isfinite(rows) & (rows > 0.)
    valid = inside & returns
    # Ground returns still contribute to depth coverage. Holes remain unknown.
    if ground is not None:
        valid &= ~ground[top:bottom]
    if evidence is None:
        samples = rows[valid]
        clearance = (round(float(np.percentile(samples, OBSTACLE_PERCENTILE)), 3)
                     if samples.size else None)
    else:
        ground = evidence.ground
        rr, cc = np.nonzero(evidence.obstacle)
        distances = depth_m[rr, cc]
        samples = distances[abs(tangent[cc]*distances - lateral_offset_m) <= half_width_m]
        clearance = round(float(samples.min()), 3) if samples.size else None
    if clearance is None and ground is not None:
        # If everything we saw was floor, report a conservative observed
        # depth bound. Require floor returns across the width of the corridor.
        floor = inside & returns & ground[top:bottom]
        strip_width = 2 * half_width_m / 3
        left = lateral_offset_m - half_width_m
        extents = []
        for strip in range(3):
            low = left + strip * strip_width
            depths = rows[floor & (lateral >= low) & (lateral <= low + strip_width)]
            if depths.size < 16:
                break
            extents.append(float(np.percentile(depths, 80)))
        if len(extents) == 3:
            clearance = round(min(extents), 3)

    # Count the entire projected corridor at `reference_m`, including columns
    # outside the lens, so the reported coverage reflects the field of view.
    reference = max(1e-6, reference_m)
    low = (lateral_offset_m - half_width_m) / reference
    high = (lateral_offset_m + half_width_m) / reference
    wanted = max(1e-9, (high - low) / step)

    window = (tangent >= low) & (tangent <= high)
    visible = int(window.sum())
    if not visible:
        # The corridor is entirely outside the lens. Zero, not a division by
        # zero — and zero is the truth: the camera cannot see there at all.
        return clearance, 0.0
    region = returns[:, window]
    measured = float(region.mean()) if region.size else 0.0
    return clearance, round(measured * min(1.0, visible / wanted), 3)
