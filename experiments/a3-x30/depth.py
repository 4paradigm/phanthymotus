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

import threading
import weakref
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
    metres = millimetres.astype(np.float32)
    metres /= 1000.0
    metres[millimetres == 0] = np.nan
    return metres



def _valid(patch: np.ndarray) -> np.ndarray:
    return patch[np.isfinite(patch) & (patch > 0)]


def sample_box(depth_m: np.ndarray, bbox_norm, *, percentile: float = TARGET_PERCENTILE) -> float | None:
    """Distance to whatever fills a normalised box, or None if unreadable.

    `bbox_norm` is `(x1, y1, x2, y2)` in 0..1 of the frame. Normalised rather
    than pixels because vop's box is in *its* camera's resolution and this map
    may have a different native resolution — passing pixels across that boundary is an
    error that produces plausible numbers for the wrong part of the image.
    """
    height, width = depth_m.shape

    x1, y1, x2, y2 = bbox_norm
    left = max(0, min(width - 1, int(x1 * width)))
    right = max(left + 1, min(width, int(x2 * width)))
    top = max(0, min(height - 1, int(y1 * height)))
    bottom = max(top + 1, min(height, int(y2 * height)))

    valid = _valid(depth_m[top:bottom, left:right])
    if valid.size == 0:
        return None
    return round(float(np.percentile(valid, percentile, overwrite_input=True)), 3)


def sample_point(depth_m: np.ndarray, position, window: float = 0.05) -> float | None:
    """Distance at a centre point, sampling a small window around it.

    The degraded path, used when vop is publishing without `bbox`. `position`
    is vop's centre-relative pair in -1..1. A window rather than one pixel
    because a single sample of a monocular depth map is noise.
    """
    height, width = depth_m.shape

    x, y = position
    half_w, half_h = window, window * width / height
    return sample_box(depth_m, (
        (x + 1) / 2 - half_w, (y + 1) / 2 - half_h,
        (x + 1) / 2 + half_w, (y + 1) / 2 + half_h,
    ))


def side_coverage(depth_m: np.ndarray) -> tuple[float, float]:
    """Valid-depth fraction in the left and right thirds of OBSTACLE_ROW_SPAN."""
    height, width = depth_m.shape
    rows = depth_m[int(height * OBSTACLE_ROW_SPAN[0]):int(height * OBSTACLE_ROW_SPAN[1]), :]
    third = max(1, width // 3)
    left = rows[:, :third]
    right = rows[:, width - third:]
    cov_l = float((np.isfinite(left) & (left > 0.)).mean()) if left.size else 1.0
    cov_r = float((np.isfinite(right) & (right > 0.)).mean()) if right.size else 1.0
    return cov_l, cov_r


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
        out[name] = (round(float(np.percentile(valid, OBSTACLE_PERCENTILE, overwrite_input=True)), 3)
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


def _obstacle_rows_and_tangent(depth_m, half_fov_rad, intrinsics, *, full_bottom=False):
    height, width = depth_m.shape
    row_end = height if full_bottom else int(height * OBSTACLE_ROW_SPAN[1])
    rows = depth_m[int(height * OBSTACLE_ROW_SPAN[0]):row_end]
    if intrinsics is None:
        cx = (width - 1) / 2.
        step = 2. * np.tan(half_fov_rad) / width
    else:
        calibrated_width, fx, cx = intrinsics
        scale = width / calibrated_width
        cx = (cx + .5) * scale - .5
        step = 1. / (fx * scale)
    return rows, (np.arange(width) - cx) * step, step


def front_obstructed(depth_m, stop_m, half_width_m, half_fov_rad, intrinsics):
    """Check the optical strip for a close surface without a capture-time mount."""
    rows, tangent, _ = _obstacle_rows_and_tangent(depth_m, half_fov_rad, intrinsics)
    valid = np.isfinite(rows) & (rows > 0.)
    strip = valid & (abs(rows * tangent) <= half_width_m)
    near = strip & (rows <= stop_m)
    if not near.any():
        return False
    # Preserve the whole-strip veto and count support within each column
    # so a narrow post is not diluted by the background on either side.
    counts = near.sum(axis=0)
    return (100 * counts.sum() >= OBSTACLE_PERCENTILE * strip.sum()
            or np.any((counts > 0) & (100 * counts >= OBSTACLE_PERCENTILE * valid.sum(axis=0))))


def obstacle_columns(depth_m, half_fov_rad, intrinsics=None, *, body=None, supported_surface=False):
    """Return near obstacle samples in forward, right metres."""
    points, _ = obstacle_samples(depth_m, half_fov_rad, intrinsics, body=body,
                                 supported_surface=supported_surface)
    return points


def _same_surface(first, second):
    return abs(first - second) <= .035 + .02 * np.minimum(first, second)


_projection = threading.local()


def projection_hits():
    return getattr(_projection, "hits", 0)


def obstacle_samples(depth_m, half_fov_rad, intrinsics=None, *, body=None, supported_surface=False,
                     goal_surface=None):
    # Two 20 Hz decisions can use the same decoded chest frame. Reuse only
    # the static projection on that exact immutable frame, never the decision,
    # target, timestamp or a projection that depends on pose/calibration.
    if (body is None and goal_surface is None and intrinsics is None and not supported_surface
            and not depth_m.flags.writeable and depth_m.flags.owndata):
        last = getattr(_projection, "last", None)
        if last is not None and last[0]() is depth_m and last[1] == half_fov_rad:
            _projection.hits = projection_hits() + 1
            return last[2].copy(), None
        canvas = getattr(_projection, "canvas26", None)
        if canvas is not None:
            points = canvas.project(depth_m, half_fov_rad)
            _projection.last = (weakref.ref(depth_m), half_fov_rad, points)
            return points.copy(), None
        points, _ = _project_obstacles(depth_m, half_fov_rad)
        _projection.last = (weakref.ref(depth_m), half_fov_rad, points.copy())
        return points, None
    return _project_obstacles(depth_m, half_fov_rad, intrinsics, body=body,
                              supported_surface=supported_surface, goal_surface=goal_surface)


def _project_obstacles(depth_m, half_fov_rad, intrinsics=None, *, body=None, supported_surface=False,
                       goal_surface=None):
    """Project each column once. Keep its optical pixel and depth for goal association."""
    rows, tangent, _ = _obstacle_rows_and_tangent(depth_m, half_fov_rad, intrinsics,
                                                  full_bottom=(body is not None))
    valid = np.isfinite(rows) & (rows >= .17)
    if body is not None:
        mount, vertical = body
        height = depth_m.shape[0]
        calibration_height, fy, cy = vertical
        scale = height / calibration_height
        iy = np.arange(rows.shape[0]) + int(height * OBSTACLE_ROW_SPAN[0])
        vertical_ray = (iy - ((cy + .5) * scale - .5)) / (fy * scale)
        height_ray = (mount[2, 0] * tangent + mount[2, 1] * vertical_ray[:, None] + mount[2, 2])
        valid &= rows * height_ray + mount[2, 3] > .20
    elif supported_surface:
        # A box face or a leg returns similar depths at two elevations.
        # Ground depth changes along the same image column with elevation.
        step = max(1, round(depth_m.shape[0] * .04))
        upper, lower = rows[:-step], rows[step:]
        supported = (valid[:-step] & valid[step:]
                     & _same_surface(upper, lower))
        valid[:] = False
        valid[:-step] |= supported
        valid[step:] |= supported
    columns = valid.any(axis=0)
    if not columns.any():
        return np.empty((0, 2)), None
    samples = rows[:, columns]
    selected = valid[:, columns]
    if selected.all():
        forward = np.percentile(samples, OBSTACLE_PERCENTILE, axis=0, overwrite_input=body is None and goal_surface is None)
    else:
        samples = np.where(selected, samples, np.nan)
        # NaNs sort last. Gather both order statistics in one pass, instead
        # of partitioning already sorted values once per distinct row count.
        ordered = np.sort(samples, axis=0)
        counts = selected.sum(axis=0)
        cols = np.arange(counts.size)
        rank = (counts - 1) * (OBSTACLE_PERCENTILE / 100.)
        lo = rank.astype(np.intp)
        fraction = rank - lo
        a = ordered[lo, cols]
        b = ordered[np.minimum(lo + 1, counts - 1), cols]
        # Match numpy's linear interpolation from the nearer endpoint.
        diff = b - a
        forward = np.where(fraction < .5, a + diff * fraction, b - diff * (1. - fraction))
    right = forward * tangent[columns]
    if body is not None or goal_surface is not None:
        pixel_y = np.nanargmin(abs(samples - forward), axis=0)
    if body is None:
        points = np.column_stack((forward, right))
    else:
        optical = np.column_stack((right, forward * vertical_ray[pixel_y], forward))
        projected = optical @ mount[:3, :3].T + mount[:3, 3]
        points = projected[:, :2] * (1., -1.)

    if goal_surface is None:
        return points, None
    (x1, y1, x2, y2), near, far = goal_surface
    height, width = depth_m.shape
    x = np.flatnonzero(columns)
    y = int(height * OBSTACLE_ROW_SPAN[0]) + pixel_y
    at_goal = (y >= y1 * height) & (y <= y2 * height) & (near <= forward) & (forward <= far)
    inside = at_goal & (x >= x1 * width) & (x <= x2 * width)
    if not inside.any():
        return points, None
    # A carried object may project past the box. Follow the same depth surface
    # across the edge only when most of that surface is inside the box.
    # A post touching the edge of the box remains steering evidence.
    adjacent = ((np.diff(x) == 1) & at_goal[1:] & at_goal[:-1]
                & _same_surface(forward[1:], forward[:-1]))
    # The column percentile may jump at a sleeve or a carried object when
    # its near return occupies only a few rows. Join the two in-box columns
    # only if their near surfaces actually touch in the same image rows.
    seams = np.flatnonzero(~adjacent & (np.diff(x) == 1) & inside[1:] & inside[:-1])
    if seams.size:
        left, right = samples[:, seams], samples[:, seams + 1]
        contact = (_same_surface(left, forward[seams]) & _same_surface(right, forward[seams + 1])
                   & _same_surface(left, right))
        adjacent[seams] = np.any(contact[:-1] & contact[1:], axis=0)
    group = np.cumsum(np.r_[False, ~adjacent])
    support = np.bincount(group, weights=inside)
    span = np.bincount(group)
    associated = 2 * support > span
    return points, at_goal & associated[group]


def corridor(depth_m: np.ndarray, *, half_width_m: float, half_fov_rad: float,
             reference_m: float, lateral_offset_m: float = 0.0, intrinsics=None):
    """Nearest obstacle inside a metric corridor, and how much of it was measured.

    Returns `(clearance_m | None, coverage)`. `clearance_m` is None when nothing
    valid falls inside the corridor; `coverage` is the fraction of the frame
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

    ── unknown is not free ──────────────────────────────────────────────────

    `coverage` is the other half, and the more important one. A depth map has
    holes — dark, shiny, thin, or too close — and the objects that produce them
    are exactly the ones that catch a shoulder: chair legs, table edges, glass.
    Returning only a clearance lets a corridor full of holes read as an empty
    one, because every invalid pixel silently drops out of the minimum.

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
    rows, tangent, step = _obstacle_rows_and_tangent(depth_m, half_fov_rad, intrinsics)

    lateral = tangent[None, :] * rows
    lateral -= lateral_offset_m
    np.abs(lateral, out=lateral)
    inside = lateral <= half_width_m
    valid = inside & np.isfinite(rows)
    samples = rows[valid]
    clearance = (round(float(np.percentile(samples, OBSTACLE_PERCENTILE, overwrite_input=True)), 3)
                 if samples.size else None)

    # Coverage denominator: the columns the corridor projects onto at
    # `reference_m` — **including the part that falls outside the lens**.
    #
    # That last clause matters more than it looks. Close in, the robot is wider
    # than the field of view: at half a metre a ±0.33 m corridor spans about 67°
    # and a 63° lens does not reach the edges of it. Counting only the visible
    # columns would report a fully-measured corridor while a third of the
    # robot's width was never in frame — the same "unknown reads as clear"
    # failure this function exists to close, one level up.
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
    region = rows[:, window]
    measured = float(np.isfinite(region).mean()) if region.size else 0.0
    return clearance, round(measured * min(1.0, visible / wanted), 3)


_corridor_uncached = corridor

def corridor(depth_m, *, half_width_m, half_fov_rad, reference_m,
             lateral_offset_m=0.0, intrinsics=None):
    canvas = getattr(_projection, "canvas26", None)
    if (canvas is not None and intrinsics is None and lateral_offset_m == 0.0
            and depth_m.flags.owndata and not depth_m.flags.writeable):
        return canvas.clearance(depth_m, half_width_m, half_fov_rad, reference_m)
    return _corridor_uncached(depth_m, half_width_m=half_width_m, half_fov_rad=half_fov_rad,
                              reference_m=reference_m, lateral_offset_m=lateral_offset_m, intrinsics=intrinsics)
