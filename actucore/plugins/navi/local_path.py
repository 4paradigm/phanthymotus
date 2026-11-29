"""Footprint checks and bounded fixed-heading local navigation."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from struct import pack
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .motion import TrackingResidual

import numpy as np

from .camera import HorizontalIntrinsics
from .depth import SurfaceEvidence, TargetProjection, classify_surface

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
CARDINAL_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))
STEPS = CARDINAL_STEPS + ((1, 1), (1, -1), (-1, 1), (-1, -1))
RESOLUTION = .05
# Preserve the forward range while covering the body behind a front camera.
START = (20, 28)
SHAPE = (87, 57)
RIGHT, FORWARD = np.meshgrid((np.arange(SHAPE[1]) - START[1]) * RESOLUTION,
                              (np.arange(SHAPE[0]) - START[0]) * RESOLUTION)


SUPPORTED_REGION = ((FORWARD[0, 0] - RESOLUTION / 2, RIGHT[0, 0] - RESOLUTION / 2),
                    (FORWARD[-1, 0] + RESOLUTION / 2, RIGHT[0, -1] + RESOLUTION / 2))


def footprint_region(center, half_cells):
    row, col = center
    front, dc, *rear = half_cells
    return np.s_[row-(rear[0] if rear else front):row+front+1, col-dc:col+dc+1]


def _blocked_cells(grid, start, half_cells, allow_unknown=False):
    blocked = grid == OCCUPIED if allow_unknown else grid != FREE
    area = footprint_region(start, half_cells)
    # The starting envelope is already occupied by the robot. Preserve
    # measured hits there, and require evidence for cells entered later.
    blocked[area] = grid[area] == OCCUPIED
    return blocked


def allowed_centers(grid, start, half_cells, allow_unknown=False):
    blocked = _blocked_cells(grid, start, half_cells, allow_unknown)
    front, dc, *back = half_cells
    rear = back[0] if back else front
    rows, cols = front + rear + 1, 2*dc + 1
    rectangle = np.pad(blocked, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    blocked_count = (rectangle[rows:, cols:] - rectangle[:-rows, cols:]
                     - rectangle[rows:, :-cols] + rectangle[:-rows, :-cols])
    return np.pad(blocked_count == 0, ((rear, front), (dc, dc)), constant_values=False)


def executable_limits(limits, floors):
    """Remove each signed direction that cannot produce a nonzero negotiated command."""
    return tuple(tuple(bound if abs(bound) >= floor else 0. for bound in axis)
                 for axis, floor in zip(limits, floors))


def route_motion_costs(points, x_limit, y_limit, yaw_limit, previous):
    """Estimate total normalized twist variation along a geometric reference.

    Score fixed-heading translation and forward steering using the available
    chassis axes. Each corner contributes a yaw correction and its release.
    """
    def rate(value, limits):
        return limits[1] if value >= 0. else -limits[0]

    x_scale, y_scale = max(.1, *map(abs, x_limit)), max(.1, *map(abs, y_limit))
    heading = 0.
    prior_yaw = previous[2] / max(.2, rate(previous[2], yaw_limit))
    aligned = abs(x_limit[1] - previous[0]) / x_scale + abs(previous[1]) / y_scale
    fixed = abs(prior_yaw)
    vx, vy = previous[:2]
    for (f, r), (next_f, next_r) in zip(points, points[1:]):
        dx, dy = next_f - f, r - next_r  # grid-right is negative body lateral velocity
        if math.hypot(dx, dy) < 1e-8:
            continue
        tangent = math.atan2(dy, dx)
        turn = math.remainder(tangent - heading, math.tau)
        if abs(turn) >= 1e-8:
            yaw = rate(turn, yaw_limit)
            if yaw <= 0.:
                aligned = math.inf
            else:
                # Compare yaw demand over a common one-second steering interval.
                demand = turn / max(.2, yaw)
                aligned += abs(demand - prior_yaw) + abs(demand)
            prior_yaw = 0.
        heading = tangent
        x_rate, y_rate = rate(dx, x_limit), rate(dy, y_limit)
        if (abs(dx) >= 1e-8 and x_rate <= 0.) or (abs(dy) >= 1e-8 and y_rate <= 0.):
            fixed = math.inf
        elif math.isfinite(fixed):
            interval = max(abs(dx) / x_rate if abs(dx) >= 1e-8 else 0.,
                           abs(dy) / y_rate if abs(dy) >= 1e-8 else 0.)
            if interval:
                current_vx, current_vy = dx / interval, dy / interval
                fixed += abs(current_vx - vx) / x_scale + abs(current_vy - vy) / y_scale
                vx, vy = current_vx, current_vy
    return fixed, aligned + abs(prior_yaw) if x_limit[1] > 0. else math.inf


def route_velocity_change(points, x_limit, y_limit, yaw_limit, previous):
    return min(route_motion_costs(points, x_limit, y_limit, yaw_limit, previous))


@dataclass(frozen=True)
class ClearanceProfile:
    """Soft distances to registered occupied squares; all distances saturate at preferred."""
    minimum: float
    exit: float
    low_distance: float
    low_extent: float
    exposure: float
    cost: float


def clearance_profile(gaps, axis, distance, preferred):
    shortfall = np.clip(1. - gaps / preferred, 0., 1.)
    weights = np.diff(axis)
    mean = float(np.dot(weights, (shortfall[:-1] + shortfall[1:]) / 2) / weights.sum()
                 if weights.sum() else shortfall[-1])
    # Length/time exposed according to the piecewise-linear capped gap at the sampled poses.
    low = (shortfall[:-1] > 0.) | (shortfall[1:] > 0.)
    low_distance = float(np.sum(np.diff(distance)[low]))
    cost = .35 * shortfall.max() + .4 * mean + .25 * shortfall[-1]
    return ClearanceProfile(float(gaps.min()), float(gaps[-1]), low_distance, float(weights[low].sum()), mean, float(cost))


def route_clearance_cost(points, obstacles, geometry, half_width, *, lateral=True, margin=0., preferred=.30,
                         measured_faces=None, unknown=None):
    """Map prior on the finite reference, sampled about the actual drive pivot."""
    layers = obstacles if isinstance(obstacles, PreparedObstacleLayers) else PreparedObstacleLayers(obstacles, ())
    if not layers.layers and unknown is None:
        return 0.
    vertices = np.asarray(points, dtype=float)
    starts, steps = vertices[:-1], np.diff(vertices, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    valid = lengths > 1e-8
    if not valid.any():
        return 0.
    lengths, starts, steps = lengths[valid], starts[valid], steps[valid]
    ends = np.cumsum(lengths)
    # A map prior can only compare local references. Keep an external goal
    # from allocating a trajectory proportional to its world distance.
    window = min(ends[-1], math.hypot(*(np.subtract(SUPPORTED_REGION[1], SUPPORTED_REGION[0]))))
    axis = np.unique(np.r_[0., ends[ends < window], np.linspace(0., window, max(2, math.ceil(window / RESOLUTION) + 1))])
    segment = np.searchsorted(ends, axis, side="left").clip(max=len(ends)-1)
    tangents = steps[segment] / lengths[segment, None]
    xy = starts[segment] + (axis - (ends-lengths)[segment])[:, None] * tangents
    yaw = np.zeros(len(axis)) if lateral else np.arctan2(tangents[:, 1], tangents[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    pf, pr = geometry.pivot
    xy += np.column_stack((pf*(1-c) + pr*s, pr*(1-c) - pf*s))
    poses = np.column_stack((xy, yaw))
    front, rear = geometry.front + margin, geometry.rear + margin
    gaps = layers.row_clearance(poses, front, rear, half_width, 0., preferred)
    if unknown is not None:
        gaps = np.minimum(gaps, unknown.row_clearance(poses, front, rear, half_width, 0., preferred))
    profile = clearance_profile(gaps, axis, axis, preferred)
    faces = layers if measured_faces is None else measured_faces
    center = xy + (front-rear)/2 * np.column_stack((c, s))
    imbalance = faces.flank_imbalance(center, tangents, yaw, (front+rear)/2, half_width)
    return profile.cost + float(np.dot(np.diff(axis), (imbalance[1:]+imbalance[:-1])/2) / axis[-1])


def _clearance_shortfall(gap, desired):
    return np.square(np.maximum(0., 1. - gap / max(RESOLUTION, desired)))


def shortest_path(allowed, start, goal, *, later_goal=False, last_goal_col=None, steps=STEPS,
                  target_cells=None, target_cost=None, cell_cost=None):
    if not allowed[start]:
        return None
    if target_cells is None:
        goal_row, goal_col = goal
        last_row = allowed.shape[0] - 1 if later_goal else goal_row
        last_col = goal_col if last_goal_col is None else last_goal_col
        if not allowed[goal_row:last_row + 1, goal_col:last_col + 1].any():
            return None
    else:
        rows, cols = np.nonzero(allowed & target_cells)
        if not rows.size:
            return None
        goal_row, last_row = int(rows.min()), int(rows.max())
        goal_col, last_col = int(cols.min()), int(cols.max())
    best_target_cost = (target_cost[rows, cols].min()
                        if target_cost is not None and target_cells is not None else None)

    if target_cells is not None:
        top = target_cost[rows, cols] == best_target_cost if best_target_cost is not None else slice(None)
        nearest_row = int(rows[top].min())
        row, col = start
        if (nearest_row > row and (1, 0) in steps and target_cells[nearest_row, col]
                and (best_target_cost is None or target_cost[nearest_row, col] == best_target_cost)):
            lane = np.s_[row+1:nearest_row+1, col]
            # Every eligible best goal requires at least this much forward travel.
            # A traversable axial path with zero added cost attains that lower bound.
            if allowed[lane].all() and (cell_cost is None or not cell_cost[lane].any()):
                return [(r, col) for r in range(row, nearest_row+1)]

    if best_target_cost is not None:
        # Distance to the bounding box of the best-ranked goals is a lower bound.
        rr, cc = np.ogrid[:allowed.shape[0], :allowed.shape[1]]
        dr = np.maximum(0, np.maximum(rows[top].min() - rr, rr - rows[top].max()))
        dc = np.maximum(0, np.maximum(cols[top].min() - cc, cc - cols[top].max()))
        ranked_distance = np.hypot(dr, dc)

    # Give each grid cell a row-major heap key. Scalar distance and parent
    # lookups dominate repeated side and footprint searches on the control tick.
    row_count, col_count = allowed.shape
    if best_target_cost is None:
        row_gap = [max(goal_row - r, r - last_row, 0) for r in range(row_count)]
        col_gap = [max(goal_col - c, c - last_col, 0) for c in range(col_count)]
        ranked_distance = [[math.hypot(dr, dc) for dc in col_gap] for dr in row_gap]
    # Block the border so diagonal moves can test both cardinal neighbours
    # with the same offsets at every cell, including corners.
    moves = [(dr, dc) for dr, dc in steps if abs(dr) < row_count and abs(dc) < col_count]
    pad_row = max((abs(dr) for dr, _ in moves), default=0)
    pad_col = max((abs(dc) for _, dc in moves), default=0)
    padding = ((pad_row, pad_row), (pad_col, pad_col))
    traversable = np.pad(allowed, padding).ravel().tolist()
    stride = col_count + 2 * pad_col
    origin = pad_row * stride + pad_col
    start_id = origin + start[0] * stride + start[1]
    heuristic = np.pad(ranked_distance, padding).ravel().tolist()
    costs = np.pad(cell_cost, padding).ravel().tolist() if cell_cost is not None else [0.] * len(traversable)
    queue = [(heuristic[start_id], 0.0, start_id)]
    cost = [math.inf] * len(traversable)
    cost[start_id] = 0.
    parents = [-1] * len(traversable)
    best, best_score = None, (math.inf, math.inf)

    def path_to(cell):
        path = []
        while cell != -1:
            path.append(divmod(cell - origin, stride))
            cell = parents[cell]
        return path[::-1]

    offsets = [(dr * stride + dc, dr * stride, dc, math.hypot(dr, dc)) for dr, dc in moves]
    while queue:
        _, walked, current = heapq.heappop(queue)
        if walked > cost[current]:
            continue
        row, col = divmod(current - origin, stride)
        if (goal_col <= col <= last_col and goal_row <= row <= last_row
                and (target_cells is None or target_cells[row, col])):
            if target_cost is None or target_cost[row, col] == best_target_cost:
                return path_to(current)
            score = (target_cost[row, col], walked)
            if score < best_score:
                best, best_score = current, score
        for offset, along, across, step_cost in offsets:
            nxt = current + offset
            if not (traversable[nxt] and traversable[current + along] and traversable[current + across]):
                continue
            distance = walked + step_cost * (1. + costs[nxt])
            if distance < cost[nxt]:
                cost[nxt] = distance
                parents[nxt] = current
                heapq.heappush(queue, (distance + heuristic[nxt], distance, nxt))
    return path_to(best) if best is not None else None


def plan_right(grid, start, right, goal, half_cells, allow_unknown=False):
    allowed = allowed_centers(grid, start, half_cells, allow_unknown)
    # Reach the right of the box before crossing its depth, continue along
    # that side, then return toward the original centerline. All three legs
    # are needed before a right detour is reported.
    first = allowed.copy()
    first[right[0]+1:, :] = False
    passing = allowed.copy()
    passing[:, :right[1]] = False
    passing[:right[0], :] = False
    passing[goal[0]+1:, :] = False
    rejoin = allowed.copy()
    rejoin[:goal[0], :] = False
    right_ahead = (goal[0], right[1])
    pieces = (shortest_path(first, start, right),
              shortest_path(passing, right, right_ahead),
              shortest_path(rejoin, right_ahead, goal))
    if any(piece is None for piece in pieces):
        return None
    return pieces[0] + pieces[1][1:] + pieces[2][1:]


def intrinsics_for(geometry, height, width):
    fx, cx = geometry.horizontal.for_width(width)
    calib_height, fy, cy = geometry.vertical
    scale = height / calib_height
    fy, cy = fy * scale, (cy + 0.5) * scale - 0.5
    return fx, cx, fy, cy


def target_projection(geometry, horizontal, shape):
    if geometry is None or geometry.horizontal is None or geometry.vertical is None:
        return TargetProjection(*horizontal.for_width(shape[1])) if horizontal is not None else None
    axes = geometry.heading_axes.T @ geometry.base_from_optical[:2, :3]
    return TargetProjection(*intrinsics_for(geometry, *shape), tuple(map(tuple, axes)))


def optical_ground_plane(frame, geometry, ground):
    """Optical plane (normal, offset), where normal · point = offset."""
    if ground is None:
        return None
    rows, cols = np.nonzero(ground[::4, ::4])
    if rows.size < 3:
        return None
    rows, cols = rows * 4, cols * 4
    fx, cx, fy, cy = intrinsics_for(geometry, *frame.shape)
    z = frame[rows, cols]
    x, y = (cols - cx) / fx * z, (rows - cy) / fy * z
    a, b, c = np.linalg.lstsq(np.column_stack((x, z, np.ones_like(z))), y, rcond=None)[0]
    return np.array([-a, 1., -b]), c


class DepthGrid(tuple):
    """Planning visibility and occupancy, with stronger evidence for clearing memory."""

    def __new__(cls, free, occupied, confirmed_free, rememberable=None, ambiguous=None):
        grid = super().__new__(cls, (free, occupied))
        grid.confirmed_free = confirmed_free
        grid.rememberable = rememberable
        grid.ambiguous = ambiguous
        return grid


def confirmed_free(grid):
    return getattr(grid, "confirmed_free", grid[0])


def frozen_mask(mask):
    if not mask.flags.writeable and mask.flags.owndata:
        return mask
    result = mask.copy()
    result.setflags(write=False)
    return result


def frozen_grid(grid):
    """Share the same immutable projection with routing, planning and publication."""
    free, occupied = grid
    clear = confirmed_free(grid)
    frozen_free = frozen_mask(free)
    rememberable = getattr(grid, "rememberable", None)
    ambiguous = getattr(grid, "ambiguous", None)
    return DepthGrid(frozen_free, frozen_mask(occupied), frozen_free if clear is free else frozen_mask(clear),
                     frozen_mask(rememberable) if rememberable is not None else None,
                     frozen_mask(ambiguous) if ambiguous is not None else None)


def observe(frame, geometry, right, forward, resolution, ground, *, max_hit_depth=None,
            require_valid_depth=False, check_free_space=True):
    valid = np.isfinite(frame) & (frame > 0.) if frame is not None else None
    if geometry.horizontal is None or geometry.vertical is None or valid is None or not valid.any():
        if require_valid_depth:
            return None
        empty = np.zeros(right.shape, dtype=bool)
        return empty, empty.copy()
    evidence = ground if isinstance(ground, SurfaceEvidence) else classify_surface(
        frame, geometry.horizontal, geometry.vertical, geometry=geometry)
    samples = valid if check_free_space else evidence.obstacle
    if max_hit_depth is not None:
        samples = samples & (frame <= max_hit_depth)
    transform = geometry.base_from_optical
    if transform[0, 0] == transform[0, 1] == 0. and transform[0, 2] == 1.:
        lower = forward[0, 0] - transform[0, 3] - resolution
        upper = forward[-1, 0] - transform[0, 3] + resolution
        samples = samples & (frame >= lower) & (frame <= upper)
    row, col = np.nonzero(samples)
    z = frame[row, col]
    fx, cx, fy, cy = intrinsics_for(geometry, *frame.shape)
    x, y = (col-cx)/fx*z, (row-cy)/fy*z
    return _project_observed(geometry, right, forward, resolution, x, y, z,
                             evidence.obstacle[row, col], floor_samples=evidence.ground[row, col],
                             check_free_space=check_free_space)


def optical_points_in_grid(geometry, x, y, z):
    """Native forward/right coordinates of optical right/down/forward samples."""
    transform = geometry.base_from_optical
    forward = x * transform[0, 0] + y * transform[0, 1] + z * transform[0, 2] + transform[0, 3]
    left = x * transform[1, 0] + y * transform[1, 1] + z * transform[1, 2] + transform[1, 3]
    return forward, -left


def _project_observed(geometry, right, forward, resolution, x, y, z, hits, *,
                      check_free_space, floor_samples):
    body_f, body_r = optical_points_in_grid(geometry, x, y, z)
    row = np.rint((body_f - forward[0, 0]) / resolution).astype(int)
    col = np.rint((body_r - right[0, 0]) / resolution).astype(int)
    inside = (row >= 0) & (row < right.shape[0]) & (col >= 0) & (col < right.shape[1])
    cells = row[inside] * right.shape[1] + col[inside]
    occupied = np.zeros(right.shape, bool)
    occupied.flat[cells[hits[inside]]] = True
    free = np.zeros(right.shape, bool)
    if not check_free_space:
        return free, occupied
    floor = floor_samples[inside]
    ambiguous = np.zeros(right.shape, bool)
    ambiguous.flat[cells[~floor & ~hits[inside]]] = True
    votes = np.bincount(cells[floor], minlength=right.size).reshape(right.shape)
    free = (votes > 0) & ~occupied & ~ambiguous
    return DepthGrid(free, occupied, free & (votes >= 3), occupied, ambiguous)


@dataclass(frozen=True)
class Geometry:
    horizontal: HorizontalIntrinsics
    vertical: tuple[int, float, float]
    base_from_optical: np.ndarray
    front: float
    rear: float
    height: float | None
    free_space_validated: bool = True
    # Old positional constructors use front=0 for a lens-origin approximation.
    frame: str | None = None
    body_extents: tuple[float, float] | None = None
    # Physical pivot in (forward,right) relative to the odometry body origin.
    rotation_center: tuple[float, float] | None = None
    tracking_residual: TrackingResidual | None = None
    startup_delay_s: float | None = None

    @property
    def heading_axes(self):
        """Orthonormal camera heading and left direction in the horizontal body plane."""
        dx, dy = self.base_from_optical[:2, 2]
        norm = math.hypot(dx, dy)
        if norm:
            return np.array(((dx, -dy), (dy, dx))) / norm
        # A vertical lens has no horizontal heading. Use the body axes for
        # measured points; footprint-only geometries have no camera frame.
        return np.eye(2) if self.horizontal is not None else None

    @property
    def camera_approx(self):
        return self.frame == "camera_approx" if self.frame is not None else self.front == 0.

    @property
    def lens_front_offset(self):
        if not self.camera_approx:
            return 0.
        return self.body_extents[0] if self.body_extents else self.half_length

    @property
    def pivot(self):
        x, y = self.rotation_center or (0., 0.)
        if self.camera_approx:
            # In fallback mode the camera is assumed at the physical front.
            return x - self.lens_front_offset, y
        return x, y

    def mounted(self, transform):
        extents = self.body_extents or ((self.half_length, self.half_length)
                                        if self.camera_approx else (self.front, self.rear))
        return replace(self, base_from_optical=transform, front=extents[0], rear=extents[1], frame="body")

    @property
    def half_length(self):
        return (self.front + self.rear) / 2


def camera_square(horizontal, vertical, half_width, *, half_length=None, at_front=False,
                  body_extents=None, rotation_center=None, tracking_residual=None, startup_delay_s=None):
    """Build a camera-frame approximation of the chassis footprint."""
    if (horizontal is None or vertical is None or type(half_width) not in (int, float)
            or not 0 < half_width < math.inf):
        return None
    if body_extents is not None and (not isinstance(body_extents, (tuple, list)) or len(body_extents) != 2
            or any(type(x) not in (int, float) or not 0 <= x < math.inf for x in body_extents)
            or not 0 < sum(body_extents) < math.inf):
        return None
    if rotation_center is not None and (not isinstance(rotation_center, (tuple, list)) or len(rotation_center) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in rotation_center)):
        return None
    body_extents = tuple(body_extents) if body_extents is not None else None
    rotation_center = tuple(rotation_center) if rotation_center is not None else None
    # Axis convention only: optical (right, down, forward) to (forward, left, up).
    axes = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                     [0., -1., 0., 0.], [0., 0., 0., 1.]])
    extent = (half_length if type(half_length) in (int, float)
              and math.isfinite(half_length) and half_length > 0 else half_width)
    extents = body_extents or (extent, extent)
    front, rear = (0., sum(extents)) if at_front else extents
    return Geometry(horizontal, vertical, axes, front, rear, None,
                    frame="camera_approx" if at_front else "body", body_extents=body_extents,
                    rotation_center=rotation_center, tracking_residual=tracking_residual,
                    startup_delay_s=startup_delay_s)


def body_square(geometry, vendor):
    """A yaw sweep needs a declared transform about the odometry body origin."""
    if geometry is None or not isinstance(vendor, dict):
        return None
    matrix = vendor.get("body_from_optical")
    invert = matrix is None and vendor.get("cloud_frame_id") in ("body", "base_link")
    if invert:
        matrix = vendor.get("camera_optical_from_cloud")
    try:
        transform = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-6)):
        return None
    rotation = transform[:3, :3]
    if not (np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            and math.isclose(np.linalg.det(rotation), 1., abs_tol=1e-5)):
        return None
    if invert:
        transform = np.linalg.inv(transform)
    if transform[0, 2] < .75:  # Unambiguous forward-facing optical axis.
        return None
    return geometry.mounted(transform)


@dataclass(frozen=True)
class Detour:
    command: tuple[float, float] | None
    points: tuple[tuple[float, float], ...]  # metres, (forward, right)
    geometry: Geometry
    preview: tuple[tuple[float, float], ...] = ()
    reachable_prefix: bool = False
    topology: tuple[tuple[float, float], ...] = ()  # original ordered nodes, in the observed grid
    passage_exit: tuple[tuple[float, float], tuple[float, float]] | None = None
    corridor_corner: bool = False
    blocker_exit: tuple[tuple[float, float], tuple[float, float]] | None = None  # rear-clear line in route coordinates
    exit_face: tuple[tuple[float, float], tuple[float, float]] | None = None  # physical far face in the grid


def rear_past_face(face, front, rear, width, error=0.):
    """Compare the least-advanced corner of the current body with a registered physical face."""
    if face is None:
        return True
    a, b = np.asarray(face)
    edge = b-a
    length = math.hypot(*edge)
    if length <= 1e-8:
        return False
    nx, ny = edge[1]/length, -edge[0]/length
    trailing = min(nx*front, -nx*rear) - abs(ny)*width
    return trailing > nx*a[0] + ny*a[1] + error



def passage_ahead(exit_line, origin=(0., 0.)):
    if exit_line is None:
        return False
    (forward, right), (end_forward, end_right) = exit_line
    return (end_right - right) * (forward - origin[0]) - (end_forward - forward) * (right - origin[1]) > 0.


def has_corridor_corner(points, span):
    """Identify a turn with room for distinct entry and exit headings."""
    if len(points) < 3:
        return False
    start = next((i for i, p in enumerate(points) if math.dist(p, points[0]) >= span), None)
    end = next((i for i in range(len(points) - 1, -1, -1)
                if math.dist(points[i], points[-1]) >= span), None)
    if start is None or end is None or start > end:
        return False
    a = math.atan2(points[start][1] - points[0][1], points[start][0] - points[0][0])
    b = math.atan2(points[-1][1] - points[end][1], points[-1][0] - points[end][0])
    return abs(math.remainder(b - a, math.tau)) >= math.pi / 4


def corridor_corner_route(grid, geometry, half_width, target):
    """Preview a forward quarter turn only where a wall and a clear exit are observed."""
    free, occupied = grid
    pivot = geometry.pivot[0]
    if target[0] <= pivot:
        return None
    sides = (math.copysign(1., target[1]),) if abs(target[1]) >= half_width else (1., -1.)
    front_wall = occupied[:, abs(RIGHT[0]) <= 2 * half_width]
    wall_rows = np.flatnonzero((front_wall.sum(axis=1) >= math.ceil(1.5 * half_width / RESOLUTION))
                               & (FORWARD[:, 0] > max(0., geometry.front)))
    if not len(wall_rows):
        return None
    planes = wall_rows[np.argsort(-front_wall.sum(axis=1)[wall_rows], kind="stable")[:3]]
    obstacles = occupied_squares(occupied)
    shadow = occluded_cells(free, occupied, geometry)
    origin = (geometry.base_from_optical[0, 3], -geometry.base_from_optical[1, 3])
    points = obstacles.centers - origin
    ranges = np.hypot(*points.T)
    angles = np.arctan2(points[:, 1], points[:, 0])

    def visible(f, r):
        if observed_waypoint(free, f, r):
            return True
        if not observed_waypoint(~shadow & ~occupied, f, r):
            return False
        f, r = f - origin[0], r - origin[1]
        # A depth return beyond the exit also provides line-of-sight evidence
        # when the floor itself cannot be classified.
        angle = math.atan2(r, f)
        return bool(((abs(angles - angle) <= .05) & (ranges >= math.hypot(f, r) + RESOLUTION)).any())

    def checked_turn(side, exit_f, radius):
        entry = exit_f - radius
        if entry < 0. or not visible(pivot + exit_f, side * (radius + half_width)):
            return None, 0.
        approach = [(f, 0., 0.) for f in np.arange(0., entry, RESOLUTION)]
        curve = [(entry + radius * math.sin(a), side * radius * (1 - math.cos(a)), side * a)
                 for a in np.linspace(0., math.pi / 2, math.ceil(radius * math.pi / (2 * RESOLUTION)) + 1)]
        leaving = [(exit_f, side * (radius + r), side * math.pi / 2)
                   for r in np.linspace(0., half_width, math.ceil(half_width / RESOLUTION) + 1)[1:]]
        path = (*approach, *curve, *leaving)
        poses = tuple((pivot + f, r, yaw) for f, r, yaw in path)
        front, rear = (geometry.front - pivot, geometry.rear + pivot)
        gap, hit = rectangle_clearance(poses, obstacles, front, rear, half_width, padding=RESOLUTION / 2)
        if hit is not None:
            return None, 0.
        return Detour(None, tuple((float(f), float(r)) for f, r, _ in path), geometry, corridor_corner=True), gap

    routes = []
    for side in sides:
        for row in planes:
            plane = FORWARD[row, 0]
            side_wall = occupied & (FORWARD >= pivot) & (FORWARD < plane - 2 * RESOLUTION)
            side_wall &= (-side * RIGHT >= half_width) & (-side * RIGHT <= 3 * half_width)
            if np.count_nonzero(side_wall.any(axis=1)) * RESOLUTION < 2 * half_width:
                continue
            # Leave room at the end wall even while the front corner of the
            # rectangular footprint rotates about the pivot.
            exit_f = plane - pivot - max(half_width, geometry.half_length) - 2 * RESOLUTION
            for scale in (2., 1.5, 1.):
                radius = scale * half_width
                route, gap = checked_turn(side, exit_f, radius)
                if route is None:
                    continue
                # A legal turn can still skim the end wall. Compare an earlier
                # turn on the same side while its exit is visible and reachable.
                if gap < half_width:
                    earlier, earlier_gap = checked_turn(side, exit_f - half_width, radius)
                    if earlier is not None and earlier_gap > gap:
                        route = earlier
                routes.append(route)
                break
            else:
                continue
            break
    return routes[0] if len(routes) == 1 else None


def register_passage_route(route, previous, current, travel_m, turn_rad, *, pivot=0.):
    """Transfer a reference between two nearby depth grids with observable motion."""
    cells = np.argwhere(previous)
    if len(cells) < 12 or np.count_nonzero(current) < 12:
        return None
    if len(cells) > 144:
        cells = cells[::math.ceil(len(cells) / 144)]
    points = cells - START
    # One-cell neighbours tolerate changes in voxel assignment between views.
    padded = np.pad(current, 1)
    support = current.astype(float)
    for dr, dc in CARDINAL_STEPS:
        support = np.maximum(support, .5 * padded[1+dr:1+dr+SHAPE[0], 1+dc:1+dc+SHAPE[1]])
    extent = math.ceil(travel_m / RESOLUTION)
    steps = np.arange(-extent, extent + 1)
    shifts = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    shifts = shifts[np.hypot(*shifts.T) <= extent]
    angles = np.linspace(-turn_rad, turn_rad, 2 * math.ceil(turn_rad / .025) + 1)
    scores = []
    for angle in angles:
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array(((c, s), (-s, c)))
        transformed = np.rint(points @ rotation).astype(int) + START + shifts[:, None, :]
        row, col = transformed[..., 0], transformed[..., 1]
        valid = (0 <= row) & (row < SHAPE[0]) & (0 <= col) & (col < SHAPE[1])
        matched = support[row.clip(0, SHAPE[0]-1), col.clip(0, SHAPE[1]-1)] * valid
        scores.append(matched.mean(axis=1))
    scores = np.stack(scores)
    quality = scores.max()
    # Quantized depth cells can score a slightly rotated wall higher than
    # the same wall on the next exposure. Prefer the smaller correction
    # within one cell's sampling uncertainty.
    magnitude = abs(angles)[:, None] / .05 + np.hypot(*shifts.T)[None, :]
    yaw, shift = np.unravel_index(np.where(scores >= quality - .025, magnitude, np.inf).argmin(), scores.shape)
    distinct = ((abs(angles - angles[yaw])[:, None] > .05 + 1e-9)
                | (np.hypot(*(shifts - shifts[shift]).T)[None, :] >= 1.5))
    if quality < .65 or np.any(scores[distinct] >= quality - .08):
        return None
    c, s = math.cos(angles[yaw]), math.sin(angles[yaw])
    rotation = np.array(((c, s), (-s, c)))
    mapped = (np.asarray(route) + (pivot, 0.)) @ rotation + shifts[shift] * RESOLUTION - (pivot, 0.)
    return tuple(map(tuple, mapped))


def target_in_grid(geometry, forward, right):
    f, left = geometry.base_from_optical[:2] @ (right, 0., forward, 1.)
    return float(f), -float(left)


def horizontal_target_in_grid(geometry, forward, right):
    """Map horizontal, lens-relative target coordinates to grid forward/right."""
    axes = geometry.heading_axes
    if axes is None:
        # A footprint without a forward-facing camera has no metric heading frame.
        return target_in_grid(geometry, forward, right)
    f, left = axes @ (forward, -right) + geometry.base_from_optical[:2, 3]
    return float(f), -float(left)


def _front_sweep_reach(geometry, half_width):
    return math.hypot(geometry.half_length, half_width) + RESOLUTION


def _front_blind_sides(geometry, half_width):
    return ((abs(RIGHT) > half_width + RESOLUTION / 2)
            & (abs(RIGHT) <= half_width + 3 * RESOLUTION / 2)
            & (FORWARD >= -geometry.rear) & (FORWARD <= _front_sweep_reach(geometry, half_width)))


def front_flank_observations(projection, geometry, half_width):
    """Return near, passing, and still-visible flank evidence for each side."""
    reach = _front_sweep_reach(geometry, half_width)
    passing_reach = max(reach, geometry.rear + half_width)
    visible_reach = passing_reach + half_width
    no_flanks = (False, False)
    if not ((projection.frame > 0.) & (projection.frame <= visible_reach + RESOLUTION / 2)).any():
        return no_flanks, no_flanks, no_flanks
    grid = projection.grid_for(geometry, require_valid_depth=True, check_free_space=False)
    if grid is None:
        return no_flanks, no_flanks, no_flanks
    forward = grid[1] & (FORWARD >= 0.)
    radius_sq = FORWARD**2 + RIGHT**2
    close = (forward & (radius_sq <= reach**2)
             & (abs(RIGHT) >= max(RESOLUTION, half_width - 2 * RESOLUTION)))
    flanks = forward & (abs(RIGHT) >= half_width)
    passing = flanks & (radius_sq <= passing_reach**2)
    visible = flanks & (radius_sq <= visible_reach**2)
    sides = (RIGHT < 0., RIGHT > 0.)
    return (tuple(bool((close & side).any()) for side in sides),
            tuple(np.count_nonzero(passing & side) >= 2 for side in sides),
            tuple(np.count_nonzero(visible & side) >= 2 for side in sides))


def front_flank_guard(geometry, half_width, left, right):
    """Keep the current chassis corridor without estimating the old wall position."""
    return occupied_squares(_front_blind_sides(geometry, half_width)
                            & ((left & (RIGHT < 0.)) | (right & (RIGHT > 0.))))


def front_corner_sweep_grid(frame, geometry, half_width, occupied, *, guard_blind_sides=False):
    """Constrain the blind corner beside a continuous wall reaching the image edge."""
    if not geometry.camera_approx or geometry.horizontal is None or geometry.vertical is None or not occupied.any():
        return occupied
    height, width = frame.shape
    fx, cx, _, cy = intrinsics_for(geometry, height, width)
    row = round(cy)
    if not 1 <= row < height - 1 or not 0 < cx < width - 1 or width < 16:
        return occupied
    guard = occupied
    if guard_blind_sides:
        reach = _front_sweep_reach(geometry, half_width)
        near_front = (FORWARD >= 0.) & (FORWARD**2 + RIGHT**2 <= reach**2)
        if (occupied & near_front).any():
            # A close face can move across the edge of the image during a
            # turn. The opposite side is already blind. Limit expansion of
            # the current chassis corridor until the near front reopens.
            guard = occupied | _front_blind_sides(geometry, half_width)
    for side in (-1, 1):
        edge = 0 if side < 0 else width - 1
        edge_z = frame[row, edge]
        if not 0. < edge_z < half_width * fx / abs(edge - cx):
            continue
        cols = edge - side * np.arange(width // 4 + 1)
        strip = frame[row-1:row+2, cols]
        if not (np.isfinite(strip).all() and (strip > 0.).all()):
            continue
        z = np.median(strip, axis=0)
        right = (cols - cx) * z / fx
        span = right[-1] - right[0]
        if abs(span) < RESOLUTION / 2:
            continue
        slope = (z[-1] - z[0]) / span
        # An oblique wall can reach the blind corner before the centre ray
        # gets close. Require the same continuous, occupied depth strip.
        if abs(slope) > 2. or np.max(abs(strip - (z[0] + slope * (right-right[0])))) > RESOLUTION / 8:
            continue
        indices = np.rint(np.column_stack((z, right)) / RESOLUTION) + START
        if np.any(indices < 0) or np.any(indices >= occupied.shape):
            continue
        rows, columns = indices.astype(int).T
        if not occupied[rows, columns].all():
            continue
        # Only the command sweep uses this short continuation. Keep it out of
        # measured occupancy and memory so the next view can reveal an opening.
        lateral = side * RIGHT
        corner = (lateral >= side * right[0]) & (lateral <= half_width + RESOLUTION / 2)
        line = z[0] + slope * (RIGHT - right[0])
        guard = guard | (corner & (abs(FORWARD - line) <= RESOLUTION * (1 + abs(slope)) / 2))
    return guard


def mask_bits(mask):
    """Flat bit plane with the same cell order for every exposure."""
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


@dataclass(frozen=True)
class SweepPlanes:
    occupied: int
    free: int
    confirmed: int
    ambiguous: int
    shadow: int
    valid_rays: int
    shape: tuple


class DepthProjection:
    """Keep raw projections for one received frame, shared by both timers."""

    def __init__(self, frame, ground, evidence=None):
        self.frame, self.ground, self.evidence = frame, ground, evidence
        self._lock = Lock()
        self._grids = {}
        self._surfaces = {}
        self._sweep_planes = {}
        self._received = False

    @classmethod
    def received(cls, frame, ground, evidence=None):
        # Only the decoder's bytes-backed frames are safe to share across timers.
        immutable = isinstance(getattr(frame.base, "base", None), bytes) and not frame.flags.writeable
        if immutable and ground is not None and evidence is None:
            ground = np.frombuffer(ground.tobytes(), dtype=ground.dtype).reshape(ground.shape)
        projection = cls(frame, ground, evidence)
        projection._received = immutable
        return projection

    @staticmethod
    def for_observation(depth):
        projection = depth.get("grid_projection")
        if (isinstance(projection, DepthProjection) and projection._received
                and projection.frame is depth["map"] and projection.ground is depth.get("ground")
                and projection.evidence is depth.get("surface_evidence", projection.evidence)):
            return projection
        return DepthProjection(depth["map"], depth.get("ground"), depth.get("surface_evidence"))

    def approach_rays(self, geometry, low, high):
        """Measured returns in or ahead of the swept native corridor, including its registration margin.

        Classified occupancy and positive ground/visibility support anywhere in the
        full regional footprint are checked independently. Distant returns solely
        beside that footprint are not positive range evidence for this command.
        """
        frame = self.frame
        rows, cols = np.ogrid[:frame.shape[0], :frame.shape[1]]
        fx, cx, fy, cy = intrinsics_for(geometry, *frame.shape)
        mount = geometry.base_from_optical
        with np.errstate(invalid="ignore"):
            forward = frame * (mount[0, 0]*(cols-cx)/fx + mount[0, 1]*(rows-cy)/fy + mount[0, 2]) + mount[0, 3]
            right = -frame * (mount[1, 0]*(cols-cx)/fx + mount[1, 1]*(rows-cy)/fy + mount[1, 2]) - mount[1, 3]
        return mask_bits((forward >= low[0]) & (right >= low[1]) & (right <= high[1]))

    def sweep_planes(self, geometry, half_width, blind, *, prepared_only=False):
        key = (geometry.horizontal, geometry.vertical, geometry.front, geometry.rear, geometry.height,
               geometry.base_from_optical.tobytes(), geometry.camera_approx, half_width, blind)
        with self._lock:
            if key in self._sweep_planes or prepared_only:
                return self._sweep_planes.get(key)
        grid = self.grid_for(geometry, require_valid_depth=True, check_free_space=True)
        if grid is None:
            return None
        occupied = front_corner_sweep_grid(self.frame, geometry, half_width, grid[1], guard_blind_sides=blind)
        ambiguous = getattr(grid, "ambiguous", None)
        planes = SweepPlanes(mask_bits(occupied), mask_bits(grid[0]), mask_bits(confirmed_free(grid)),
                             mask_bits(ambiguous) if ambiguous is not None else 0,
                             mask_bits(occluded_cells(*grid, geometry)),
                             mask_bits(np.isfinite(self.frame) & (self.frame > 0.)), self.frame.shape)
        with self._lock:
            if len(self._sweep_planes) >= 4:
                self._sweep_planes.clear()
            return self._sweep_planes.setdefault(key, planes)

    def surface_for(self, geometry):
        if self.evidence is not None:
            # This exposure's measured calibration owns its optical evidence.
            # Consumers may project it into more than one chassis footprint.
            return self.evidence
        if geometry.horizontal is None or geometry.vertical is None:
            return None
        key = (geometry.horizontal, geometry.vertical, geometry.height, geometry.base_from_optical.tobytes())
        with self._lock:
            surface = self._surfaces.get(key)
        if surface is None:
            surface = classify_surface(self.frame, geometry.horizontal, geometry.vertical, geometry=geometry)
            with self._lock:
                if len(self._surfaces) >= 2:
                    self._surfaces.clear()
                surface = self._surfaces.setdefault(key, surface)
        return surface

    def grid_for(self, geometry, *, require_valid_depth, check_free_space):
        geometry_key = (geometry.horizontal, geometry.vertical, geometry.front, geometry.height,
                        geometry.base_from_optical.tobytes())
        key = (geometry_key, check_free_space)
        with self._lock:
            # The free-space query only changes free cells. Its occupied mask
            # can also serve the command timer's occupancy-only checks.
            full = (geometry_key, True)
            if full in self._grids:
                key = full
            cached = key in self._grids
            grid = self._grids.get(key)
        if not cached:
            # The command timer can check occupancy while planning computes
            # free space for the same image.
            projected = observe(self.frame, geometry, RIGHT, FORWARD, RESOLUTION, self.surface_for(geometry),
                                require_valid_depth=True, check_free_space=check_free_space)
            if projected is not None:
                projected = frozen_grid(projected)
            with self._lock:
                if key not in self._grids and len(self._grids) == 4:
                    del self._grids[next(iter(self._grids))]
                grid = self._grids.setdefault(key, projected)
        if grid is not None and not check_free_space and key == full:
            empty = np.zeros(SHAPE, bool)
            empty.setflags(write=False)
            return DepthGrid(empty, grid[1], empty, grid.rememberable)
        if grid is None and not require_valid_depth:
            empty = np.zeros(SHAPE, dtype=bool)
            return empty, empty.copy()
        return grid


def project_observation(observation, geometry, *, require_valid_depth=False, check_free_space=True):
    projection = observation.get("grid_projection")
    if projection is not None:
        return projection.grid_for(geometry, require_valid_depth=require_valid_depth,
                                   check_free_space=check_free_space)
    return observe(observation["map"], geometry, RIGHT, FORWARD, RESOLUTION, observation.get("surface_evidence"),
                   require_valid_depth=require_valid_depth, check_free_space=check_free_space)


@dataclass
class PlanCache:
    key: tuple | None = None
    plans: dict[float, Detour | None] = field(default_factory=dict)
    grid_frame: tuple | None = None
    grid_geometry: Geometry | None = None
    grid: tuple | None = None

    def grid_for(self, observation, geometry):
        scanned = observation.get("scan_grid")
        if scanned is not None:
            return scanned
        projected = observation.get("projected_grid")
        if projected is not None:
            return projected
        project_scan_view = observation.get("project_scan_view")
        if project_scan_view is not None:
            return project_scan_view()
        if observation.get("grid_projection") is not None:
            return project_observation(observation, geometry)
        frame = observation["frame_id"], getattr(observation.get("surface_evidence"), "revision", None)
        if self.grid_frame != frame or self.grid_geometry is not geometry:
            self.grid = observe(observation["map"], geometry, RIGHT, FORWARD,
                                RESOLUTION, observation.get("surface_evidence"))
            self.grid_frame, self.grid_geometry = frame, geometry
        return self.grid

    def translation(self, observation, geometry, half_width, ahead, side, max_age_ms,
                    watchdog_ms=300, *, velocity_limits, allow_forward=True, allow_return=True):
        detour = self.route(observation, geometry, half_width, ahead, side, max_age_ms,
                            watchdog_ms, velocity_limits=velocity_limits, allow_forward=allow_forward,
                            allow_return=allow_return)
        return detour.command if detour is not None else None

    def route(self, observation, geometry, half_width, ahead, side, max_age_ms,
              watchdog_ms=300, *, velocity_limits=None, allow_forward=True, allow_return=True):
        frame = observation.get("frame_id")
        ground = observation.get("surface_evidence", observation.get("ground"))
        if frame is None or observation.get("map") is None or geometry is None:
            return None
        key = (frame, id(ground), id(geometry), round(ahead, 2), half_width, max_age_ms, watchdog_ms, observation.get("scan_revision"),
               allow_forward, allow_return, velocity_limits, observation.get("stop_target"),
               observation.get("body_half_width"), observation.get("closest"),
               observation.get("preferred_heading"), observation.get("allow_unknown", False),
               observation.get("preview_occluded", False), observation.get("finite_turn", False))
        if self.key != key:
            self.key = key
            self.plans.clear()
        if side not in self.plans:
            scan_grid = observation.get("scan_grid")
            self.plans[side] = _checked_translation(
                observation["map"], ground, geometry, half_width, ahead, side, max_age_ms,
                watchdog_ms, observed_grid=scan_grid, allow_forward=allow_forward, allow_return=allow_return,
                velocity_limits=velocity_limits, target=observation.get("stop_target"),
                projected_grid=self.grid_for(observation, geometry),
                body_half_width=observation.get("body_half_width"),
                closest=observation.get("closest", False), finite_turn=observation.get("finite_turn", False),
                preferred_heading=observation.get("preferred_heading"),
                allow_unknown=observation.get("allow_unknown", False),
                require_observed_endpoint=(observation.get("ground") is not None and geometry.free_space_validated
                                           and not observation.get("preview_occluded")))
        return self.plans[side]


def _route_grid(grid):
    free, occupied = grid
    return np.where(occupied, OCCUPIED, np.where(free, FREE, UNKNOWN))


def _footprint_cells(geometry, half_width):
    return tuple(math.floor(half / RESOLUTION + .5)
                 for half in (geometry.front, half_width, geometry.rear))


def route_obstacles(grid, geometry, half_width, *, allow_unknown=False):
    return _blocked_cells(_route_grid(grid), START, _footprint_cells(geometry, half_width), allow_unknown)


def observed_waypoint(free, forward, right):
    row = START[0] + round(forward / RESOLUTION)
    col = START[1] + round(right / RESOLUTION)
    return 0 <= row < free.shape[0] and 0 <= col < free.shape[1] and bool(free[row, col])


def occluded_cells(free, occupied, geometry):
    """Mark unknown cells behind the closest measured obstacle on each camera ray."""
    if not occupied.any():
        return np.zeros_like(occupied)
    origin = geometry.base_from_optical[:2, 3]
    forward, right = FORWARD - origin[0], RIGHT + origin[1]
    ranges = np.hypot(forward, right)
    angles = np.arctan2(right, forward)
    ray_count = 360
    rays = (angles + math.pi / 2) * (ray_count / math.pi)
    near = np.full(ray_count, np.inf)
    hit = occupied & (forward > 0.)
    radius = RESOLUTION / 2
    width = np.arctan2(radius, ranges[hit]) * (ray_count / math.pi)
    starts = np.maximum(0, np.floor(rays[hit] - width).astype(int))
    ends = np.minimum(ray_count, np.floor(rays[hit] + width).astype(int) + 1)
    for start, end, distance in zip(starts, ends, ranges[hit]):
        np.minimum(near[start:end], distance, out=near[start:end])
    nearest = near[np.clip(rays.astype(int), 0, ray_count - 1)]
    return (forward > 0.) & ~free & ~occupied & (ranges > nearest + RESOLUTION)


def visible_prefix(points, occluded):
    """Return the count of waypoints reachable before crossing a shadow."""
    if len(points) > 1:
        samples = np.asarray(points)
        delta = np.diff(samples, axis=0)
        # Each sufficiently short segment uses only its two endpoints in
        # the loop below. Check that identical sample set in one array; DWA
        # has many such segments in every complete braking prediction.
        if np.all(np.hypot(delta[:, 0], delta[:, 1]) < RESOLUTION / 2 * (1 - 1e-12)):
            rows = START[0] + np.rint(samples[:, 0] / RESOLUTION).astype(int)
            cols = START[1] + np.rint(samples[:, 1] / RESOLUTION).astype(int)
            valid = (rows >= 0) & (rows < SHAPE[0]) & (cols >= 0) & (cols < SHAPE[1])
            hits = np.flatnonzero(valid)
            hits = hits[occluded[rows[valid], cols[valid]]]
            return max(1, int(hits[0])) if hits.size else len(points)
    for index, (start, end) in enumerate(zip(points, points[1:]), 1):
        count = max(2, math.ceil(2 * math.dist(start, end) / RESOLUTION) + 1)
        f, r = np.linspace(start, end, count).T
        rows = START[0] + np.rint(f / RESOLUTION).astype(int)
        cols = START[1] + np.rint(r / RESOLUTION).astype(int)
        valid = (rows >= 0) & (rows < SHAPE[0]) & (cols >= 0) & (cols < SHAPE[1])
        if occluded[rows[valid], cols[valid]].any():
            return index
    return len(points)


def _transition_hits(occupied, geometry, half_width, horizon_s, velocities, padding):
    forward, right = zip(*((vx * horizon_s, -vy * horizon_s) for vx, vy in velocities))
    rear = -geometry.rear + min(0., *forward)
    front = geometry.front + max(0., *forward)
    left = -half_width + min(0., *right)
    right_edge = half_width + max(0., *right)
    half = RESOLUTION / 2 + padding
    swept = ((FORWARD + half > rear) & (FORWARD - half < front)
             & (RIGHT + half > left) & (RIGHT - half < right_edge))
    return swept & occupied


def transition_clear(grid, geometry, half_width, horizon_s, velocities, *, padding=0.):
    """Check measured obstacles in the swept rectangle of the velocity ramps."""
    return not _transition_hits(grid[1], geometry, half_width, horizon_s, velocities, padding).any()


@dataclass(frozen=True)
class ObstacleSquares:
    """Original map cells expressed in the local (forward, right) frame."""

    centers: np.ndarray
    yaw: float
    alignment_error: float = 0.


@dataclass(frozen=True)
class GridTransform:
    """An earlier grid expressed in the current forward/right coordinates."""

    forward: float = 0.
    right: float = 0.
    yaw: float = 0.
    shift_error: float = 0.
    turn_error: float = 0.

    def points(self, points):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.asarray(points) @ np.array([[c, s], [-s, c]]) + (self.forward, self.right)

    def source_points(self, points):
        """Express current-grid points in this exposure's coordinates."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (np.asarray(points) - (self.forward, self.right)) @ np.array([[c, -s], [s, c]])

    def error(self, radius):
        return self.shift_error + radius * min(2., self.turn_error)

    def at_pivot(self, pivot, *, source_pivot=None):
        """Register pivot-relative displacements using this grid's measured motion."""
        source = pivot if source_pivot is None else source_pivot
        forward, right = self.points(source) - pivot
        return replace(self, forward=forward, right=right, shift_error=self.error(math.hypot(*source)))

    def squares(self, cells):
        cells = occupied_squares(cells)
        if cells is None or not cells.centers.size:
            return None
        radius = np.linalg.norm(cells.centers, axis=1).max() + RESOLUTION / math.sqrt(2)
        return ObstacleSquares(self.points(cells.centers), cells.yaw + self.yaw,
                               cells.alignment_error + self.error(radius))



def array_revision(array):
    if array is None:
        return None
    # The depth decoder owns immutable bytes. Hash the backing allocation so
    # Python reuses its digest when the two timers inspect the same exposure.
    backing = array.base
    if isinstance(backing, np.ndarray):
        backing = backing.base
    if not (isinstance(backing, bytes) and array.flags.c_contiguous and array.nbytes == len(backing)):
        backing = array.tobytes()
    return array.shape, array.dtype.str, hash(backing)


def clearance_margin(half_width):
    """Physical clearance on each side of the adopted chassis."""
    return .10 * half_width


def occupied_squares(occupied):
    """Keep the original extent and orientation of each measured occupied cell."""
    if isinstance(occupied, ObstacleSquares) or occupied is None:
        return occupied
    rows, cols = np.nonzero(occupied)
    return ObstacleSquares(np.column_stack((FORWARD[rows, cols], RIGHT[rows, cols])), 0.)


def rectangle_clearance(poses, squares, front, rear, width, *, padding=0., cell_size=RESOLUTION):
    """Minimum Euclidean separation and first contact sample for closed rectangles.

    The chassis is expressed about its reference pose. Work in the obstacle
    axes so the same calculation handles raster cells and rotated map memory.
    Padding bounds the continuous motion between the checked samples.
    """
    if not len(poses) or squares is None or not squares.centers.size:
        return math.inf, None
    padding = np.broadcast_to(padding, (len(poses),)) + squares.alignment_error
    f, r, yaw = np.asarray(poses).T
    length, shift = (front + rear) / 2, (front - rear) / 2
    f, r = f + shift * np.cos(yaw), r + shift * np.sin(yaw)
    c, s = math.cos(squares.yaw), math.sin(squares.yaw)
    ox, oy = squares.centers.T
    ox, oy = c * ox + s * oy, -s * ox + c * oy
    x, y = c * f + s * r, -s * f + c * r
    c, s = np.cos(yaw - squares.yaw), np.sin(yaw - squares.yaw)
    half = cell_size / 2
    # Any point in the first body paired with a cell centre gives an upper
    # bound on the minimum distance. Discard only cells whose bounding-box
    # lower bound exceeds both that distance and the contact padding.
    if len(ox) > 32:
        dx, dy = ox - x[0], oy - y[0]
        u = np.maximum(abs(c[0]*dx + s[0]*dy) - length, 0.)
        v = np.maximum(abs(-s[0]*dx + c[0]*dy) - width, 0.)
        cutoff = max(float(np.hypot(u, v).min()) - padding[0], 0.) + padding.max() + 1e-10
        ex, ey = length*abs(c) + width*abs(s) + half, length*abs(s) + width*abs(c) + half
        gap_x = np.maximum(0., np.maximum((x-ex).min() - ox, ox - (x+ex).max()))
        gap_y = np.maximum(0., np.maximum((y-ey).min() - oy, oy - (y+ey).max()))
        near = gap_x*gap_x + gap_y*gap_y <= cutoff*cutoff
        ox, oy = ox[near], oy[near]
    minimum = math.inf
    batch = max(1, 32768 // len(ox))
    start, end = 0, 1
    while start < len(f):
        a, b = c[start:end, None], s[start:end, None]
        dx, dy = ox - x[start:end, None], oy - y[start:end, None]
        if np.all(b == 0.):
            distance = np.hypot(np.maximum(abs(dx) - length - half, 0.),
                                np.maximum(abs(dy) - width - half, 0.))
        else:
            u, v = a * dx + b * dy, -b * dx + a * dy
            cell_extent = half * (abs(a) + abs(b))
            # Four separating axes also detect crossing edges with no interior vertex.
            overlap = ((abs(dx) <= length * abs(a) + width * abs(b) + half)
                       & (abs(dy) <= length * abs(b) + width * abs(a) + half)
                       & (abs(u) <= length + cell_extent) & (abs(v) <= width + cell_extent))
            # For disjoint polygons the closest pair includes a vertex. Check
            # both vertex-to-box directions (including corner-to-corner gaps).
            distance2 = np.full(dx.shape, np.inf)
            for i, j in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                du = np.maximum(abs(u + half * (i * a + j * b)) - length, 0.)
                dv = np.maximum(abs(v + half * (-i * b + j * a)) - width, 0.)
                px = np.maximum(abs(dx - i * length * a + j * width * b) - half, 0.)
                py = np.maximum(abs(dy - i * length * b - j * width * a) - half, 0.)
                distance2 = np.minimum(distance2, np.minimum(du*du + dv*dv, px*px + py*py))
            distance = np.sqrt(np.where(overlap, 0., distance2))
        nearest = distance.min(axis=1) - padding[start:end]
        hits = np.flatnonzero(nearest <= 1e-10)
        if hits.size:
            return 0., start + int(hits[0])
        minimum = min(minimum, float(nearest.min()))
        start, end = end, min(len(f), end + batch)
    return minimum, None


_PREPARED_PAIR_BUDGET = 32768
_CONTACT_EPS = 1e-10


class ClearanceSurvey:
    """The boundary of positively supported cells in one registered exposure."""
    def __init__(self, observed, view):
        self.observed, self.view = observed, view

    def covers_bounds(self, bounds, preferred):
        """Fast sufficient positive support test for the whole stopped sweep plus its soft radius."""
        if self.view is None or self.observed is None:
            return False
        (f0, r0), (f1, r1) = bounds
        corners = self.view.source_points(((f0,r0),(f0,r1),(f1,r0),(f1,r1)))
        radius = np.linalg.norm(corners,axis=1).max() + preferred + RESOLUTION
        pad = preferred + self.view.error(radius)
        lo = np.floor((corners.min(axis=0)-pad)/RESOLUTION).astype(int) + START
        hi = np.ceil((corners.max(axis=0)+pad)/RESOLUTION).astype(int) + START
        return ((lo >= 0).all() and (hi < self.observed.shape).all()
                and self.observed[lo[0]:hi[0]+1, lo[1]:hi[1]+1].all())

    def unsupported_centers(self, endpoints):
        """True if every possible center between the endpoints lies in unknown grid cells."""
        if self.view is None or self.observed is None:
            return True
        cells = np.rint(self.view.source_points(endpoints) / RESOLUTION).astype(int) + START
        lo = np.maximum(0, cells.min(axis=0))
        hi = np.minimum(self.observed.shape, cells.max(axis=0) + 1)
        return not self.observed[lo[0]:max(lo[0], hi[0]), lo[1]:max(lo[1], hi[1])].any()

    @cached_property
    def edges(self):
        observed, view = self.observed, self.view
        if view is None or observed is None or not observed.any():
            return None
        # A convex footprint centered in observed space reaches an unknown
        # component at its boundary first. Include an outside row on all four edges.
        known = np.pad(observed, 1)
        adjacent = np.pad(known, 1)
        rows, cols = known.shape
        boundary = ~known & np.logical_or.reduce([adjacent[r:r+rows, c:c+cols]
                                                   for r in range(3) for c in range(3)])
        centers = (np.argwhere(boundary) - (np.asarray(START)+1)) * RESOLUTION
        return PreparedObstacleLayers(view.squares(ObstacleSquares(centers, 0.)), ())

    def row_clearance(self, poses, front, rear, width, padding, preferred, directional=None):
        if self.edges is None:
            return np.zeros(len(poses))
        axis = np.column_stack((np.cos(poses[:, 2]), np.sin(poses[:, 2])))
        xy = poses[:, :2] + (front-rear)/2 * axis
        index = np.rint(self.view.source_points(xy)/RESOLUTION).astype(int) + START
        inside = ((index >= 0) & (index < self.observed.shape)).all(axis=1)
        inside[inside] &= self.observed[tuple(index[inside].T)]
        gaps = np.zeros(len(poses))
        if inside.any():
            pad = np.broadcast_to(padding, inside.shape)[inside]
            extents = tuple(item[inside] for item in directional) if directional is not None else None
            gaps[inside] = self.edges.row_clearance(poses[inside], front, rear, width, pad, preferred, extents)
        return gaps


class PreparedObstacleLayers:
    """Packed original squares from one registered DWA scene."""

    def __init__(self, occupied, remembered):
        self.layers = tuple((square, reason)
                            for evidence, reason in ((occupied, "footprint_collision"),
                                                     (remembered, "remembered_obstacle"))
                            for layer in (evidence if isinstance(evidence, tuple) else (evidence,))
                            if (square := occupied_squares(layer)) is not None
                            and len(square.centers))
        self._first_pose = None
        if not self.layers:
            return
        self.yaws = np.asarray([square.yaw for square, _ in self.layers])
        self.cos_yaws = np.asarray([math.cos(yaw) for yaw in self.yaws])
        self.sin_yaws = np.asarray([math.sin(yaw) for yaw in self.yaws])
        self.counts = [len(square.centers) for square, _ in self.layers]
        ids = self.layer_index = np.repeat(np.arange(len(self.counts)), self.counts)
        sx, sy = np.concatenate([square.centers for square, _ in self.layers]).T
        self.grid_f, self.grid_r = sx, sy
        self.ox = self.cos_yaws[ids] * sx + self.sin_yaws[ids] * sy
        self.oy = -self.sin_yaws[ids] * sx + self.cos_yaws[ids] * sy
        self.error = np.asarray([square.alignment_error for square, _ in self.layers])
        self.native_shapes = (np.isfinite(self.error).all() and np.isfinite(sx).all() and np.isfinite(sy).all()
                              and all(square.centers.dtype == np.float64 for square, _ in self.layers))

    def row_clearance(self, poses, front, rear, width, padding, preferred, directional=None):
        """Minimum certificate at EACH pose, including different nearest cells at later rows."""
        f, r, yaw = np.asarray(poses, dtype=float).T
        length, shift = (front + rear) / 2, (front - rear) / 2
        f, r = f + shift*np.cos(yaw), r + shift*np.sin(yaw)
        padding = np.broadcast_to(padding, f.shape)
        result = np.full(len(f), preferred, dtype=float)
        for square, _ in self.layers:
            c, s = math.cos(square.yaw), math.sin(square.yaw)
            cell = RESOLUTION / 2 * (abs(c) + abs(s)) + square.alignment_error
            radius = math.hypot(length, width) + cell + preferred + padding.max()
            ox, oy = square.centers.T
            keep = ((ox >= f.min()-radius) & (ox <= f.max()+radius)
                    & (oy >= r.min()-radius) & (oy <= r.max()+radius))
            indices = np.flatnonzero(keep)
            for start in range(0, len(indices), 256):
                cols = indices[start:start+256]
                batch = max(1, _PREPARED_PAIR_BUDGET // len(cols))
                for i in range(0, len(f), batch):
                    rows = slice(i, i+batch)
                    df, dr = ox[cols]-f[rows, None], oy[cols]-r[rows, None]
                    dx, dy = c*df+s*dr, -s*df+c*dr
                    a = np.broadcast_to(np.cos(yaw[rows]-square.yaw)[:, None], df.shape).ravel()
                    b = np.broadcast_to(np.sin(yaw[rows]-square.yaw)[:, None], df.shape).ravel()
                    gap = self.point_distances(dx.ravel(), dy.ravel(), a, b, b == 0., length,
                                               RESOLUTION/2, width).reshape(df.shape)
                    gap -= padding[rows, None] + square.alignment_error
                    if directional is not None:
                        ef, er = directional
                        axis_gap = np.hypot(np.maximum(0., abs(df)-ef[rows, None]-cell),
                                            np.maximum(0., abs(dr)-er[rows, None]-cell))
                        np.maximum(gap, axis_gap, out=gap)
                    result[rows] = np.minimum(result[rows], gap.min(axis=1))
        return result

    def flank_imbalance(self, centers, tangents, yaw, length, width):
        """Intersect registered squares with the same cross-section through each body center."""
        normal = np.column_stack((-tangents[:, 1], tangents[:, 0]))
        axis = np.column_stack((np.cos(yaw), np.sin(yaw)))
        body = length * abs((axis*normal).sum(axis=1)) + width * abs((axis*tangents).sum(axis=1))
        left = np.full(len(body), np.inf)
        right = left.copy()
        for square, _ in self.layers:
            c, s = math.cos(square.yaw), math.sin(square.yaw)
            # Clip a line in its own normal coordinate to both slabs of each source square.
            for start in range(0, len(square.centers), max(1, _PREPARED_PAIR_BUDGET // len(body))):
                points = square.centers[start:start+max(1, _PREPARED_PAIR_BUDGET // len(body))]
                df, dr = points[:, 0]-centers[:, 0, None], points[:, 1]-centers[:, 1, None]
                lo, hi = np.full(df.shape, -np.inf), np.full(df.shape, np.inf)
                for x, y in ((c, s), (-s, c)):
                    delta = x*df+y*dr
                    direction = (normal[:, 0]*x+normal[:, 1]*y)[:, None]
                    parallel = abs(direction) < 1e-12
                    half = RESOLUTION/2
                    den = np.where(parallel, 1., direction)
                    a, b = (delta-half)/den, (delta+half)/den
                    lo = np.maximum(lo, np.where(parallel, -np.inf, np.minimum(a,b)))
                    hi = np.minimum(hi, np.where(parallel, np.where(abs(delta)<=half, np.inf, -np.inf), np.maximum(a,b)))
                valid = lo <= hi
                left = np.minimum(left, np.where(valid & (hi < 0.), -hi-square.alignment_error, np.inf).min(axis=1))
                right = np.minimum(right, np.where(valid & (lo > 0.), lo-square.alignment_error, np.inf).min(axis=1))
        paired = np.isfinite(left + right)
        result = np.zeros(len(body))
        result[paired] = np.minimum(1., ((left[paired]-right[paired]) /
                                    np.maximum(RESOLUTION, left[paired]+right[paired]-2*body[paired]))**2)
        return result

    def axis_clearance(self, f, r, extent_f, extent_r, first_hit):
        """Prove separation using grid-axis bounds, including each source's cell size and registration."""
        cell = ((abs(self.cos_yaws) + abs(self.sin_yaws)) * (RESOLUTION / 2) + self.error)[self.layer_index]
        df = abs(f[first_hit] - self.grid_f) - extent_f[first_hit] - cell
        dr = abs(r[first_hit] - self.grid_r) - extent_r[first_hit] - cell
        if np.any((df <= _CONTACT_EPS) & (dr <= _CONTACT_EPS)):
            return 0.
        # The initial separation bounds how many cells need a full time series.
        minimum = np.hypot(df.clip(0.), dr.clip(0.)).min()
        df = np.maximum((f-extent_f).min()-self.grid_f, self.grid_f-(f+extent_f).max()) - cell
        dr = np.maximum((r-extent_r).min()-self.grid_r, self.grid_r-(r+extent_r).max()) - cell
        nearby = np.flatnonzero((df <= minimum) & (dr <= minimum))
        batch = max(1, _PREPARED_PAIR_BUDGET // len(f))
        for start in range(0, len(nearby), batch):
            indices = nearby[start:start+batch]
            df = abs(f[:, None] - self.grid_f[indices]) - extent_f[:, None] - cell[indices]
            dr = abs(r[:, None] - self.grid_r[indices]) - extent_r[:, None] - cell[indices]
            minimum = min(minimum, np.hypot(df.clip(0.), dr.clip(0.)).min())
            if minimum <= _CONTACT_EPS:
                break
        return float(minimum)

    def clearance(self, poses, f, r, yaw, front, rear, width, padding):
        if not self.layers:
            return math.inf, None, None
        # The scalar evaluator chooses its aligned-distance formula per block.
        # Splitting a layer only changes that choice if the trace contains both
        # aligned and rotated samples relative to that particular layer.
        large = np.asarray(self.counts) * (len(f) - 1) > _PREPARED_PAIR_BUDGET
        split_mixed = False
        if large.any():
            aligned = np.sin(yaw[1:, None] - self.yaws[large]) == 0.
            split_mixed = (aligned.any(axis=0) & ~aligned.all(axis=0)).any()
        if not self.native_shapes or split_mixed:
            clearance, first_hit, cause = math.inf, None, None
            for squares, reason in self.layers:
                distance, hit = rectangle_clearance(
                    poses, squares, front, rear, width, padding=padding)
                clearance = min(clearance, distance)
                if hit is not None and (first_hit is None or hit < first_hit):
                    first_hit, cause = hit, reason
            return clearance, first_hit, cause

        x = self.cos_yaws * f[:, None] + self.sin_yaws * r[:, None]
        y = -self.sin_yaws * f[:, None] + self.cos_yaws * r[:, None]
        delta = yaw[:, None] - self.yaws
        c, s = np.cos(delta), np.sin(delta)
        length, half = (front + rear) / 2, RESOLUTION / 2
        ids = self.layer_index
        padding = np.broadcast_to(padding, (len(f),))
        cell_error = self.error[ids]
        cell_pad = padding.max() + cell_error
        # Include the actual broadcast operands so cache reuse preserves
        # even a numerical kernel's last-bit differences across trace shapes.
        key = (pack("!7d", f[0], r[0], yaw[0], front, rear, width, half),
               x[0].tobytes(), y[0].tobytes(), c[0].tobytes(), s[0].tobytes())
        initial = self._first_pose
        if initial is None or initial[0] != key:
            unpadded = self.point_distances(
                self.ox-x[0, ids], self.oy-y[0, ids], c[0, ids], s[0, ids],
                s[0, ids] == 0., length, half, width)
            initial = self._first_pose = (key, unpadded)
        first = initial[1] - (padding[0] + cell_error)
        hits = np.flatnonzero(first <= _CONTACT_EPS)
        if hits.size:
            return 0., 0, self.layers[ids[hits[0]]][1]
        minimum = float(first.min())
        if len(f) == 1:
            return minimum, None, None

        # The expanded rectangle in each source's axes bounds all true separations.
        # The exact first sample gives an upper bound for the whole trace.
        ex = length*abs(c) + width*abs(s) + half
        ey = length*abs(s) + width*abs(c) + half
        gx = np.maximum(0., np.maximum((x-ex).min(axis=0)[ids] - self.ox,
                                       self.ox - (x+ex).max(axis=0)[ids]))
        gy = np.maximum(0., np.maximum((y-ey).min(axis=0)[ids] - self.oy,
                                       self.oy - (y+ey).max(axis=0)[ids]))
        gap = np.hypot(gx, gy)
        keep = np.flatnonzero(gap <= max(minimum, _CONTACT_EPS) + cell_pad + _CONTACT_EPS)
        axis_aligned_tail = np.all(s[1:] == 0., axis=0)
        # Distance from one real cell vertex at the terminal pose to the body
        # bounds the full-trace minimum from above. Use it only for pruning;
        # only the original full evaluator can report a distance or a contact.
        upper_bound = minimum
        if keep.size:
            source = ids[keep]
            dx = self.ox[keep] - x[-1, source]
            dy = self.oy[keep] - y[-1, source]
            a, b = c[-1, source], s[-1, source]
            u, v = a * dx + b * dy, -b * dx + a * dy
            i, j = -np.copysign(1., dx), -np.copysign(1., dy)
            du = np.maximum(abs(u + half * (i*a + j*b)) - length, 0.)
            dv = np.maximum(abs(v + half * (-i*b + j*a)) - width, 0.)
            witness = np.sqrt(du*du + dv*dv)
            aligned = axis_aligned_tail[source]
            if aligned.any():
                witness[aligned] = np.hypot(np.maximum(abs(dx[aligned]) - length - half, 0.),
                                             np.maximum(abs(dy[aligned]) - width - half, 0.))
            upper = witness - (padding[-1] + cell_error[keep])
            upper_bound = min(minimum, float(upper.min()) + _CONTACT_EPS)
            keep = keep[gap[keep] <= max(upper_bound, _CONTACT_EPS) + cell_pad[keep] + _CONTACT_EPS]
        first_hit, hit_layer = len(f), len(self.layers)
        batch = max(1, _PREPARED_PAIR_BUDGET // (len(f) - 1))
        for start in range(0, len(keep), batch):
            cell = keep[start:start+batch]
            layer = ids[cell]
            # A contact at first_hit still needs to check earlier layers for a tie.
            stop = min(len(f), first_hit + 1)
            dx = self.ox[cell] - x[1:stop, layer]
            dy = self.oy[cell] - y[1:stop, layer]
            gap_x = np.maximum(abs(dx) - ex[1:stop, layer], 0.)
            gap_y = np.maximum(abs(dy) - ey[1:stop, layer], 0.)
            limit = max(min(minimum, upper_bound), _CONTACT_EPS) + cell_pad[cell] + _CONTACT_EPS
            row, col = np.nonzero(gap_x*gap_x + gap_y*gap_y <= limit*limit)
            if not row.size:
                continue
            source = layer[col]
            time_index = row + 1
            distance = self.point_distances(dx[row, col], dy[row, col],
                                            c[time_index, source], s[time_index, source],
                                            axis_aligned_tail[source], length, half, width) - (padding[time_index] + cell_error[cell[col]])
            minimum = min(minimum, float(distance.min()))
            hits = np.flatnonzero(distance <= _CONTACT_EPS)
            if hits.size:
                i = hits[0]  # Pose-major and source-major order within each slab.
                if (time_index[i], source[i]) < (first_hit, hit_layer):
                    first_hit, hit_layer = int(time_index[i]), int(source[i])
                minimum = 0.
        return (minimum, None, None) if first_hit == len(f) else (0., first_hit, self.layers[hit_layer][1])

    @staticmethod
    def point_distances(dx, dy, a, b, aligned, length, half, width):
        result = np.empty_like(dx)
        if aligned.any():
            result[aligned] = np.hypot(np.maximum(abs(dx[aligned]) - length - half, 0.),
                                       np.maximum(abs(dy[aligned]) - width - half, 0.))
        if aligned.all():
            return result
        rotate = ~aligned
        dx, dy, a, b = dx[rotate], dy[rotate], a[rotate], b[rotate]
        u, v = a * dx + b * dy, -b * dx + a * dy
        cell_extent = half * (abs(a) + abs(b))
        overlap = ((abs(dx) <= length * abs(a) + width * abs(b) + half)
                   & (abs(dy) <= length * abs(b) + width * abs(a) + half)
                   & (abs(u) <= length + cell_extent) & (abs(v) <= width + cell_extent))
        distance2 = np.full(dx.shape, np.inf)
        for i, j in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            du = np.maximum(abs(u + half * (i * a + j * b)) - length, 0.)
            dv = np.maximum(abs(v + half * (-i * b + j * a)) - width, 0.)
            px = np.maximum(abs(dx - i * length * a + j * width * b) - half, 0.)
            py = np.maximum(abs(dy - i * length * b - j * width * a) - half, 0.)
            distance2 = np.minimum(distance2, np.minimum(du*du + dv*dv, px*px + py*py))
        result[rotate] = np.sqrt(np.where(overlap, 0., distance2))
        return result


def _square_sweep_hits(squares, lower, upper, radius):
    # The pose yaw maps the map axes to forward/right. Both boxes are
    # closed, so tangency counts as contact.
    c, s = math.cos(squares.yaw), math.sin(squares.yaw)
    axes = np.array(((c, s), (s, -c)))
    lo, hi = np.array(lower), np.array(upper)
    half = RESOLUTION / 2
    center, extent = (lo + hi) / 2, (hi - lo) / 2
    square_extent = half * np.abs(axes).sum(axis=1)
    gaps = np.maximum(np.abs(squares.centers - center) - extent - square_extent, 0.)
    candidates = squares.centers[(gaps**2).sum(axis=1) <= radius**2]
    result = np.zeros(SHAPE, dtype=bool)
    if not candidates.size:
        return result

    delta = candidates - center
    # Four separating axes detect overlap even when no vertex is contained.
    overlap = ((np.abs(delta) <= extent + square_extent).all(axis=1)
               & (np.abs(delta @ axes) <= extent @ np.abs(axes) + half).all(axis=1))
    offsets = np.array(((-1., -1.), (-1., 1.), (1., -1.), (1., 1.)))
    vertices = candidates[:, None, :] + (half * offsets) @ axes
    to_rect = np.maximum(0., np.maximum(lo - vertices, vertices - hi))
    corners = center + extent * offsets
    to_square = np.maximum(0., np.abs((corners - candidates[:, None, :]) @ axes) - half)
    distance2 = np.minimum((to_rect**2).sum(axis=2).min(axis=1),
                           (to_square**2).sum(axis=2).min(axis=1))
    # Only project the cells that actually intersect the sweep. The mask is
    # used for diagnostics and choosing a direction, not to decide contact.
    rows, cols = (candidates[overlap | (distance2 <= radius**2)] / RESOLUTION + START).T
    for r in (np.floor(rows), np.ceil(rows)):
        for k in (np.floor(cols), np.ceil(cols)):
            valid = (r >= 0) & (r < SHAPE[0]) & (k >= 0) & (k < SHAPE[1])
            result[r[valid].astype(int), k[valid].astype(int)] = True
    return result


def _sweep_circle(geometry, half_width):
    x, y = geometry.pivot
    radius = math.hypot(max(abs(geometry.front - x), abs(geometry.rear + x)), half_width + abs(y))
    return x, radius + clearance_margin(half_width)


def motion_sweep_bounds(geometry, half_width, horizon, velocities, *, padding=0., directional=False):
    """Center bounds and radius of the conservative chassis motion envelope."""
    center, radius = _sweep_circle(geometry, half_width)
    # Independently ramped components can reach any center in these bounds.
    # Account for bending of the center's path while turning and translating.
    forward, right = zip(*((vx * horizon, -vy * horizon) for vx, vy, _ in velocities))
    turn = max(abs(yaw) for _, _, yaw in velocities) * horizon
    f_max, r_max = max(map(abs, forward)), max(map(abs, right))
    bend_f = bend_r = 0.
    radius += padding
    if geometry.tracking_residual is not None:
        linear, angular = geometry.tracking_residual.bounds(velocities)
        # The complete stationary circle already contains every body heading.
        radius += linear + math.hypot(f_max, r_max) * min(2., angular)
    if directional and turn <= math.pi / 2:
        # A rotation by at most 90 degrees can only shrink the component
        # along each original axis. Bound the cross-axis travel separately.
        bend_f, bend_r = r_max * turn / 2, f_max * turn / 2
    else:
        radius += math.hypot(f_max, r_max) * min(2., turn / 2)
    lateral = geometry.pivot[1]
    lower = center + min(0., *forward) - bend_f, lateral + min(0., *right) - bend_r
    upper = center + max(0., *forward) + bend_f, lateral + max(0., *right) + bend_r
    return lower, upper, radius


def motion_limits_rejection(geometry, half_width, horizon, velocities, *, room=math.inf,
                            bounded=False, room_horizon=None, bounds_horizon=None, padding=0.):
    """Shared travel-room and supported-map limits for a checked motion."""
    if max(math.hypot(v[0], v[1]) for v in velocities) * max(horizon, room_horizon or 0.) > room:
        return "insufficient_room"
    if bounded:
        lower, upper, radius = motion_sweep_bounds(
            geometry, half_width, max(horizon, bounds_horizon or 0.), velocities, padding=padding)
        half_cell = RESOLUTION / 2
        if (lower[0] - radius < FORWARD[0, 0] - half_cell
                or upper[0] + radius > FORWARD[-1, 0] + half_cell
                or lower[1] - radius < RIGHT[0, 0] - half_cell
                or upper[1] + radius > RIGHT[0, -1] + half_cell):
            return "outside_grid"
    return None


def motion_sweep_hits(occupied, geometry, half_width, horizon, velocities, *, padding=0., directional=False):
    """Sweep a circle centered on the chassis through its possible translations."""
    lower, upper, radius = motion_sweep_bounds(
        geometry, half_width, horizon, velocities, padding=padding, directional=directional)
    if isinstance(occupied, ObstacleSquares):
        return _square_sweep_hits(occupied, lower, upper, radius)

    rows, cols = np.nonzero(occupied)
    f, r = FORWARD[rows, cols], RIGHT[rows, cols]
    half_cell = RESOLUTION / 2
    df = np.maximum(0., np.maximum(lower[0] - f, f - upper[0]) - half_cell)
    dr = np.maximum(0., np.maximum(lower[1] - r, r - upper[1]) - half_cell)
    hits = df**2 + dr**2 <= radius**2
    result = np.zeros_like(occupied)
    result[rows[hits], cols[hits]] = True
    return result


def motion_sweep_clear(grid, geometry, half_width, horizon, velocities):
    return not motion_sweep_hits(grid[1], geometry, half_width, horizon, velocities).any()


def _segment_obstacle_cells(occupied, geometry, half_width, angle, length, *, heading_tolerance=0.,
                            origin=(0., 0.)):
    rows, cols = np.nonzero(occupied)
    cos, sin = math.cos(angle), math.sin(angle)
    f, r = FORWARD[rows, cols] - origin[0], RIGHT[rows, cols] - origin[1]
    forward, right = f * cos + r * sin, -f * sin + r * cos
    cell = RESOLUTION / math.sqrt(2)
    if heading_tolerance:
        # Rotating a cell through the settling tolerance moves it by at most
        # this chord. A fresh grid can also round it into the next cell.
        cell += 2 * np.hypot(f, r) * math.sin(heading_tolerance / 2) + RESOLUTION
    hits = ((forward >= -geometry.rear - cell) & (forward <= length + geometry.front + cell)
            & (abs(right) <= half_width + cell))
    return rows[hits], cols[hits]


def segment_obstacle_forwards(occupied, geometry, half_width, angle, length, *, heading_tolerance=0.):
    """Chassis-forward coordinates of occupied cells touched along the segment."""
    return FORWARD[_segment_obstacle_cells(occupied, geometry, half_width, angle, length,
                                          heading_tolerance=heading_tolerance)]


def segment_clear(occupied, geometry, half_width, angle, length, *, heading_tolerance=0.):
    return not segment_obstacle_forwards(occupied, geometry, half_width, angle, length,
                                         heading_tolerance=heading_tolerance).size


def _measured_passage_cost(occupied, half_width):
    cols = np.arange(occupied.shape[1])
    left = np.maximum.accumulate(np.where(occupied, cols, -1), axis=1)
    right = np.minimum.accumulate(np.where(occupied, cols, len(cols))[:, ::-1], axis=1)[:, ::-1]
    opening = ((left >= 0) & (right < len(cols))
               & ((right - left - 1) * RESOLUTION >= 2 * half_width - 1e-9))
    midline_error = abs(cols - (left + right) / 2) * RESOLUTION
    residual = (right-left-1)*RESOLUTION/2 - half_width
    # A tight measured slot rewards its midpoint without adding a hard clearance threshold.
    scale = np.clip(residual, RESOLUTION, half_width)
    return opening, np.where(opening, 8. * np.square(midline_error / scale), 0.)


def _connected_occupancy(occupied, seeds):
    """Original eight-connected cells meeting one or more surveyed seeds."""
    remaining = set(zip(*np.nonzero(occupied)))
    component = list(seeds)
    remaining.difference_update(component)
    for row, col in component:
        for dr, dc in STEPS:
            neighbor = row + dr, col + dc
            if neighbor in remaining:
                remaining.remove(neighbor)
                component.append(neighbor)
    return component


def _detour_shape_cost(cost, free, occupied, blockers, geometry, half_width, body_half_width, start, target, allow_lateral):
    """Weight the measured corridor midpoint or the tangents of a compact blocker."""
    opening, midline_cost = _measured_passage_cost(occupied, half_width)
    cost = np.where(opening, midline_cost, cost)
    if not len(blockers[0]):
        return cost, None, None
    body_midpoint = (geometry.front - geometry.rear) / 2
    nearest = np.hypot(FORWARD[blockers] - body_midpoint, RIGHT[blockers]).argmin()
    seed = tuple(int(axis[nearest]) for axis in blockers)
    component = _connected_occupancy(occupied, [seed])
    low, high = np.min(component, axis=0), np.max(component, axis=0)
    if (low == 0).any() or (high == np.array(occupied.shape) - 1).any():
        return cost, None, None
    span = (high - low + 1) * RESOLUTION
    body_width = 2 * body_half_width
    if max(span) > 3 * body_width:
        return cost, None, None
    # A jamb clipped by the camera can look like a compact box. Keep the
    # measured opening unless a chassis-wide strip is also visible outside it.
    blocker_row, blocker_col = seed
    cols = np.arange(occupied.shape[1])
    if (opening[blocker_row] & (abs(cols - blocker_col) * RESOLUTION <= 3 * half_width)).any():
        outer = free[blocker_row] & ~opening[blocker_row] & ~occupied[blocker_row]
        width = math.ceil(2 * half_width / RESOLUTION)
        left = outer[max(0, low[1] - width):low[1]]
        right = outer[high[1] + 1:high[1] + 1 + width]
        if not any(strip.size == width and strip.all() for strip in (left, right)):
            return cost, None, None
    center = ((low + high) / 2 - START) * RESOLUTION
    forward, lateral = center[0] - body_midpoint, center[1]
    distance = math.hypot(forward, lateral)
    # Bias the compact-blocker tangents outward by 2.25 chassis widths.
    radius = math.hypot(*span) / 2 + 4.5 * body_half_width
    if distance <= radius + RESOLUTION:
        # A tangent within one grid cell of the start can force a sharp turn.
        radius -= 1.5 * body_half_width
    if distance <= radius:
        return cost, None, None
    bearing = math.atan2(lateral, forward)
    offset = math.asin(radius / distance)
    tangents = [angle for angle in (bearing - offset, bearing + offset) if abs(angle) <= math.pi / 2]
    if not tangents:
        return cost, None, None
    f = FORWARD - FORWARD[start]
    r = RIGHT - RIGHT[start]
    travel = np.hypot(f, r)
    heading = np.arctan2(r, f)
    error = np.minimum.reduce([np.square(heading - angle) for angle in tangents])
    entry_length = max(.45, geometry.front + geometry.rear)
    if allow_lateral and geometry.camera_approx:
        # Keep the tangent influential during the approach in the camera frame.
        entry_length = max(entry_length, 2 * (forward - span[0] / 2 - radius))
    weight = np.clip((entry_length + RESOLUTION - travel) / RESOLUTION, 0., 1.)
    cost = np.where(opening, cost, (1. - weight) * cost + weight * 8. * error)

    to_target = np.asarray(target) - center
    target_range = math.hypot(*to_target)
    if target_range <= radius:
        return cost, None, None
    # Use the obstacle-to-target axis so rotating the camera does not move
    # the point at which the chassis has passed the measured obstacle.
    direction = to_target / target_range
    normal = np.array((-direction[1], direction[0]))
    forward, right = FORWARD - center[0], RIGHT - center[1]
    along = forward * direction[0] + right * direction[1]
    across = abs(forward * normal[0] + right * normal[1])
    rear_clear = abs(direction) @ (span / 2) + math.hypot(geometry.rear, half_width)
    slope = radius / math.sqrt(target_range**2 - radius**2)
    lane_min = abs(normal) @ (span / 2) + half_width + RESOLUTION
    passing_offset = np.clip((target_range - rear_clear) * slope + 2 * RESOLUTION, lane_min, radius)
    blend = np.clip((along - rear_clear) / half_width, 0., 1.)
    tangent_offset = (target_range - along) * slope
    desired = passing_offset + blend * (tangent_offset - passing_offset)
    exit_error = abs(across - desired)
    cost = np.where((along >= 0.) & (along <= target_range) & ~opening,
                    8. * np.square(exit_error / half_width), cost)
    exit_region = (along >= rear_clear) & (along <= target_range) & ~opening
    exit_point = center + rear_clear * direction - geometry.pivot
    exit_line = tuple(exit_point - normal), tuple(exit_point + normal)
    return cost, exit_region & (exit_error <= RESOLUTION), exit_line


def _route_splice_clear(points, heading, geometry, squares, half_width, margin, allow_lateral):
    """Check straight chords and their heading changes about the drive pivot."""
    if not squares.centers.size:
        return True
    pivot_f, pivot_r = geometry.pivot
    front, rear = geometry.front + margin, geometry.rear + margin
    corner_radius = math.hypot(max(abs(front - pivot_f), abs(rear + pivot_f)),
                               half_width + abs(pivot_r))
    spacing = RESOLUTION / 10
    poses, padding = [], []
    for start, end in zip(points, points[1:]):
        df, dr = end - start
        if not allow_lateral:
            turn = math.remainder(math.atan2(dr, df) - heading, math.tau)
            corner_travel = corner_radius * abs(turn)
            steps = max(1, math.ceil(corner_travel / spacing))
            poses.extend((*start, yaw) for yaw in np.linspace(heading, heading + turn, steps + 1))
            padding.extend([corner_travel / (2 * steps)] * (steps + 1))
            heading += turn
        distance = math.hypot(df, dr)
        steps = max(1, math.ceil(distance / spacing))
        poses.extend((*point, heading) for point in np.linspace(start, end, steps + 1))
        padding.extend([distance / (2 * steps)] * (steps + 1))

    # Each chord/turn includes both endpoints, each padded for half its own
    # sample interval. Rotate the footprint origin around the displaced pivot.
    f, r, yaw = np.asarray(poses).T
    c, s = np.cos(yaw), np.sin(yaw)
    reference = np.column_stack((f + pivot_f * (1 - c) + pivot_r * s,
                                 r + pivot_r * (1 - c) - pivot_f * s, yaw))
    _, hit = rectangle_clearance(reference, squares, front, rear, half_width, padding=padding)
    return hit is None


def _round_grid_route(points, allowed, geometry, occupied, half_width, *, margin=0., allow_lateral=False):
    """Compress straight runs and round only physically clear splices."""
    points = np.asarray(points, dtype=float)
    steps = np.diff(points, axis=0)
    points = points[np.r_[True, np.linalg.norm(steps, axis=1) > 1e-8]]
    if len(points) <= 2:
        return tuple(map(tuple, points))
    steps = np.diff(points, axis=0)
    directions = steps / np.linalg.norm(steps, axis=1)[:, None]
    corners = np.linalg.norm(np.diff(directions, axis=0), axis=1) > 1e-6
    vertices = points[np.r_[True, corners, True]]
    if len(vertices) <= 3:
        return tuple(map(tuple, vertices))
    # Do not shift the first waypoint chosen by the tangent or passage cost.
    rounded = list(map(tuple, vertices[:2]))
    t = np.linspace(0., 1., 12)[:, None]
    squares = occupied_squares(occupied)
    for a, b, c in zip(vertices[1:], vertices[2:], vertices[3:]):
        incoming, outgoing = b - a, c - b
        before, after = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        start = b - incoming * min(.45, .20 / before)
        end = b + outgoing * min(.45, .20 / after)
        arc = (1. - t) ** 2 * start + 2. * t * (1. - t) * b + t ** 2 * end
        cells = np.rint((arc + geometry.pivot) / RESOLUTION).astype(int) + START
        rows, cols = cells.T
        inside = (rows >= 0) & (rows < allowed.shape[0]) & (cols >= 0) & (cols < allowed.shape[1])
        if (inside.all() and allowed[rows, cols].all()
                and allowed[rows[:-1], cols[1:]].all() and allowed[rows[1:], cols[:-1]].all()):
            df, dr = np.subtract(rounded[-1], rounded[-2])
            heading = 0. if allow_lateral else math.atan2(dr, df)
            splice = np.vstack((rounded[-1], arc, c))
            if _route_splice_clear(splice, heading, geometry, squares, half_width, margin, allow_lateral):
                rounded.extend(map(tuple, arc))
                continue
        rounded.append(tuple(b))
    return (*rounded, tuple(vertices[-1]))


def route_side_offset(forward, right, constraint):
    """Signed distance from an oriented goal axis in the current route coordinates."""
    f, r, df, dr, side = constraint
    return side * (df * (right-r) - dr * (forward-f)) / math.hypot(df, dr)


def on_route_side(points, constraint, *, require_entry=True):
    if constraint is None:
        return True
    f, r = np.asarray(points).T
    offset = route_side_offset(f, r, constraint)
    tolerance = RESOLUTION / 2
    if offset[0] < -tolerance:
        # A deliberate crossing may begin on the old side. Approach the axis
        # monotonically until this route enters the designated half-plane.
        reached = np.flatnonzero(offset >= -tolerance)
        approach = offset[:reached[0]] if reached.size else offset
        if np.any(approach < np.maximum.accumulate(approach)-tolerance):
            return False
        if not reached.size:
            return not require_entry
        offset = offset[reached[0]:]
    return bool(np.all(offset >= -tolerance))


def clearance_route(grid, geometry, half_width, target, stop, approach_origin, previous=(), *,
                    body_half_width=None, allow_lateral=False, side_constraint: tuple | None = None, search_status=None):
    """Find a reference; an optional side is (origin_f, origin_r, axis_f, axis_r, sign), pivot-relative."""
    if search_status is not None:
        search_status["complete"] = False
    free, occupied = grid
    if not free.any() or not occupied.any() or target is None:
        return None
    remaining = np.hypot(FORWARD-target[0], RIGHT-target[1])
    goal = (remaining >= stop) & (remaining <= stop + RESOLUTION)
    pivot_f, pivot_r = geometry.pivot
    target_f, target_r = target[0] - pivot_f, target[1] - pivot_r
    angle = math.atan2(target_r, target_f)
    blockers = _segment_obstacle_cells(occupied, geometry, half_width, angle,
                                      max(0., math.hypot(target_f, target_r) - stop), origin=geometry.pivot)
    reachable_prefix = not goal.any()
    if reachable_prefix:
        # Plan around a visible blocker before the true standoff ring enters
        # the grid. Keep enough room for the footprint at the local endpoint.
        edge = FORWARD[-1, 0]
        end = edge - geometry.front - RESOLUTION
        angle = math.atan2(target[1], target[0])
        if target[0] - stop <= edge or segment_clear(occupied, geometry, half_width, angle, end):
            return None
        goal = abs(FORWARD - end) <= RESOLUTION / 2
    rows, cols = occupied.shape
    columns = np.arange(cols)
    # Squared Euclidean distance to the nearest occupied centre, by two
    # separable one-dimensional minima on this bounded grid.
    low = np.maximum.accumulate(np.where(occupied, columns, -rows-cols), axis=1)
    high = np.minimum.accumulate(np.where(occupied, columns, rows+cols)[:, ::-1], axis=1)[:, ::-1]
    lateral = np.minimum(columns - low, high - columns)
    row_dist = np.subtract.outer(np.arange(rows), np.arange(rows)) ** 2
    clearance = np.sqrt((row_dist[:, :, None] + lateral[None, :, :] ** 2).min(axis=1)) * RESOLUTION
    start = (START[0] + round(pivot_f / RESOLUTION), START[1] + round(pivot_r / RESOLUTION))
    radius = math.ceil(half_width / RESOLUTION)
    if not (0 <= start[0] < rows and 0 <= start[1] < cols) or 2*radius >= min(rows, cols):
        return None
    # Fusion can spread a measured cell over neighbouring centres. Use the
    # field for route preference. Every command still checks the original
    # occupied squares and the complete oriented footprint to a stop.
    allowed = clearance > half_width - RESOLUTION
    allowed[start] = True
    if side_constraint is not None:
        lower = min(0., route_side_offset(0., 0., side_constraint)) - RESOLUTION / 2
        allowed &= route_side_offset(FORWARD-pivot_f, RIGHT-pivot_r, side_constraint) >= lower
        if not allowed[start]:
            return None
    desired = geometry.front + geometry.rear
    gap = np.maximum(0., clearance - half_width)
    cost = 3. * _clearance_shortfall(gap, desired)
    # Rejoin the original approach line when the obstruction ends. Otherwise
    # any point on the standoff circle, even far to the side, is equally good.
    dx = target_f - approach_origin[0]
    dy = target_r - approach_origin[1]
    length = max(RESOLUTION, math.hypot(dx, dy))
    lateral = abs((FORWARD-target[0])*dy - (RIGHT-target[1])*dx) / length
    cost += .5 * lateral / max(.15, half_width)
    cost, tangent_goal, blocker_exit = _detour_shape_cost(cost, free, occupied, blockers, geometry, half_width,
                                                         body_half_width or half_width, start, target, allow_lateral)
    if tangent_goal is not None:
        # Keep charging for nearby cells along a compact obstacle's tangents.
        cost += 2. * _clearance_shortfall(gap, .30)
    if previous:
        distance = np.full_like(clearance, np.inf)
        for f, r in previous:
            np.minimum(distance, (FORWARD - pivot_f - f)**2 + (RIGHT - pivot_r - r)**2, out=distance)
        cost += .5 * np.minimum(1., np.sqrt(distance) / max(.1, half_width))
    # A single visible centre can lie next to an unseen obstacle face. Prefer
    # a path with measured floor under the whole chassis while remaining able
    # to approach the boundary of an occluded region for the next view.
    size = 2 * radius + 1
    padded = np.pad(~free, ((radius+1, radius), (radius+1, radius)), constant_values=True)
    integral = padded.cumsum(0).cumsum(1)
    unknown = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    cost += 5. * unknown / size**2
    preferred = goal & (tangent_goal if tangent_goal is not None else lateral <= RESOLUTION) & allowed
    allowed &= remaining >= stop
    if search_status is not None:
        # The graph includes unobserved cells at a cost. Disconnection by
        # the measured occupied geometry is a completed bounded graph search.
        search_status["complete"] = True
    if not (goal & allowed).any():
        return None
    path = shortest_path(allowed, start, start, target_cells=preferred, cell_cost=cost) if preferred.any() else None
    if path is None:
        path = shortest_path(allowed, start, start, target_cells=goal, cell_cost=cost)
    if not path or len(path) < 2:
        return None
    topology = tuple((FORWARD[cell], RIGHT[cell]) for cell in path)
    # The first raster cell represents the current pose. Leave it in the
    # topology and connect the exact pivot to the next support in the reference.
    points = ((0., 0.), *((f - pivot_f, r - pivot_r) for f, r in topology[1:]))
    # Use the preexisting keepout plus two cells of room on any rounded
    # segment. A tight bypass continues to use its support waypoints.
    margin = max(0., half_width - body_half_width) if body_half_width is not None else 0.
    squares = occupied_squares(occupied)
    points = _round_grid_route(points, allowed & (clearance >= half_width + 2 * RESOLUTION),
                               geometry, squares, half_width, margin=margin, allow_lateral=allow_lateral)
    if math.dist(topology[0], geometry.pivot) > 1e-8 and not _route_splice_clear(
            np.asarray(points[:2]), 0., geometry, squares, half_width, margin, allow_lateral):
        if search_status is not None:
            search_status["complete"] = False
        return None
    if not on_route_side(points, side_constraint):
        if search_status is not None:
            search_status["complete"] = False
        return None
    face = None
    if blocker_exit is not None:
        a, b = np.asarray(blocker_exit)
        edge = (b-a)/np.linalg.norm(b-a)
        # The reference line already includes a turn-independent rear reserve.
        # Recover the observed physical face in grid coordinates once at creation.
        shift = np.asarray(geometry.pivot) - np.array((edge[1], -edge[0]))*math.hypot(geometry.rear, half_width)
        face = tuple(a+shift), tuple(b+shift)
    return Detour(None, points, geometry, reachable_prefix=reachable_prefix, topology=topology,
                  blocker_exit=blocker_exit, exit_face=face)


def opening_route(frame, occupied, geometry, half_width, plane, target, allow_detour=False, travel_limits=None,
                  previous=(0., 0., 0.)):
    """Return the highest-ranked measured opening for ordinary planning."""
    return next(opening_routes(frame, occupied, geometry, half_width, plane, target, allow_detour,
                               travel_limits, previous), None)


def opening_routes(frame, occupied, geometry, half_width, plane, target, allow_detour, travel_limits,
                   previous, side_constraint=None, *, search_status=None):
    if (plane <= geometry.front or target is None or target[0] <= plane
            or geometry.horizontal is None or geometry.vertical is None or geometry.base_from_optical[0, 2] <= 0.):
        return
    yield from _openings_at_plane(frame, occupied, geometry, half_width, plane, target, allow_detour,
                                  travel_limits, previous, side_constraint, search_status)
    if allow_detour:
        # The nearest obstacle need not be a usable plane for checking jambs.
        depths = FORWARD[occupied.any(axis=1), 0]
        nearby = depths[(depths >= plane + RESOLUTION) & (depths < min(target[0], plane + 1.5))]
        for probe in nearby[::2]:
            yield from _openings_at_plane(frame, occupied, geometry, half_width, probe, target, True,
                                          travel_limits, previous, side_constraint, search_status)


def _openings_at_plane(frame, occupied, geometry, half_width, plane, target, allow_detour,
                       travel_limits, previous, side_constraint, search_status=None):
    band = occupied & (abs(FORWARD - plane) <= .10)
    cols = np.flatnonzero(band.any(axis=0))
    if allow_detour:
        # Each edge is already a measured occupied cell. A checked moving
        # detour can approach an offset gap or a single-cell jamb; requiring
        # the body/goal ray inside it here discards that useful reference.
        gaps = [(RIGHT[0, a], RIGHT[0, b]) for a, b in zip(cols[:-1], cols[1:])
                if RIGHT[0, b] - RIGHT[0, a] - RESOLUTION >= 2 * half_width]
        cells = occupied_squares(occupied) if travel_limits is not None and len(gaps) > 1 else None

        def opening_cost(gap):
            midpoint = (plane, sum(gap) / 2)
            if travel_limits is None:
                return math.hypot(*midpoint) + math.dist(midpoint, target)
            route = (0., 0.), midpoint, target
            change = route_velocity_change(route, *travel_limits, previous)
            if not math.isfinite(change):
                return math.inf
            return (.25*(1.-1./(1.+change))
                    + 4.*route_clearance_cost(route, cells, geometry, half_width, lateral=any(travel_limits[1])))

        gaps.sort(key=opening_cost)
    else:
        left, right = cols[cols < START[1]], cols[cols > START[1]]
        if (band[:, START[1]].any() or left.size < 2 or right.size < 2
                or left[-2] != left[-1] - 1 or right[1] != right[0] + 1):
            return None
        lo, hi = RIGHT[0, [left[-1], right[0]]]
        if (hi - lo - RESOLUTION < 2 * half_width or min(-lo, hi) > half_width + RESOLUTION
                or not lo < target[1] * plane / target[0] < hi):
            return None
        gaps = [(lo, hi)]

    height, width = frame.shape
    fx, cx, fy, cy = intrinsics_for(geometry, height, width)
    transform = geometry.base_from_optical
    origin = transform[:3, 3]
    samples = math.ceil(2 * half_width / RESOLUTION) + 1
    z = origin[2] + (plane - origin[0]) * transform[2, 2] / transform[0, 2]
    for lo, hi in gaps:
        middle = (hi + lo) / 2
        # Far returns only select a heading; they never clear the driving
        # envelope. A detour need not also see the unrelated direct goal ray.
        r = np.linspace(middle - half_width, middle + half_width, samples)
        if not allow_detour:
            r = np.append(r, target[1] * plane / target[0])
        f = np.full(r.size, plane)
        optical = (np.column_stack((f, -r, np.full_like(f, z))) - origin) @ transform[:3, :3]
        compared = search_status is not None and on_route_side(((0., 0.), (plane, middle)), side_constraint)
        if np.any(optical[:, 2] <= 0):
            if compared:
                search_status["complete"] = False
            continue
        u = np.rint(cx + fx * optical[:, 0] / optical[:, 2]).astype(int)
        v = np.rint(cy + fy * optical[:, 1] / optical[:, 2]).astype(int)
        if np.any((u < 0) | (u >= width) | (v < 0) | (v >= height)):
            if compared:
                search_status["complete"] = False
            continue
        measured = frame[v, u]
        valid = np.isfinite(measured) & (measured > 0.)
        opening_valid = valid if allow_detour else valid[:-1]
        if np.any(measured[valid] <= optical[valid, 2] + 2 * RESOLUTION):
            continue
        if (not allow_detour and not valid[-1]) or np.count_nonzero(opening_valid) < .75 * samples:
            if compared:
                search_status["complete"] = False
            continue
        # The caller takes the longest safe prefix and checks it again after turning.
        end = min(plane + geometry.rear + .25, FORWARD[-1, 0] - geometry.front)
        # Centre a tight detour before the front reaches the jambs and
        # hold that line until the rear clears. This is only a reference.
        entry = plane - geometry.front - RESOLUTION
        align = (allow_detour and entry > RESOLUTION
                 and hi - lo - RESOLUTION < 2 * (half_width + geometry.half_length))
        if (align and geometry.camera_approx and (lo + half_width > 0. or hi - half_width < 0.)
                and travel_limits is not None and not any(travel_limits[1])):
            # Finish steering before the near jamb enters the camera's blind area.
            entry = max(2 * RESOLUTION, entry - geometry.half_length)
            available = (hi - lo - RESOLUTION) / 2 - half_width
            middle += math.copysign(available, middle)
        points = tuple((forward, middle * min(1., forward / entry) if align else forward * middle / plane)
                       for forward in np.arange(0., end + 1e-9, RESOLUTION))
        exit_line = ((points[-1][0], lo), (points[-1][0], hi))
        if on_route_side(points, side_constraint):
            jambs = band & (np.isclose(RIGHT, lo) | np.isclose(RIGHT, hi))
            connected = _connected_occupancy(occupied, zip(*np.nonzero(jambs)))
            far = (max(row for row, _ in connected) - START[0] + .5)*RESOLUTION
            yield Detour(None, points, geometry, passage_exit=exit_line, exit_face=((far, lo), (far, hi)))
    return None


def extend_passage(opening, grid, half_width, target, stop, *, finish_offset=False):
    """Join a visible exit corridor to a measured opening and preserve its entry."""
    geometry = opening.geometry
    forward, right = opening.points[-1]
    if (target[0] < forward - RESOLUTION
            or (not finish_offset and abs(target[1] - right) <= max(half_width, target[0] - forward))):
        return opening
    row = START[0] + round(forward / RESOLUTION)
    col = START[1] + round(right / RESOLUTION)
    start = row, col
    if not (0 <= row < SHAPE[0] and 0 <= col < SHAPE[1]):
        return opening
    footprint = _footprint_cells(geometry, half_width)
    allowed = allowed_centers(_route_grid(grid), START, footprint, allow_unknown=True)
    remaining = np.hypot(FORWARD - target[0], RIGHT - target[1])
    allowed &= remaining >= stop
    path = shortest_path(allowed, start, start, steps=tuple(step for step in STEPS if step[0] >= 0),
                         target_cells=grid[0] & (remaining <= stop + RESOLUTION))
    if not path or len(path) < 2:
        return opening
    exit_points = tuple((float(FORWARD[cell]), float(RIGHT[cell])) for cell in path[1:])
    points = opening.points + exit_points
    return replace(opening, points=points, corridor_corner=has_corridor_corner(points, half_width))


def _turnable_endpoints(cells, occupied, geometry, half_width):
    """Apply the stationary body-circle sweep at each candidate goal cell."""
    rows, cols = np.nonzero(cells)
    if not len(rows) or not occupied.any():
        return cells
    center, radius = _sweep_circle(geometry, half_width)
    half = RESOLUTION / 2
    goals_f, goals_r = FORWARD[rows, cols] + center, RIGHT[rows, cols] + geometry.pivot[1]
    obstacles_f, obstacles_r = FORWARD[occupied], RIGHT[occupied]
    result = cells.copy()
    for start in range(0, len(rows), 64):
        batch = slice(start, start + 64)
        df = np.maximum(0., np.abs(goals_f[batch, None] - obstacles_f) - half)
        dr = np.maximum(0., np.abs(goals_r[batch, None] - obstacles_r) - half)
        result[rows[batch], cols[batch]] = ~((df**2 + dr**2) <= radius**2).any(axis=1)
    return result


def _checked_translation(frame, ground, geometry, half_width, ahead, side, max_age_ms,
                         watchdog_ms=300, *, velocity_limits, observed_grid=None, allow_forward=True, allow_return=True,
                         target=None, projected_grid=None, body_half_width=None, closest=False,
                         preferred_heading=None, allow_unknown=False, require_observed_endpoint=True, finite_turn=False):
    if velocity_limits is not None:
        (floor_vx, max_vx), (floor_vy, max_vy) = velocity_limits
        if not (max_vx > 0 and max_vy > 0 and floor_vx <= max_vx and floor_vy <= max_vy):
            return None
    resolution = RESOLUTION
    row_zero, col_zero = START
    right, forward = RIGHT, FORWARD
    # A fused scan is expressed at the current pose. Use only its obstacle
    # positions when supplied, rather than combining them with the old exposure.
    grid_input = observed_grid if observed_grid is not None else projected_grid
    if grid_input is None:
        grid_input = observe(frame, geometry, right, forward, resolution, ground)
    free, occupied = grid_input
    observed_endpoint = allow_unknown and require_observed_endpoint
    if free is not None:
        free = free & ~occupied
    if observed_endpoint and (free is None or not free.any()):
        return None
    if side < 0:
        free = free[:, ::-1] if free is not None else None
        occupied = occupied[:, ::-1]
    grid = (np.where(occupied, OCCUPIED, FREE) if body_half_width is None
            else _route_grid((free, occupied)))
    plane = ahead * geometry.base_from_optical[0, 2] + geometry.base_from_optical[0, 3]
    obstacle = (occupied & (abs(right) <= half_width) & (abs(forward - plane) <= .10))
    if not obstacle.any():
        return None

    def index(z, x):
        return (round(z / resolution) + row_zero, round(x / resolution) + col_zero)

    edge = float(right[obstacle].max())
    bypass = max(resolution, edge + half_width + resolution)
    start = (row_zero, col_zero)
    via = index(plane, bypass)
    goal = index(plane + geometry.rear + .25, 0)
    rejoin_in_grid = row_zero <= via[0] < goal[0] < grid.shape[0] and via[1] < grid.shape[1]
    half_cells = _footprint_cells(geometry, half_width)
    if half_cells[2] > row_zero or half_cells[1] > col_zero:
        return None
    # Check every footprint against observed obstacles. The search can reach
    # the passing lane at any column outside the obstacle, and rejoin on any
    # clear centerline cell at or beyond the original rejoin distance.
    footprint_clear = allowed_centers(grid, start, half_cells, allow_unknown)
    # Slightly prefer centres away from the edge of the hard clearance mask.
    # This never makes a disallowed centre traversable.
    cell_cost = None
    if body_half_width is not None and (velocity_limits is not None or closest):
        padded = np.pad(~footprint_clear, 1, constant_values=True)
        cell_cost = .05 * (padded[:-2, 1:-1].astype(float) + padded[2:, 1:-1]
                           + padded[1:-1, :-2] + padded[1:-1, 2:])
    if finite_turn and body_half_width is not None:
        _, midline_cost = _measured_passage_cost(occupied, half_width)
        cell_cost = .25 * midline_cost if cell_cost is None else cell_cost + .25 * midline_cost
    find_path = partial(shortest_path, cell_cost=cell_cost)
    allowed = footprint_clear.copy()
    allowed[:row_zero, :] = False
    allowed[:, :col_zero] = False
    if not allow_forward:
        # A near obstacle only permits starting sideways. The diagonal edge
        # also checks this intermediate forward-only grid cell.
        allowed[row_zero + 1, col_zero] = False
    # A one-cell diagonal needs equal forward and lateral speeds. A longer
    # straight shortcut may still be executable at a different ratio.
    cardinal_steps = CARDINAL_STEPS if allow_return else tuple(step for step in CARDINAL_STEPS if step[1] >= 0)
    steps = cardinal_steps
    if velocity_limits is None or max(floor_vx, floor_vy) <= min(max_vx, max_vy):
        steps = STEPS if allow_return else tuple(step for step in STEPS if step[1] >= 0)
    path, target_cells = None, None
    reachable_prefix = False
    if target is not None:
        forward_m, right_m, stop, tolerance = target
        target_f, target_r = horizontal_target_in_grid(geometry, forward_m, right_m)
        target_r *= side
        ranges = np.hypot(forward - target_f, right - target_r)
        allowed &= ranges >= stop
        target_cells = allowed & (ranges <= stop + max(tolerance, resolution / math.sqrt(2)))
        if observed_endpoint:
            target_cells &= free
        turn_width = half_width if body_half_width is None else body_half_width
        if not finite_turn:
            target_cells = _turnable_endpoints(target_cells, occupied, geometry, turn_width)
        path = find_path(allowed, start, goal, steps=steps, target_cells=target_cells)
        if path is None and closest:
            reachable_prefix = True
            target_cells = ranges < ranges[start] - resolution / 2
            if observed_endpoint:
                target_cells &= free
            path = find_path(allowed, start, goal, steps=steps, target_cells=target_cells, target_cost=ranges)
            if path is None:
                return None
    if path is None and not rejoin_in_grid:
        return None
    if path is None:
        target_cells = None
        # A fused view can confirm space to bend before the passing lane.
        lane_min = via[1] if observed_grid is None else col_zero + 1
        allowed[via[0]:goal[0], :lane_min] = False
        path = find_path(allowed, start, goal, later_goal=True, steps=steps)
    last_goal_col = None
    if path is None:
        # Keep advancing on the open side if the original line stays blocked.
        goal = (goal[0], col_zero + 1)
        last_goal_col = allowed.shape[1] - 1
        path = find_path(allowed, start, goal, later_goal=True, last_goal_col=last_goal_col, steps=steps)
    partial_route = path is None
    if partial_route:
        # Replan from the passing lane when the current grid has no clear exit.
        goal = via
        last_goal_col = allowed.shape[1] - 1
        path = find_path(allowed, start, goal, later_goal=True, last_goal_col=last_goal_col, steps=steps)
    if path is None and body_half_width is not None and not allow_unknown:
        # Stop at an observed foothold in front of an occluded continuation.
        # The next centre would clear observed obstacles but needs more data.
        collision_clear = allowed_centers(np.where(occupied, OCCUPIED, FREE), start, half_cells)
        frontier = np.zeros_like(allowed)
        frontier[:-1] = allowed[:-1] & collision_clear[1:] & ~footprint_clear[1:]
        frontier[:row_zero + 2] = False
        if frontier.any():
            target_cells = frontier
            path = find_path(allowed, start, goal, steps=steps, target_cells=frontier)
    if observed_endpoint:
        # A route may cross unknown cells, but its executable part must end
        # at an observed centre. Replan from there with the next camera view.
        if path is None:
            return None
        end = next((i for i in range(len(path) - 1, 0, -1) if free[path[i]]), 0)
        if end:
            path = path[:end + 1]
        else:
            target_cells = np.zeros_like(allowed)
            target_cells[row_zero + 2:, via[1]:] = free[row_zero + 2:, via[1]:]
            path = find_path(allowed, start, via, steps=steps, target_cells=target_cells)
            if path is None:
                return None
        # A different first motion may be needed by the chassis. Keep any
        # alternate search aimed at the same observed endpoint.
        target_cells = np.zeros_like(allowed)
        target_cells[path[-1]] = True
    reposition = path is None
    if reposition:
        # A reachable lateral position with more room lets the next frame replan.
        cols = slice(col_zero, via[1] + 1)
        forward_cells = np.logical_and.accumulate(footprint_clear[row_zero:, cols], axis=0).sum(axis=0)
        lateral_clear = np.logical_and.accumulate(allowed[row_zero, cols])
        openings = np.flatnonzero(lateral_clear & (forward_cells >= forward_cells[0] + 2))
        if not openings.size:
            return None
        path = [(row_zero, col_zero + offset) for offset in range(int(openings[-1]) + 1)]
    if path is None or len(path) < 2:
        return None

    def detour(path, first, command):
        if reposition:
            path = path[:first + 1]
        points = ((0., 0.),) + tuple(((row - row_zero) * resolution, side * (col - col_zero) * resolution)
                                     for row, col in path[first:])
        return Detour(command, points, geometry, reachable_prefix=reachable_prefix)

    if velocity_limits is None:
        return detour(path, len(path) - 1 if reposition else 1, None)

    # The straight command must stay within the checked path prefix through
    # the observation window, watchdog and sink poll.
    horizon_s = (max_age_ms + watchdog_ms + 50) / 1000
    # Expand blocked route cells by the footprint in centre coordinates.
    blocked = _blocked_cells(grid, start, half_cells, allow_unknown)
    half_cell = resolution / 2
    f0, f1 = forward - half_cell, forward + half_cell
    r0, r1 = right - half_cell, right + half_cell
    occupied_bounds = (f0[blocked] - geometry.front, f1[blocked] + geometry.rear,
                       r0[blocked] - half_width, r1[blocked] + half_width)
    def command_to(point):
        if observed_endpoint and not free[point]:
            return None
        row, col = point
        dr, dc = row - row_zero, col - col_zero
        if dr and not allow_forward:
            return None
        norm = math.hypot(dr, dc)
        length = resolution * norm
        df, dx = dr / norm, dc / norm
        if target is not None:
            closest = min(length, max(0., df * target_f + dx * target_r))
            if math.hypot(target_f - closest * df, target_r - closest * dx) < stop:
                return None
        # Look ahead only while the shortcut is within the traversable route grid.
        if _ray_entry(df, dx, occupied_bounds) <= length:
            return None
        speed = min(length / horizon_s,
                    max_vx / df if df else math.inf, max_vy / dx if dx else math.inf)
        vx, vy = speed * df, speed * dx
        if (partial_route or target_cells is not None) and vx and vy and not transition_clear(
                (free, occupied), geometry, half_width, horizon_s, ((vx, -vy),)):
            return None
        if speed > 0 and (not df or vx >= floor_vx) and (not dx or vy >= floor_vy):
            return vx, -side * vy
        return None

    cardinal, diagonal, continuous = None, None, None
    for i in range(len(path) - 1, 0, -1):
        command = command_to(path[i])
        if command is not None:
            if all(command) and diagonal is None:
                diagonal = detour(path, i, command)
                if preferred_heading is None:
                    return diagonal
            elif not all(command) and cardinal is None:
                cardinal = detour(path, i, command)
            if preferred_heading is not None and continuous is None:
                heading = math.atan2(-command[1], command[0])
                if abs(math.remainder(heading - preferred_heading, math.tau)) <= math.radians(8):
                    continuous = detour(path, i, command)
    candidate = diagonal or cardinal
    if continuous is not None and math.hypot(*continuous.command) >= .8 * math.hypot(*candidate.command):
        return continuous
    if diagonal is not None:
        return diagonal
    # Prefer an initial lateral stretch of three cells when there is room.
    # A single cell can produce a repeatedly selected but ineffective step.
    lead_cells = max(3, math.ceil(floor_vy * horizon_s / resolution))
    lateral_speed = min(max_vy, lead_cells * resolution / horizon_s)
    if cardinal is not None and cardinal.command[0] == 0.:
        if reposition or abs(cardinal.command[1]) >= lateral_speed - 1e-9:
            return cardinal
    if reposition:
        return None

    # Search for a route that completes the lateral stretch before advancing.
    # A shorter checked step is still usable when the longer lane is blocked.
    first_forward_col = col_zero + lead_cells
    if first_forward_col < allowed.shape[1]:
        allowed[row_zero + 1, :first_forward_col] = False
        side_path = find_path(allowed, start, goal, later_goal=True, last_goal_col=last_goal_col,
                              steps=cardinal_steps, target_cells=target_cells)
        if side_path is not None:
            first_turn = next((i - 1 for i, (row, _) in enumerate(side_path) if row != row_zero),
                              len(side_path) - 1)
            command = command_to(side_path[first_turn])
            if command is not None:
                return detour(side_path, first_turn, command)

    if closest and target is not None and cardinal is None:
        # The geometrically closest route can have an initial shortcut below
        # a chassis velocity floor. Try directly executable alternatives in
        # the same bounded command horizon before reporting no progress.
        max_row = row_zero + (math.floor(max_vx * horizon_s / resolution) if allow_forward else 0)
        max_col = col_zero + math.floor(max_vy * horizon_s / resolution)
        improved = allowed[:max_row + 1, :max_col + 1] & (
            ranges[:max_row + 1, :max_col + 1] < ranges[start] - resolution / 2)
        for point in sorted(zip(*np.nonzero(improved)), key=lambda p: ranges[p]):
            command = command_to(point)
            if command is not None:
                return detour((start, point), 1, command)
    return cardinal or detour(path, 1, None)


def _ray_entry(df, dx, bounds):
    """Return distance along the ray to the first intersected rectangle."""
    f0, f1, r0, r1 = bounds
    if not df:
        return r0[(f0 <= 0.) & (f1 >= 0.) & (r1 >= 0.)].clip(min=0.).min(initial=math.inf)
    if not dx:
        return f0[(r0 <= 0.) & (r1 >= 0.) & (f1 >= 0.)].clip(min=0.).min(initial=math.inf)
    enter = np.maximum(0., np.maximum(f0 / df, r0 / dx))
    leave = np.minimum(f1 / df, r1 / dx)
    return enter[enter <= leave].min(initial=math.inf)
