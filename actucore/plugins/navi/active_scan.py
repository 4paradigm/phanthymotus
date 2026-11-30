"""Bounded, odometry-confirmed observations for front-only local planning."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math

import numpy as np

from .depth import geometry_ms, has_valid_returns, observation_ms, state_deadline_ms
from .local_path import (FORWARD, FREE, OCCUPIED, RESOLUTION, RIGHT, SHAPE, START, UNKNOWN,
                         DepthGrid, Geometry, ObstacleSquares, clearance_margin, confirmed_free, frozen_grid, frozen_mask, motion_sweep_hits, observe,
                         occluded_cells, project_observation, visible_prefix)
from .odom import PlanarPose, VelocityTimeline, capture_pose_at, planar_feedback, trim_velocity_history

ANGLE = math.radians(20)
ANGLE_TOLERANCE = math.radians(2)
STILL_LINEAR = .05
SCAN_ODOM_LINEAR_TOLERANCE_MPS = .08
STILL_YAW = .04
ODOM_GAP_MS = 250
DEFAULT_FEEDBACK_GAP_MS = 300
MAP_AGE_MS = 2500
FREE_MEMORY_RADIUS_CELLS = round(6. / RESOLUTION)
FREE_MEMORY_SHIFT_CELLS = round(1. / RESOLUTION)
OCCUPANCY_MEMORY_SAMPLES = 3
FREE_TO_OCCUPIED_SAMPLES = 6
CAMERA_OCCUPANCY_MEMORY_RANGE_M = 1.25
SCAN_TIMEOUT_MS = 8000
TURN_BURST_MS = 400
TURN_PROGRESS_WINDOW_MS = 2000
TURN_PROGRESS_MIN_RAD = math.radians(3)
DEPTH_RECHECK_HOLD = "主动观察：深度暂不可用，停车等待新深度复检当前路线"
TURN_SPEED_REDUCTION = "主动观察：实测转速超限，减速后继续"


@dataclass(frozen=True)
class ScanCommand:
    yaw: float = 0.
    reason: str = "主动观察：停车等候"
    replanned_turn: bool = False
    vx: float = 0.


@dataclass(frozen=True)
class CheckedTurnSweep:
    geometry: Geometry
    half_width: float
    horizon: float
    occupied: np.ndarray
    pose: tuple
    twists: tuple | None = None
    view_pose: tuple | None = None
    near_squares: ObstacleSquares | None = None

    def clear_motion(self, pose, motion):
        velocities = (motion, *self.twists)
        extent = math.hypot(max(self.geometry.front, self.geometry.rear), self.half_width)
        extent += clearance_margin(self.half_width)
        extent += self.horizon * max(math.hypot(vx, vy) for vx, vy, _ in velocities)

        def hits(occupied, reference):
            yaw = abs(math.remainder(pose[2] - reference[2], math.tau))
            padding = math.dist(pose[:2], reference[:2]) + extent * min(2., yaw)
            return motion_sweep_hits(occupied, self.geometry, self.half_width, self.horizon,
                                     velocities, padding=padding, directional=True).any()

        return (not hits(self.occupied, self.view_pose)
                and (self.near_squares is None or not hits(self.near_squares, self.pose)))


def relative_pose_at(poses, stamp):
    for index, (upper_time, upper, _) in enumerate(poses):
        if upper_time == stamp:
            return upper
        if upper_time > stamp:
            if index == 0:
                return None
            lower_time, lower, _ = poses[index - 1]
            part = (stamp - lower_time) / (upper_time - lower_time)
            return tuple(lo + part * (hi - lo) for lo, hi in zip(lower, upper))
    return None


def confirmed_square_coverage(indices, yaw, clear, occupied):
    """Require confirmed free evidence throughout the area of an original cell."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    half_extent = (abs(cosine) + abs(sine)) / 2
    lo = np.floor(indices - half_extent + .5).astype(int)
    hi = np.ceil(indices + half_extent - .5).astype(int)
    rows, cols = clear.shape
    retire = (lo[:, 0] >= 0) & (hi[:, 0] < rows) & (lo[:, 1] >= 0) & (hi[:, 1] < cols)
    limit = half_extent + .5 - 1e-10
    for dr in range(int((hi[:, 0] - lo[:, 0]).max(initial=0)) + 1):
        for dc in range(int((hi[:, 1] - lo[:, 1]).max(initial=0)) + 1):
            r, c = np.minimum(lo[:, 0] + dr, hi[:, 0]), np.minimum(lo[:, 1] + dc, hi[:, 1])
            pair = r.clip(0, rows - 1), c.clip(0, cols - 1)
            # A rotated square does not cover every corner of its bounds.
            # Require positive area on both cells' axes; boundary-only
            # contact must not introduce another evidence requirement.
            dx, dy = r - indices[:, 0], c - indices[:, 1]
            overlap = ((abs(dx) < limit) & (abs(dy) < limit)
                       & (abs(cosine * dx + sine * dy) < limit)
                       & (abs(sine * dx - cosine * dy) < limit))
            retire &= ~overlap | clear[pair]
            if occupied is not None:
                retire &= ~overlap | ~occupied[pair]
    return retire


@dataclass
class ObservedObstacles:
    """Remember measured cells in one odometry frame."""
    frame: tuple | None = None
    cells: set = field(default_factory=set)
    last_vote_source: int | None = None
    cell_sources: dict = field(default_factory=dict, repr=False)
    last_source: int = 0
    free_cells: np.ndarray | None = field(default=None, repr=False, compare=False)
    free_center: tuple[int, int] = (0, 0)
    hit_votes: np.ndarray | None = field(default=None, repr=False, compare=False)

    vote_stamps: deque = field(default_factory=lambda: deque(maxlen=max(
        FREE_TO_OCCUPIED_SAMPLES, OCCUPANCY_MEMORY_SAMPLES)), repr=False)
    observed_ms: dict = field(default_factory=dict, repr=False)

    keep_blind_near: bool = False
    blind_near_cells: set = field(default_factory=set, repr=False)

    def _expire(self, pose):
        now = pose.stamp_ms
        # Each cell's votes are a consecutive suffix of processed views:
        # remember_view zeros cells without supporting returns on every view.
        # The fresh suffix bounds each cell's admissible count, including
        # cells which have never accumulated enough votes for observed_ms.
        removed = False
        while self.vote_stamps and now - self.vote_stamps[0] > MAP_AGE_MS:
            self.vote_stamps.popleft()
            removed = True
        if removed and self.hit_votes is not None:
            np.minimum(self.hit_votes, len(self.vote_stamps), out=self.hit_votes)
        # A confirmed face can pass below a body-mounted camera while it
        # remains beside the chassis. Only confirmed floor covering its square
        # or leaving the bounded near field retires this local sweep evidence.
        expired = [cell for cell, stamp in self.observed_ms.items()
                   if now - stamp > MAP_AGE_MS and not (
                       cell in self.blind_near_cells
                       and math.hypot(cell[0]*RESOLUTION - pose.x, cell[1]*RESOLUTION - pose.y)
                       <= CAMERA_OCCUPANCY_MEMORY_RANGE_M)]
        if not expired:
            return
        self.cells.difference_update(expired)
        self.blind_near_cells.difference_update(expired)
        for cell in expired:
            del self.observed_ms[cell]
            self.cell_sources.pop(cell, None)
        if self.free_cells is not None:
            local = np.asarray(expired) - self.free_center + FREE_MEMORY_RADIUS_CELLS
            inside = ((local >= 0) & (local < self.free_cells.shape)).all(axis=1)
            index = tuple(local[inside].T)
            self.free_cells[index] = np.where(self.free_cells[index] == OCCUPIED, UNKNOWN, self.free_cells[index])
            self.hit_votes[index] = 0

    @property
    def has_cells(self):
        return bool(self.cells) or self.free_cells is not None

    @property
    def has_occupied(self):
        return bool(self.cells) or (self.free_cells is not None and (self.free_cells == OCCUPIED).any())

    @staticmethod
    def _world_coordinates(pose, mask):
        forward, right = FORWARD[mask], RIGHT[mask]
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return ((pose.x + c * forward + s * right) / RESOLUTION,
                (pose.y + s * forward - c * right) / RESOLUTION)

    @staticmethod
    def _world_cells(pose, mask):
        return np.rint(ObservedObstacles._world_coordinates(pose, mask)).astype(int).T

    @classmethod
    def _overlapping_world_cells(cls, pose, mask):
        """World cells with positive-area overlap with a measured grid square."""
        x, y = cls._world_coordinates(pose, mask)
        centers = np.rint(np.column_stack((x, y))).astype(int)
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        limit = .5 * (1. + abs(c) + abs(s)) - 1e-10
        touched = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cells = centers + (dx, dy)
                ex, ey = cells[:, 0] - x, cells[:, 1] - y
                overlap = ((abs(ex) < limit) & (abs(ey) < limit)
                           & (abs(c*ex + s*ey) < limit) & (abs(s*ex - c*ey) < limit))
                touched.append(cells[overlap])
        return np.concatenate(touched)

    def _free_window(self, pose):
        # Keep a fixed world-aligned window, recentering only after a metre
        # of movement so a control tick never scans the traversed route.
        center = tuple(round(value / RESOLUTION) for value in (pose.x, pose.y))
        shift = tuple(new - old for new, old in zip(center, self.free_center))
        radius = FREE_MEMORY_RADIUS_CELLS
        size = 2 * radius + 1
        if self.free_cells is None:
            self.free_cells = np.zeros((size, size), dtype=np.uint8)
            self.hit_votes = np.zeros_like(self.free_cells)
            self.free_center = center
        elif max(map(abs, shift)) >= FREE_MEMORY_SHIFT_CELLS:
            moved = np.zeros_like(self.free_cells)
            votes = np.zeros_like(self.hit_votes)
            if max(map(abs, shift)) < size:
                old = tuple(slice(max(0, d), size + min(0, d)) for d in shift)
                new = tuple(slice(max(0, -d), size + min(0, -d)) for d in shift)
                moved[new] = self.free_cells[old]
                votes[new] = self.hit_votes[old]
            self.free_cells, self.hit_votes, self.free_center = moved, votes, center
        return self.free_cells, np.array(self.free_center) - radius

    def remember(self, pose, occupied):
        if not occupied.any() or (self.has_cells and self.frame != pose.frame):
            return
        self.frame = pose.frame
        cells = self._world_cells(pose, occupied)
        self.cells.update(map(tuple, cells))
        self.observed_ms.update(dict.fromkeys(map(tuple, cells), pose.stamp_ms))
        if self.free_cells is not None:
            window, origin = self._free_window(pose)
            window[tuple((cells - origin).T)] = UNKNOWN

    def remember_view(self, pose, free, occupied, *, remember_occupied=None, rolling_range=None,
                      clear=None, physical_support=False, source_id=None, ambiguous=None):
        if self.has_cells and self.frame != pose.frame:
            return
        self._expire(pose)
        if physical_support and source_id is not None:
            if self.last_vote_source is not None and source_id <= self.last_vote_source:
                return
            self.last_vote_source = source_id
        confirmed = (free if clear is None else clear) & ~occupied
        if self.has_occupied and confirmed.any():
            # A weak measurement can still overlap a cell that projects
            # between grid centers and conflict with adjacent clear evidence.
            conflicting = occupied | (free & ~confirmed)
            if ambiguous is not None:
                conflicting = conflicting | ambiguous
            self.project(pose, observed_free=confirmed, observed_occupied=conflicting,
                         full_clear=physical_support or ambiguous is not None)
        if self.free_cells is None and not confirmed.any() and remember_occupied is None:
            return

        self.frame = pose.frame
        window, origin = self._free_window(pose)
        hits = self._world_cells(pose, occupied)
        free_indices = tuple((self._world_cells(pose, confirmed) - origin).T)
        window[free_indices] = np.where(window[free_indices] == OCCUPIED, OCCUPIED, FREE)
        if ambiguous is not None and ambiguous.any():
            # A measured unknown supersedes older floor. A subsequent hole
            # has no measurement that could restore those world cells.
            disputed = tuple((self._overlapping_world_cells(pose, ambiguous) - origin).T)
            window[disputed] = np.where(window[disputed] == FREE, UNKNOWN, window[disputed])
        candidates = hits[window[tuple((hits - origin).T)] == FREE]
        if candidates.size:
            row, col = self._local_coordinates(pose, candidates)
            observed = np.ones(len(candidates), dtype=bool)
            # A cell touched only at an edge blocks this view, but does
            # not establish an aligned observation for future poses.
            for r in (np.floor(row), np.ceil(row)):
                for c in (np.floor(col), np.ceil(col)):
                    inside = (r >= 0) & (r < SHAPE[0]) & (c >= 0) & (c < SHAPE[1])
                    observed &= inside
                    observed[inside] &= occupied[r[inside].astype(int), c[inside].astype(int)]
            candidates = candidates[observed]
        recent = tuple((candidates - origin).T)
        samples = FREE_TO_OCCUPIED_SAMPLES
        recent_votes = np.minimum(self.hit_votes[recent] + 1, samples)
        selected = (self._world_cells(pose, remember_occupied) if remember_occupied is not None
                    else np.empty((0, 2), dtype=int))
        support = selected
        if physical_support and selected.size:
            # A rotated source cell can corroborate the same world voxel on
            # several exposures even as the nearest lattice centre changes.
            # Vote only on intersections of the two original squares. Only
            # a voxel selected by a real measured centre can be retained.
            support = self._overlapping_world_cells(pose, remember_occupied)
        long_term = tuple((support - origin).T)
        long_term_votes = np.minimum(self.hit_votes[long_term] + 1, OCCUPANCY_MEMORY_SAMPLES)
        self.vote_stamps.append(pose.stamp_ms)
        self.hit_votes.fill(0)
        self.hit_votes[recent] = recent_votes
        self.hit_votes[long_term] = long_term_votes
        confirmed_hits = candidates[recent_votes == samples]
        remembered = OCCUPIED
        if rolling_range is not None:
            # Distant returns can disprove old free space. Persisting them as
            # blind-spot obstacles would accumulate the room as the base moves.
            offsets = confirmed_hits * RESOLUTION - (pose.x, pose.y)
            nearby = np.linalg.norm(offsets, axis=1) <= rolling_range
            remembered = np.where(nearby, OCCUPIED, UNKNOWN)
        window[tuple((confirmed_hits - origin).T)] = remembered
        retained = selected[self.hit_votes[tuple((selected-origin).T)] == OCCUPANCY_MEMORY_SAMPLES]
        confirmed_cells = set(map(tuple, retained))
        self.cells.update(confirmed_cells)
        rolling = hits[window[tuple((hits - origin).T)] == OCCUPIED]
        refreshed = self.cells.intersection(map(tuple, hits))
        self.observed_ms.update(dict.fromkeys(refreshed, pose.stamp_ms))
        self.observed_ms.update(dict.fromkeys(map(tuple, rolling), pose.stamp_ms))
        if physical_support and source_id is not None:
            # A reprojected outage envelope has no measured source position.
            # Require the same independent votes before assigning one again.
            measured = confirmed_cells | self.cell_sources.keys() & refreshed
            if self.keep_blind_near:
                self.blind_near_cells.update(measured)
            for cell in measured:
                last = self.cell_sources.get(cell)
                if last is None or last[0] != source_id:
                    self.cell_sources[cell] = (source_id, pose, OCCUPANCY_MEMORY_SAMPLES if last is None else last[2] + 1)
        window[tuple((retained - origin).T)] = UNKNOWN

    def after_velocity_gap(self, frame, pivot, travel, turn):
        """Cover each occupied square's possible positions after a bounded outage."""
        result = ObservedObstacles(frame=frame)
        pivot = np.asarray(pivot) / RESOLUTION
        window_center = np.rint(pivot).astype(int)
        window_origin = window_center - FREE_MEMORY_RADIUS_CELLS
        side = 2 * FREE_MEMORY_RADIUS_CELLS + 1
        persistent = np.asarray(list(self.cells - self.blind_near_cells), dtype=int).reshape(-1, 2)
        blind = np.asarray(list(self.blind_near_cells), dtype=int).reshape(-1, 2)
        rolling = (np.argwhere(self.free_cells == OCCUPIED) + self.free_center - FREE_MEMORY_RADIUS_CELLS
                   if self.free_cells is not None else np.empty((0, 2), dtype=int))
        groups = []
        for cells, is_rolling, is_blind in ((persistent, False, False), (blind, False, True), (rolling, True, False)):
            stamps = np.asarray([self.observed_ms.get(tuple(cell), -1) for cell in cells])
            for stamp in np.unique(stamps):
                groups.append((cells[stamps == stamp], is_rolling, is_blind, stamp))
        for cells, is_rolling, is_blind, stamp in groups:
            if not len(cells):
                continue
            offsets = cells - pivot
            radius = np.linalg.norm(offsets, axis=1) + 1 / math.sqrt(2)
            # Split a rotation into arcs at most one grid cell long. Adding
            # the residual arc length bounds every orientation between samples.
            turn = min(math.pi, turn)
            segments = max(1, math.ceil(2 * turn * radius.max()))
            if segments > side:
                return None
            half_step = turn / segments
            counts = np.zeros((side + 1, side + 1), dtype=int)
            for angle in np.linspace(-turn + half_step, turn - half_step, segments):
                c, s = math.cos(angle), math.sin(angle)
                centers = pivot - window_origin + offsets @ np.array([[c, s], [-s, c]])
                extra = radius * half_step + .5 * (abs(c) + abs(s) - 1)
                padding = travel / RESOLUTION + extra[:, None]
                lo, hi = np.floor(centers - padding).astype(int), np.ceil(centers + padding).astype(int) + 1
                if lo.min() < 0 or hi.max() > side:
                    return None  # Keep the original map and hold rather than clip a blind obstacle.
                x0, y0 = lo.T
                x1, y1 = hi.T
                for corner, sign in (((x0, y0), 1), ((x1, y1), 1), ((x0, y1), -1), ((x1, y0), -1)):
                    np.add.at(counts, corner, sign)
            cover = counts.cumsum(axis=0).cumsum(axis=1)[:-1, :-1] > 0
            if is_rolling:
                if result.free_cells is None:
                    result.free_cells = np.zeros(cover.shape, np.uint8)
                    result.hit_votes = np.zeros_like(result.free_cells)
                result.free_cells[cover] = OCCUPIED
                result.free_center = tuple(window_center)
            else:
                covered = set(map(tuple, np.argwhere(cover) + window_origin))
                result.cells.update(covered)
                if is_blind:
                    # Possible locations of an earlier confirmed face. No new
                    # physical observation occurred at any of these squares.
                    result.blind_near_cells.update(covered)
            if stamp >= 0:
                for cell in map(tuple, np.argwhere(cover) + window_origin):
                    result.observed_ms[cell] = max(stamp, result.observed_ms.get(cell, -1))
        return result

    def project_free(self, pose):
        if self.free_cells is None or pose is None or pose.frame != self.frame:
            return None
        self._expire(pose)
        window, origin = self._free_window(pose)
        x, y = self._world_coordinates(pose, np.s_[:, :])
        cols, rows = np.rint(x).astype(int) - origin[0], np.rint(y).astype(int) - origin[1]
        return window[cols, rows] == FREE

    @staticmethod
    def _local_coordinates(pose, cells):
        x, y = (cells * RESOLUTION - (pose.x, pose.y)).T
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        row = (x * c + y * s) / RESOLUTION + START[0]
        col = (x * s - y * c) / RESOLUTION + START[1]
        return np.round(row, 7), np.round(col, 7)

    def project(self, pose, observed_free=None, *, observed_occupied=None, include_squares=False, full_clear=False):
        if not self.has_cells or pose is None or pose.frame != self.frame:
            return (None, None) if include_squares else None
        self._expire(pose)
        cells = np.asarray(list(self.cells), dtype=int).reshape(-1, 2)
        window = None
        if self.free_cells is not None:
            window, origin = self._free_window(pose)
            local = np.argwhere(window == OCCUPIED)
            if local.size:
                cells = np.concatenate((cells, local + origin))
        if not cells.size:
            return (None, None) if include_squares else None
        x, y = (cells * RESOLUTION - (pose.x, pose.y)).T
        # The local grid has finite bounds. Points outside it are kept in
        # the odometry map and can become relevant again when revisited.
        nearby = np.hypot(x, y) <= math.hypot(FORWARD.max(), RIGHT.max()) + RESOLUTION
        cells = cells[nearby]
        row, col = self._local_coordinates(pose, cells)
        indices = []
        cleared = np.zeros(len(cells), dtype=bool)
        conflicting_hit = np.zeros(len(cells), dtype=bool)
        # A free observation anywhere in the cell's projected support can
        # clear its memory when the same exposure shows no overlapping hit.
        for r in (np.floor(row), np.ceil(row)):
            for k in (np.floor(col), np.ceil(col)):
                inside = (r >= 0) & (r < SHAPE[0]) & (k >= 0) & (k < SHAPE[1])
                r, k = r.astype(int), k.astype(int)
                indices.append((r, k, inside))
                if observed_free is not None:
                    cleared[inside] |= observed_free[r[inside], k[inside]]
                if observed_occupied is not None:
                    conflicting_hit[inside] |= observed_occupied[r[inside], k[inside]]
        if full_clear and observed_free is not None:
            cleared = confirmed_square_coverage(np.column_stack((row, col)), pose.yaw,
                                                observed_free, observed_occupied)
        else:
            cleared &= ~conflicting_hit
        if cleared.any():
            cleared_cells = cells[cleared]
            self.cells.difference_update(map(tuple, cleared_cells))
            self.blind_near_cells.difference_update(map(tuple, cleared_cells))
            for cell in cleared_cells:
                self.cell_sources.pop(tuple(cell), None)
                self.observed_ms.pop(tuple(cell), None)
            if window is not None:
                window[tuple((cleared_cells - origin).T)] = FREE
        hits = np.zeros(SHAPE, dtype=bool)
        for r, k, inside in indices:
            keep = inside & ~cleared
            hits[r[keep], k[keep]] = True
        if include_squares:
            in_grid = (~cleared & (-1 < row) & (row < SHAPE[0]) & (-1 < col) & (col < SHAPE[1]))
            coordinates = (np.column_stack((row[in_grid], col[in_grid])) - START) * RESOLUTION
            return hits, ObstacleSquares(coordinates, pose.yaw) if coordinates.size else None
        return hits


@dataclass(frozen=True)
class NearProjection:
    """An occupied near map in its measured grid frame, shared with the command timer."""

    hits: np.ndarray | None = None
    squares: ObstacleSquares | None = None
    origin: PlanarPose | None = None
    stamp_ms: int = 0

    def __post_init__(self):
        # The projector allocates these arrays for this projection alone.
        if self.hits is not None:
            self.hits.setflags(write=False)
        if self.squares is not None:
            self.squares.centers.setflags(write=False)


@dataclass
class ActiveScan:
    """Reuse recent front views around one obstacle, with measured body motion."""

    obstacles: ObservedObstacles = field(default_factory=ObservedObstacles)
    historical_hits: np.ndarray | None = None
    historical_layers: tuple[tuple[PlanarPose, ObstacleSquares | np.ndarray], ...] = ()
    historical_free: np.ndarray | None = None
    near_obstacles: ObservedObstacles = field(default_factory=ObservedObstacles)
    near_projection: NearProjection = field(default_factory=NearProjection)
    near_free: np.ndarray | None = None
    near_odom_reference: tuple | None = None
    dwa_view: tuple | None = None
    dwa_failures: int = 0
    phase: str = "idle"
    attempted: bool = False
    exhausted: bool = False
    directions: tuple = ()
    turn_angle: float = ANGLE
    start_ms: int = 0
    origin: tuple = (0., 0., 0.)
    origin_set: bool = False
    still_since: int = 0
    turn_progress_heading: float = 0.
    retry_after_hold: bool = False
    replan_after_ms: int = 0
    issued_yaw: bool = False
    pose: tuple = (0., 0., 0.)
    motion_frame: object = field(default_factory=object)
    motion: tuple = (0., 0., 0.)
    odom_linear_tolerance_mps: float = SCAN_ODOM_LINEAR_TOLERANCE_MPS
    max_feedback_gap_ms: int = DEFAULT_FEEDBACK_GAP_MS
    poses: deque = field(default_factory=deque)
    views: deque = field(default_factory=lambda: deque(maxlen=40))
    observed_vantages: deque = field(default_factory=lambda: deque(maxlen=32))
    observed_world: deque[PlanarPose] = field(default_factory=lambda: deque(maxlen=32))
    observation_pose: PlanarPose | None = None
    current_frame: int = 0
    pending_depth: dict | None = None
    _pending_projection: tuple | None = None
    _surface_revision: object | None = field(default=None, repr=False, compare=False)
    keep_physical_views: bool = False
    use_obstacle_history: bool = True
    registered_history: tuple = ()
    _physical_views: tuple | None = field(default=None, repr=False, compare=False)
    _fused_view: tuple | None = None
    _occlusion_view: tuple | None = field(default=None, repr=False, compare=False)
    side_frame: int = 0
    advance_m: float | None = None
    route_segment: bool = False
    occluded_route: bool = False
    rerouted: bool = False
    route_retry_frame: int | None = None
    advance_origin: tuple | None = None
    advance_commanded_m: float = 0.
    result_frame: int = 0
    receipt_only: bool = False
    source_frame: int | None = None
    view_source_key: tuple | None = None
    odom_source: int | None = None
    velocity_timeline: VelocityTimeline | None = None
    correction_hold_until: float = 0
    unregistered_obstacles: tuple = field(default=(), repr=False, compare=False)
    buffered_odom: bool = False
    pose_origin: PlanarPose | None = None
    pose_registration: tuple[PlanarPose, PlanarPose] | None = None
    pose_reference_missing: bool = False
    gap_recheck: tuple[int, int] | None = None
    pose_feedback_since_ms: int = 0
    control_ms: int = 0
    turn_stop_ms: int | None = None
    turn_until_ms: int = 0
    turn_feedback_ms: int = 0
    turn_sweep: CheckedTurnSweep | None = None
    turn_yaw: float = 0.
    turn_rate_scale: float = 1.
    turn_depth_paused: bool = False
    command_only: bool = False
    single_control_ms: int = 0
    single_depth_ms: int = 0
    single_source_id: int | None = None
    single_source_received_ms: int = 0
    timed_phase_s: float = 0.
    timed_total_s: float = 0.
    timed_turn_s: float = 0.
    timed_heading: float = 0.

    @property
    def active(self):
        return self.phase != "idle"

    @property
    def ready(self):
        return self.phase == "evaluate"

    @property
    def has_result(self):
        return bool(self.current_frame and self.result_frame)

    @property
    def buffered_turn(self):
        return (self.receipt_only and self.buffered_odom and self.pose_origin is None
                and self.advance_m is not None and self.phase == "turn")

    def relative_inputs_after_pose_gap(self, depth, odom):
        """Keep camera-relative planning on its measured frame after optional pose restarts."""
        if (not self.pose_reference_missing or not self.receipt_only or self.pose_registration is None
                or not self.poses or not odom):
            return depth, odom
        expected = self.pose_registration[1].frame
        absolute = odom.get("obstacle_pose") or odom.get("motion_pose")
        if absolute is None or absolute.frame == expected:
            return depth, odom
        history = odom.get("velocity_history")
        if not history or planar_feedback({axis: odom.get(axis) for axis in ("vx", "vy", "wz")}) is None:
            return depth, odom
        previous, previous_source = self.poses[-1][0], self.odom_source
        received = odom.get("received_ms")
        if received is None or not 0 <= received - previous <= self.max_feedback_gap_ms:
            return depth, odom
        for stamp, source, twist in history:
            if previous < stamp <= received:
                if twist is None or (source is not None and previous_source is not None
                                     and not 0 <= source - previous_source <= self.max_feedback_gap_ms):
                    return depth, odom
                previous = stamp
                if source is not None:
                    previous_source = source
        if previous != received:
            return depth, odom
        odom = dict(odom)
        odom.pop("obstacle_pose", None)
        odom.pop("motion_pose", None)
        capture = (depth or {}).get("obstacle_capture_pose")
        if capture is not None and capture.frame != expected:
            depth = dict(depth)
            depth.pop("obstacle_capture_pose")
        return depth, odom

    @staticmethod
    def _depth_usable(depth, capture, reference, age):
        receipt = observation_ms(depth, capture)
        if receipt is None:
            return False
        # The newest odometry knot may precede the camera callback. The
        # receipt determines availability, while capture locates the pixels.
        return abs(reference - receipt) <= age and reference < state_deadline_ms(depth, age, capture)

    def update(self, depth, odom, geometry, *, receipt_only=False, max_depth_age_ms=500, follow_leg=False,
               gap_speed_bounds=None):
        """Update measured motion and the latest usable depth observation."""
        if self.receipt_only != receipt_only:
            self.invalidate()
            self.receipt_only = receipt_only
        stamp = (odom or {}).get("received_ms" if self.receipt_only else "stamp_ms")
        self.control_ms = (depth or {}).get("control_ms") or 0
        capture = ((depth or {}).get("frame_id") if (depth or {}).get("receipt_timed")
                   else (depth or {}).get("capture_ms"))
        motion = planar_feedback(odom)
        if type(stamp) is not int or stamp <= 0 or geometry is None or motion is None:
            if self.receipt_only and self.active and geometry is not None:
                if self.keep_physical_views:
                    return self._hold_for_feedback_gap("主动观察：运动反馈暂不可用，停车后重规划")
                return self.hold_for_replan("主动观察：运动反馈暂不可用，停车后重规划")
            return self.invalidate()
        timeline = odom.get("velocity_timeline")
        history = odom.get("velocity_history")
        if timeline is not None:
            stamp = timeline.rows[-1][1]
        if history and self.control_ms - stamp > self.max_feedback_gap_ms:
            return self._hold_for_feedback_gap()
        # Receipt-time turns and checked legs share this velocity history
        # with the publisher. Pose deltas only supply its missing axes.
        body_pose = None if receipt_only and history else odom.get("motion_pose")
        lateral_bias = odom.get("lateral_pose_bias", 0.) if body_pose is None else 0.
        self.buffered_odom = bool(history)
        if timeline is not None:
            body_pose = None
        if self.poses and ((body_pose is None) != (self.pose_origin is None)
                           or (body_pose is not None and body_pose.frame != self.pose_origin.frame)):
            self.invalidate()
        source = (odom or {}).get("source_sample_id") if self.receipt_only else None
        if timeline is not None:
            hold = self._sync_source_motion(timeline)
            source = self.odom_source
            if hold:
                return hold
        elif self.poses:
            previous = self.poses[-1][0]
            gap = self.max_feedback_gap_ms if self.receipt_only and body_pose is None else ODOM_GAP_MS
            if (self.receipt_only and (self.active or follow_leg or self.near_obstacles.has_cells
                                       or (self.keep_physical_views and not self.use_obstacle_history))
                    and body_pose is None and stamp > previous and history):
                hold = self._integrate_receipt_motion(
                    history, stamp, source, motion, lateral_bias=lateral_bias, gap_speed_bounds=gap_speed_bounds
                    if self.keep_physical_views and not (odom.get("motion_pose") or odom.get("obstacle_pose"))
                    and self.pose_registration is None else None)
                if hold is not None:
                    return hold
                stamp, source, motion = self.poses[-1][0], self.odom_source, self.motion
            else:
                if source is not None and self.odom_source is not None:
                    if source < self.odom_source:
                        return self.invalidate()
                    if source == self.odom_source:
                        if not 0 <= stamp - previous <= gap:
                            return self.invalidate()
                        stamp = previous
                if not 0 <= stamp - previous <= gap:
                    if self.receipt_only and self.active and stamp > previous:
                        return self._hold_for_feedback_gap()
                    self.invalidate()
                elif stamp > previous and body_pose is None:
                    self._integrate_motion(motion, (stamp - previous) / 1000, lateral_bias)
        if body_pose is not None:
            self.pose_origin = self.pose_origin or body_pose
            forward, left, yaw = body_pose.relative_to(self.pose_origin)
            self.pose = (forward, -left, -yaw)
            self.pose_feedback_since_ms = odom["pose_feedback_since_ms"]
        if not self.poses or stamp > self.poses[-1][0]:
            self.poses.append((stamp, self.pose, motion[2]))
        cutoff = min(stamp - MAP_AGE_MS - max_depth_age_ms, history[0][0]) if history else stamp - MAP_AGE_MS - max_depth_age_ms
        trim_velocity_history(self.poses, cutoff)
        self.odom_source = source
        self.motion = motion
        if self.keep_physical_views and self.receipt_only and self.pose_origin is None:
            absolute = odom.get("obstacle_pose") or odom.get("motion_pose")
            if absolute is not None and self.pose_registration is None:
                paired = self._pose_at(absolute.stamp_ms)
                if paired is not None:
                    self.pose_registration = self._relative_near_pose(absolute.stamp_ms, paired), absolute
            if self.pose_registration is not None:
                if absolute is None and history:
                    self.pose_reference_missing = True
                elif absolute is not None and absolute.frame == self.pose_registration[1].frame:
                    self.pose_reference_missing = False
        if self.gap_recheck is not None:
            resumed, expires = self.gap_recheck
            if (capture is None or capture < resumed or self._pose_at(capture) is None
                    or not has_valid_returns((depth or {}).get("map"))):
                return self.hold_for_replan("主动观察：反馈恢复，停车等待新坐标系深度复检")
            if stamp > expires:
                self.gap_recheck = None
        timeout = 2 * SCAN_TIMEOUT_MS if self.receipt_only else SCAN_TIMEOUT_MS
        if self.phase in ("brake", "turn", "return") and stamp - self.start_ms > timeout:
            return self.interrupt("主动观察：观测超时，停车")

        self.current_frame = 0
        if self.receipt_only:
            return self._update_latest(depth, geometry, stamp, max_depth_age_ms,
                                       odom.get("obstacle_pose") or odom.get("motion_pose"))
        if type(capture) is int and 0 < capture - stamp <= ODOM_GAP_MS:
            pending = self.pending_depth
            if pending is not None and pending["capture_ms"] <= stamp:
                self.pending_depth = depth
                depth, capture = pending, pending["capture_ms"]
            else:
                if pending is None:
                    self.pending_depth = depth
                return ScanCommand(reason="主动观察：等待里程计与深度对齐")
        else:
            self.pending_depth = None
        ground = (depth or {}).get("ground")
        if (type(capture) is not int or capture > stamp or not self._depth_usable(depth, capture, stamp, max_depth_age_ms)
                or (ground is None and (geometry.horizontal is None or geometry.vertical is None))
                or not has_valid_returns((depth or {}).get("map"))):
            return self.interrupt()
        if self.views and capture < self.views[-1][0]:
            # Reject out-of-order observations without replacing the map.
            return self.interrupt()
        self.current_frame = capture
        revision = getattr(depth.get("surface_evidence"), "revision", None)
        source, key = depth.get("source_stamp_ns"), depth.get("source_key")
        if self.views and capture == self.views[-1][0]:
            if key == self.view_source_key and source is not None and self.source_frame is not None and source < self.source_frame:
                return self.interrupt()
            if ((source, key) != (self.source_frame, self.view_source_key)
                    or revision is not None and revision is not self._surface_revision):
                grid = self._project_view(depth, geometry)
                self.views[-1] = self._source_view(capture, self.views[-1][1], grid, depth, geometry)
                self.source_frame, self.view_source_key = source, key
                self._surface_revision = revision
            return
        self._surface_revision = revision
        pose = self._pose_at(capture)
        candidate = depth.get("compensation")
        if (pose is None and candidate is not None and self.pose_origin is not None
                and candidate.capture_pose.frame == self.pose_origin.frame):
            forward, left, yaw = candidate.capture_pose.relative_to(self.pose_origin)
            pose = forward, -left, -yaw
        if pose is None:
            self.current_frame = 0
            return self.interrupt()
        grid = self._project_view(depth, geometry)
        self.source_frame, self.view_source_key = source, key
        if not self.use_obstacle_history:
            self.views.clear()
        self.views.append(self._source_view(capture, pose, grid, depth, geometry))

    def _repair_view(self, view, timeline, absolute_history):
        if len(view) < 6 or view[5][1] is None or view[3] is None:
            return None
        stamp, origin = view[5]
        ns = origin.stamp_ns
        old_relative = self.velocity_timeline.at_ns(ns) if self.velocity_timeline else None
        new_relative = timeline.at_ns(ns) if timeline else None
        before = view[8] if len(view) > 8 else old_relative
        after = (new_relative if old_relative is not None and old_relative.frame == origin.frame
                 else capture_pose_at(absolute_history, timeline, ns))
        if (before is None or before.frame != origin.frame or after is None or before.frame != after.frame
                or (old_relative is not None and (new_relative is None or old_relative.frame != new_relative.frame))):
            return None
        coords = view[1] if new_relative is None else (new_relative.x, -new_relative.y, -new_relative.yaw)
        if before == after and coords == view[1]:
            return view
        # Carry the physical grid origin (including any front-camera offset)
        # with its body, without replaying a vote or advancing measurement age.
        f, left, yaw = origin.relative_to(before)
        c, s = math.cos(after.yaw), math.sin(after.yaw)
        corrected = replace(after, x=after.x + c*f - s*left, y=after.y + s*f + c*left, yaw=after.yaw + yaw)
        empty = frozen_mask(np.zeros_like(view[3]))
        # Earlier floor/clearing votes cannot be transported after a change in
        # registration. Preserve measured obstacles at their corrected origin.
        return (view[0], coords, empty, view[3], empty, (stamp, corrected),
                view[6] if len(view) > 6 else view[3], view[7] if len(view) > 7 else None, after)

    def invalidate_registration(self, timeline=None, absolute_history=()):
        retained = []

        def repaired(views):
            result = []
            for view in views:
                new = self._repair_view(view, timeline, absolute_history)
                if new is not None:
                    result.append(new)
                elif view[3] is not None and view[3].any():
                    retained.append(view[5][0] if len(view) > 5 else view[0])
            return result

        self.views = deque(repaired(self.views), maxlen=self.views.maxlen)
        self.registered_history = tuple(repaired(self.registered_history))
        # The projection time is when a fused blind cell was most recently
        # displayed. Only its original observation can date an unresolved hit.
        memories = self.near_obstacles, self.obstacles
        for memory in memories:
            occupied = set(memory.cells)
            if memory.free_cells is not None:
                rolling = np.argwhere(memory.free_cells == OCCUPIED) + memory.free_center - FREE_MEMORY_RADIUS_CELLS
                occupied.update(map(tuple, rolling))
            if not occupied.issubset(memory.observed_ms):
                self.unregistered_obstacles += (memory,)
                retained.append(math.inf)
            retained.extend(memory.observed_ms[cell] for cell in occupied if cell in memory.observed_ms)
        for pose, cells in self.historical_layers:
            # project_history also carries the newest raw mask separately
            # from the fused world-cell squares. Each has its own source age.
            if isinstance(cells, ObstacleSquares):
                if self.obstacles.has_occupied or not len(cells.centers):
                    continue
            elif not cells.any():
                continue
            retained.append(pose.stamp_ms if pose is not None else math.inf)
        if not self.near_obstacles.has_occupied:
            near = self.near_projection
            if ((near.hits is not None and near.hits.any())
                    or (near.squares is not None and len(near.squares.centers))):
                retained.append(near.stamp_ms or math.inf)
        if retained:
            self.correction_hold_until = max(self.correction_hold_until, max(retained) + MAP_AGE_MS)
        self.historical_layers = ()
        self.observed_vantages = deque(maxlen=self.observed_vantages.maxlen)
        self.observed_world = deque(maxlen=self.observed_world.maxlen)
        self.near_obstacles, self.obstacles = ObservedObstacles(), ObservedObstacles()
        self.near_projection = NearProjection()
        self.historical_hits = self.near_free = self.historical_free = None
        self._pending_projection = self._fused_view = self._physical_views = self._occlusion_view = None
        self.pose_registration = self.observation_pose = self.turn_sweep = None
        self.result_frame = self.current_frame = self.side_frame = 0
        self.dwa_view = self.advance_origin = None

    def _sync_source_motion(self, timeline, *, registration_changed=False, absolute_history=()):
        """Install source-knot poses atomically, even if a consumed endpoint did not advance."""
        old = self.velocity_timeline
        end = timeline.poses[-1]
        changed = old is not None and (old.revision != timeline.revision or old.epoch != timeline.epoch)
        if changed or registration_changed:
            self.invalidate_registration(timeline, absolute_history)
        if self.motion_frame != end.frame[1]:
            self.motion_frame = end.frame[1]
        self.velocity_timeline = timeline
        self.poses = deque(((p.stamp_ms, (p.x, -p.y, -p.yaw), row[2][2])
                            for p, row in zip(timeline.poses, timeline.rows)
                            if p.frame == end.frame and row[2] is not None))
        self.odom_source, self.motion = timeline.rows[-1][1:]
        if not self.poses or self.motion is None:
            return self._hold_for_feedback_gap()
        self.pose = self.poses[-1][1]
        if changed and self.active:
            return self.hold_for_replan("主动观察：位姿配准已更新，停车复检")
        if self.correction_hold_until and self.control_ms <= self.correction_hold_until:
            return self.hold_for_replan("主动观察：等待旧近障观测退出配准窗口")
        if self.phase == "turn" and not self.issued_yaw and old is not None:
            tolerance = self.odom_linear_tolerance_mps
            rates = (row[2] for row in timeline.rows if row[2] is not None and row[1] > old.rows[-1][1])
            if any((vx < -tolerance or abs(vy) > tolerance if self.advance_m is not None
                    else math.hypot(vx, vy) > tolerance) for vx, vy, _ in rates):
                return self.hold_for_replan("主动观察：检测到平移，停车后重规划", retry_scan=False)

    def _integrate_motion(self, motion, dt, lateral_bias=0.):
        vx, vy, wz = motion
        vy -= lateral_bias
        forward, right, heading = self.pose
        mid = heading - .5 * wz * dt
        self.pose = (forward + dt * (vx * math.cos(mid) + vy * math.sin(mid)),
                     right + dt * (vx * math.sin(mid) - vy * math.cos(mid)),
                     heading - dt * wz)

    def _integrate_receipt_motion(self, history, stamp, source, motion, *, lateral_bias=0., gap_speed_bounds=None):
        # The control timer may run late while odometry is still arriving.
        # Validate the entire sample sequence before integrating any of it.
        previous = self.poses[-1][0]
        samples = [sample for sample in history if previous < sample[0] <= stamp]
        if not samples or samples[-1] != (stamp, source, motion):
            gap_speed_bounds = None
        if not samples or samples[-1][0] != stamp:
            samples.append((stamp, source, motion))
        last_stamp, last_source, last_motion = previous, self.odom_source, self.motion
        intervals = []
        for received, identity, velocity in samples:
            if velocity is None:
                if self.keep_physical_views:
                    return self._hold_for_feedback_gap("主动观察：运动反馈暂不可用，停车后重规划")
                hold = self.hold_for_replan("主动观察：运动反馈暂不可用，停车后重规划")
                self.poses.clear()
                return hold
            if identity is not None and last_source is not None:
                if identity < last_source:
                    return self.invalidate()
                if identity == last_source:
                    if received - last_stamp > self.max_feedback_gap_ms:
                        return self.invalidate()
                    continue
                # Both identities are producer stamp_ms values. Their elapsed
                # time also detects outages hidden by delivery in a batch.
                if identity - last_source > self.max_feedback_gap_ms:
                    if gap_speed_bounds is not None and received - last_stamp > self.max_feedback_gap_ms:
                        return self._hold_for_short_gap(samples, gap_speed_bounds)
                    return self._hold_for_feedback_gap()
            if not 0 <= received - last_stamp <= self.max_feedback_gap_ms:
                return self._hold_for_feedback_gap()
            intervals.append((received, velocity, (received - last_stamp) / 1000))
            last_stamp, last_source, last_motion = received, identity, velocity
        for received, velocity, dt in intervals:
            # Two newer producer samples can share a millisecond of receipt.
            if dt:
                self._integrate_motion(velocity, dt, lateral_bias)
                self.poses.append((received, self.pose, velocity[2]))
        if intervals:
            self.odom_source, self.motion = last_source, last_motion
        tolerance = self.odom_linear_tolerance_mps
        if self.phase == "turn" and not self.issued_yaw and any(
                (vx < -tolerance or abs(vy) > tolerance if self.advance_m is not None
                 else math.hypot(vx, vy) > tolerance) for _, (vx, vy, _), _ in intervals):
            return self.hold_for_replan("主动观察：检测到平移，停车后重规划", retry_scan=False)

    def _hold_for_short_gap(self, samples, speed_bounds):
        previous, source = self.poses[-1][0], self.odom_source
        stamp, identity, motion = samples[-1]
        memory = self.near_obstacles
        if (source is None or identity is None or self.obstacles.has_cells
                or (memory.has_cells and memory.frame != ("navi_relative", self.motion_frame))
                or (self.near_projection.origin is not None and not memory.has_occupied)):
            return self._hold_for_feedback_gap()
        elapsed = max(stamp - previous, identity - source)
        if elapsed > 2 * self.max_feedback_gap_ms:
            return self._hold_for_feedback_gap()
        for received, sample_id, velocity in samples:
            if (sample_id is None or not (previous < received and source < sample_id) or velocity is None
                    or not all(abs(v) <= limit for v, limit in zip(velocity, speed_bounds))):
                return self._hold_for_feedback_gap()
            previous, source = received, sample_id
        if not all(abs(v) <= limit for v, limit in zip(self.motion, speed_bounds)):
            return self._hold_for_feedback_gap()
        frame = object()
        seconds = elapsed / 1000
        vx, vy, wz = speed_bounds
        turn = seconds * wz
        c, s = abs(math.cos(self.pose[2])), abs(math.sin(self.pose[2]))
        # During the gap each body axis can rotate by at most wz*t. Integrate
        # that rotation's additional contribution to each world velocity bound.
        speed = math.hypot(vx, vy)
        travel = seconds * np.minimum(speed, np.array((vx*c + vy*s, vx*s + vy*c)) + .5 * turn * speed)
        carried = memory.after_velocity_gap(("navi_relative", frame), (self.pose[0], -self.pose[1]), travel, turn)
        hold = self._hold_for_feedback_gap()
        if carried is not None:
            # Keep the last numeric pivot only as the centre of the uncertainty
            # envelope. No pose or exposure inside the outage can be interpolated.
            self.motion_frame = frame
            self.near_obstacles = carried
            self.poses.append((stamp, self.pose, motion[2]))
            self.odom_source, self.motion = identity, motion
            prior_views = (*self.registered_history, *self.views)
            expires = max(((v[5][0] if len(v) > 5 else v[0]) + MAP_AGE_MS for v in prior_views), default=stamp)
            self.gap_recheck = stamp, expires
        return hold

    def _hold_for_feedback_gap(self, reason="主动观察：运动反馈间隔过长，停车后重规划"):
        hold = self.hold_for_replan(reason)
        self.dwa_failures, self.dwa_view = 0, None
        self.motion_frame = object()
        self.pose_registration = None
        self.pose_reference_missing = False
        self.poses.clear()
        return hold

    def sync_buffered_motion(self, history, now_ms):
        """Consume every feedback sample since the copied control pose."""
        if isinstance(history, VelocityTimeline):
            self.control_ms = now_ms
            if not history.rows or not 0 <= now_ms - history.rows[-1][1] <= self.max_feedback_gap_ms:
                return "主动观察：运动反馈间隔过长，停车后重规划", True
            hold = self._sync_source_motion(history)
            return (hold.reason, True) if hold is not None else None
        if not history or not 0 <= now_ms - history[-1][0] <= self.max_feedback_gap_ms:
            return "主动观察：运动反馈间隔过长，停车后重规划", True
        stamp, source, motion = history[-1]
        previous = self.poses[-1][0]
        if motion is None or stamp < previous:
            return "主动观察：运动反馈暂不可用，停车后重规划", True
        if stamp > previous:
            hold = self._integrate_receipt_motion(history, stamp, source, motion)
            if hold is not None:
                return hold.reason, True
        if now_ms - self.poses[-1][0] > self.max_feedback_gap_ms:
            return "主动观察：运动反馈间隔过长，停车后重规划", True
        return None

    def check_turn_feedback(self, history, now_ms, max_yaw):
        """Check a copy of the approved turn from the velocity timer."""
        consumed = self.poses[-1][0] if self.poses else 0
        stop = self.sync_buffered_motion(history, now_ms)
        if stop is not None:
            return stop
        motion = self.motion if isinstance(history, VelocityTimeline) else history[-1][2]
        error = self.origin[2] + self.directions[0] * self.turn_angle - self.pose[2]
        rows = history.rows if isinstance(history, VelocityTimeline) else ()
        if abs(motion[2]) > max_yaw + .10 or any(
                abs(twist[2]) > max_yaw + .10 for _, t, twist in rows if t > consumed and twist is not None):
            return TURN_SPEED_REDUCTION, False
        if abs(error) <= ANGLE_TOLERANCE or self.turn_yaw * error > 0:
            return "主动观察：达到转角，停车等待速度反馈", False
        if motion[2] * math.copysign(1., error) > STILL_YAW:
            return "主动观察：等待反向转动停止", False
        checked = self.turn_sweep
        if checked.twists is not None:
            clear = checked.clear_motion(self.pose, motion)
        else:
            translation = self._turn_translation(checked.horizon, motion)
            translation += math.dist(self.pose[:2], checked.pose[:2])
            clear = self.clear_sweep(checked.geometry, checked.half_width, translation, occupied=checked.occupied)
        if not clear:
            return "主动观察：转身扫掠区有障碍，停车后重规划", True
        return None

    def reduce_turn_speed(self, limit, measured):
        self.turn_rate_scale = min(self.turn_rate_scale, .8, limit / max(limit, abs(measured), 1e-6))
        self.turn_until_ms = 0

    def _update_latest(self, depth, geometry, stamp, max_depth_age_ms, anchor=None):
        # Keep callback identity separate from the time of the camera geometry.
        frame = observation_ms(depth, geometry_ms(depth))
        source = (depth or {}).get("source_stamp_ns")
        if type(source) is not int or source <= 0:
            source = None
        key = (depth or {}).get("source_key")
        if source is not None and self.source_frame is not None and key == self.view_source_key and self.views:
            if source < self.source_frame:
                return self.invalidate()
            if source == self.source_frame:
                if frame != self.views[-1][0] and stamp - self.views[-1][0] > max_depth_age_ms:
                    return self.interrupt("主动观察：收到过期的重复深度帧，停车")
                frame = self.views[-1][0]
        ground = (depth or {}).get("ground")
        if (type(frame) is not int or not self._depth_usable(depth, frame, stamp, max_depth_age_ms)
                or (ground is None and (geometry.horizontal is None or geometry.vertical is None))
                or not has_valid_returns((depth or {}).get("map"))):
            if self.active and not self.command_only:
                return self.pause_for_depth(self.control_ms or stamp)
            return self.interrupt()
        if self.turn_depth_paused:
            if ((self.source_frame is not None and source is None)
                    or (self.views and frame <= self.views[-1][0])):
                return ScanCommand(reason=DEPTH_RECHECK_HOLD)
            self.turn_depth_paused = False
        self.current_frame = frame
        revision = getattr(depth.get("surface_evidence"), "revision", None)
        if self.views and self.views[-1][0] == frame:
            if ((source, key) != (self.source_frame, self.view_source_key)
                    or revision is not None and revision is not self._surface_revision):
                self._pending_projection = (depth, geometry, anchor)
                self.views[-1] = (frame, self.views[-1][1], None, None)
                self.source_frame, self.view_source_key = source, key
                self._surface_revision = revision
            return
        self._surface_revision = revision
        # Only the latest receipt-time view can contribute to the grid.
        # Project it when a turn or local plan needs it.
        self._pending_projection = (depth, geometry, anchor)
        self.source_frame, self.view_source_key = source, key
        if self.use_obstacle_history and self.keep_physical_views and self.views:
            previous = self.views[-1]
            if len(previous) > 5 and previous[5][1] is not None:
                self.registered_history = tuple(v for v in (*self.registered_history, previous)
                                                if frame - v[5][0] <= MAP_AGE_MS)[-40:]
        self.views.clear()
        coords = self._pose_at(geometry_ms(depth, frame)) if self.velocity_timeline is not None else None
        self.views.append((frame, coords if coords is not None else self.pose, None, None))

    def observe_single(self, depth, geometry, max_depth_age_ms, now_ms):
        """Use the latest single view, preserving the receipt of repeated frames."""
        if not self.receipt_only:
            self.invalidate()
            self.receipt_only = True
        self.command_only = True
        self.single_control_ms = now_ms
        self.current_frame = 0
        self.single_depth_ms = 0
        frame = (depth or {}).get("frame_id")
        source = (depth or {}).get("source_stamp_ns")
        if type(source) is int and self.single_source_id is not None:
            if source < self.single_source_id:
                return self.interrupt()
            if source == self.single_source_id:
                frame = self.single_source_received_ms
        if type(frame) is not int or not 0 <= now_ms - frame <= max_depth_age_ms:
            return self.interrupt()
        if type(source) is int:
            self.single_source_id, self.single_source_received_ms = source, frame
        self.single_depth_ms = frame
        return self._update_latest(dict(depth, frame_id=frame), geometry, now_ms, max_depth_age_ms)

    def _pose_at(self, stamp):
        if self.velocity_timeline is not None:
            pose = self.velocity_timeline.at(stamp)
            if pose is None or pose.frame != ("navi_relative", self.motion_frame):
                return None
            return pose.x, -pose.y, -pose.yaw
        return relative_pose_at(self.poses, stamp)

    def _near_pose(self, pose):
        memory = self.near_obstacles
        if pose is not None and (not memory.has_cells or pose.frame == memory.frame):
            self.near_odom_reference = (self.motion_frame, self.pose, pose)
            return pose
        if not self.poses or self.command_only:
            return None
        relative_frame = ("navi_relative", self.motion_frame)
        if not memory.has_cells or memory.frame == relative_frame:
            return self._relative_near_pose(self.poses[-1][0], self.pose)
        reference = self.near_odom_reference
        if reference is None or reference[0] is not self.motion_frame:
            return None
        # Continue in the same local frame with measured relative motion when
        # the separately sampled body pose is late.
        _, start, anchor = reference
        df, dr = self.pose[0] - start[0], self.pose[1] - start[1]
        angle = anchor.yaw + start[2]
        c, s = math.cos(angle), math.sin(angle)
        return PlanarPose(self.poses[-1][0], anchor.frame, anchor.x + c * df + s * dr,
                          anchor.y + s * df - c * dr, anchor.yaw + start[2] - self.pose[2])

    def _relative_near_pose(self, stamp, coords):
        forward, right, yaw = coords
        return PlanarPose(stamp, ("navi_relative", self.motion_frame), forward, -right, -yaw)

    @staticmethod
    def _footprint_origin(pose, geometry):
        # Camera-relative cells start at the chassis front in fallback mode.
        if not geometry.camera_approx:
            return pose
        offset = geometry.lens_front_offset
        return replace(pose, x=pose.x + offset * math.cos(pose.yaw),
                       y=pose.y + offset * math.sin(pose.yaw))

    @property
    def near_hits(self):
        return self.near_projection.hits

    @property
    def near_squares(self):
        return self.near_projection.squares

    @property
    def near_revision(self):
        return self.near_projection.stamp_ms

    @property
    def near_projection_pose(self):
        return self.near_projection.origin

    def update_near_obstacles(self, depth, geometry, pose, half_width, lookahead, *, approaching, include_sides=True):
        memory = self.near_obstacles
        pose = self._near_pose(pose)
        if pose is None:
            self.near_free = None
            # Occupancy outside the last projection is still a blind hazard
            # if the relative frame was lost.
            if (self.keep_physical_views and memory.frame and memory.frame[0] == "navi_relative"
                    and memory.frame != ("navi_relative", self.motion_frame) and memory.has_occupied):
                return ScanCommand(reason="主动观察：近障缺少同坐标系位姿，停车等待重新配准")
            return
        capture = (depth or {}).get("obstacle_capture_pose")
        if (self.views and self.current_frame > memory.last_source
                and depth is not None and not depth.get("pose_epoch_mismatch") and self.matches_route_view(depth)):
            if pose.frame == ("navi_relative", self.motion_frame):
                # With velocity-only odometry, use capture time when it can
                # be paired, or the same host receipt timeline as odometry.
                stamp = geometry_ms(depth, self.current_frame)
                coords = self._pose_at(stamp)
                capture = self._relative_near_pose(stamp, coords) if coords is not None else None
            source_id = depth.get("source_stamp_ns") or self.source_frame or depth.get("capture_ms")
            if (capture is not None and capture.frame == pose.frame
                    and (source_id is not None or not self.keep_physical_views)):
                if self._pending_projection is not None:
                    self.observed_grid()
                _, _, free, occupied, *evidence = self.views[-1]
                clear = evidence[0] if evidence else free
                capture = self._footprint_origin(capture, geometry)
                memory.last_source = self.current_frame
                memory.keep_blind_near = (self.keep_physical_views and not geometry.camera_approx
                                          and depth.get("body_from_optical") is not None and bool(depth.get("capture_ms")))
                selected = None
                if approaching:
                    front = occupied & (FORWARD > 0.) & (FORWARD <= lookahead) & (abs(RIGHT) <= half_width)
                    if front.any():
                        nearest = FORWARD[front].min()
                        selected = front & (FORWARD <= nearest + 2 * RESOLUTION)
                if self.keep_physical_views and include_sides:
                    # Side faces leave the front field of view during a detour.
                    # Accumulate the same multi-exposure votes for nearby faces
                    # outside the straight corridor, with the existing clear rule.
                    nearby = occupied & (FORWARD**2 + RIGHT**2 <= CAMERA_OCCUPANCY_MEMORY_RANGE_M**2)
                    selected = nearby if selected is None else selected | nearby
                if selected is not None and len(evidence) > 2 and evidence[2] is not None:
                    selected = selected & evidence[2]
                memory.remember_view(capture, free, occupied, remember_occupied=selected,
                                     rolling_range=CAMERA_OCCUPANCY_MEMORY_RANGE_M, clear=clear,
                                     physical_support=self.keep_physical_views,
                                     ambiguous=evidence[3] if len(evidence) > 3 else None,
                                     source_id=source_id)
        origin = self._footprint_origin(pose, geometry)
        hits, squares = memory.project(origin, include_squares=True)
        self.near_free = memory.project_free(origin)
        hits = hits if hits is not None and hits.any() else None
        occupied_origin = origin if hits is not None or squares is not None else None
        self.near_projection = NearProjection(hits, squares, occupied_origin, pose.stamp_ms)

    def memory_recheck(self):
        """Choose a nearby retained side face that the latest exposure did not confirm."""
        memory = self.near_obstacles
        pose = self.near_projection.origin
        if not memory.cell_sources or pose is None or pose.frame != memory.frame:
            return None
        cells = np.asarray(list(memory.cell_sources))
        rows, cols = memory._local_coordinates(pose, cells)
        latest = (memory.last_vote_source if self.current_frame and memory.last_source == self.current_frame
                  and memory.last_vote_source
                  else self.source_frame if self.source_frame is not None else self.current_frame)
        for i in np.argsort((rows - START[0])**2 + (cols - START[1])**2):
            forward, right = ((rows[i] - START[0]) * RESOLUTION, (cols[i] - START[1]) * RESOLUTION)
            if math.hypot(forward, right) > CAMERA_OCCUPANCY_MEMORY_RANGE_M:
                break
            source, capture, count = memory.cell_sources[tuple(cells[i])]
            if source != latest and forward >= 0. and abs(right) >= RESOLUTION:
                return dict(forward_m=float(forward), right_m=float(right), source_id=source,
                            source_pose=(capture.x, capture.y, capture.yaw), supporting_views=count)
        return None

    def project_history(self, pose, *, current=None, capture_pose=None):
        """Keep each occupied layer's grid origin alongside the combined routing mask."""
        projected, squares = self.obstacles.project(pose, include_squares=True)
        if squares is not None:
            squares.centers.setflags(write=False)
        if current is not None:
            current = frozen_mask(current)
        self.historical_layers = tuple((origin, hits) for origin, hits in
                                       ((pose, squares), (capture_pose, current)) if hits is not None)
        self.historical_hits = projected
        if current is not None:
            self.historical_hits = current if projected is None else projected | current

    @property
    def remembered_hits(self):
        if self.near_hits is None:
            return self.historical_hits
        if self.historical_hits is None:
            return self.near_hits
        return self.historical_hits | self.near_hits

    def grid(self, *, include_near=True):
        measured = self.observed_grid()
        free, hits = measured
        remembered = self.remembered_hits if include_near else self.historical_hits
        if self.near_free is not None:
            free = free | self.near_free
        if self.historical_free is not None:
            free = free | self.historical_free
        if remembered is not None:
            hits = hits | remembered
        ambiguous = getattr(measured, "ambiguous", None)
        if ambiguous is not None:
            free = free & ~ambiguous
        return free & ~hits, hits

    def near_motion_hits(self, geometry, half_width, horizon, velocities):
        occupied = self.near_squares if self.near_squares is not None else self.near_hits
        age = max(0, self.control_ms - self.near_revision) / 1000
        padding = age * max(math.hypot(vx, vy) for vx, vy, _ in velocities)
        return motion_sweep_hits(occupied, geometry, half_width, horizon, velocities, padding=padding)

    def occlusion(self, geometry):
        """Use the newest raw view so remembered hits cannot cast new shadows."""
        frame = self.views[-1]
        cached = self._occlusion_view
        if cached is None or cached[0] is not frame or cached[1] is not geometry:
            self._occlusion_view = (frame, geometry, occluded_cells(frame[2], frame[3], geometry))
        return self._occlusion_view[2]

    @staticmethod
    def _project_view(depth, geometry):
        if depth.get("grid_projection") is not None:
            return project_observation(depth, geometry)
        return observe(depth["map"], geometry, RIGHT, FORWARD, RESOLUTION, depth.get("surface_evidence"))

    def _source_view(self, stamp, coords, grid, depth, geometry, anchor=None):
        grid = frozen_grid(grid)
        free, occupied = grid
        clear = grid.confirmed_free
        capture_ms = geometry_ms(depth, stamp)
        capture = (depth.get("obstacle_driver_pose") if depth.get("obstacle_driver_ms") and not depth.get("capture_ms")
                   else depth.get("obstacle_capture_pose"))
        if capture is None and self.keep_physical_views and not depth.get("pose_epoch_mismatch"):
            if not self.receipt_only:
                capture = self._body_pose_at(capture_ms, coords, self.pose_origin)
            elif not self.command_only and (depth.get("receipt_timed") or depth.get("capture_ms")):
                # Use contiguous measured relative motion at the frame's
                # registration time when no absolute pose is available.
                paired = self._pose_at(capture_ms)
                if paired is not None:
                    if anchor is None:
                        capture = self._relative_near_pose(capture_ms, paired)
                    else:
                        reference = self._pose_at(anchor.stamp_ms)
                        if reference is not None:
                            source = self._relative_near_pose(capture_ms, paired)
                            baseline = self._relative_near_pose(anchor.stamp_ms, reference)
                            f, left, yaw = source.relative_to(baseline)
                            capture = self._body_pose_at(capture_ms, (f, -left, -yaw), anchor)
        origin = self._footprint_origin(capture, geometry) if capture is not None else None
        return stamp, coords, free, occupied, clear, (capture_ms, origin), grid.rememberable, grid.ambiguous, capture

    def _body_pose_at(self, stamp, coords, origin):
        if origin is None:
            return self._relative_near_pose(stamp, coords)
        forward, right, yaw = coords
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        return PlanarPose(stamp, origin.frame, origin.x + c*forward + s*right,
                          origin.y + s*forward - c*right, origin.yaw - yaw)

    def observed_grid(self):
        """Reproject nearby views. Occupation wins, and free cells need support."""
        if self.receipt_only:
            if self._pending_projection is not None:
                frame, pose = self.views[-1][:2]
                depth, geometry, anchor = self._pending_projection
                grid = self._project_view(depth, geometry)
                self.views[-1] = self._source_view(frame, pose, grid, depth, geometry, anchor)
                self._pending_projection = None
            view = self.views[-1]
            if len(view) > 7:
                return DepthGrid(view[2], view[3], view[4], view[6], view[7])
            return view[2:4]
        stamp = self.poses[-1][0]
        latest = self.views[-1] if self.views else None
        if self._fused_view is not None:
            last_view, pose, fused_at, expires, grid = self._fused_view
            if latest is last_view and self.pose == pose and fused_at <= stamp < expires:
                return grid
        free = np.zeros(SHAPE, dtype=bool)
        occupied = np.zeros_like(free)
        ambiguous = np.zeros_like(free)
        expires = math.inf
        forward, right, yaw = self.pose
        for capture, (before_f, before_r, before_yaw), view_free, view_occupied, *evidence in self.views:
            if stamp - capture > MAP_AGE_MS:
                continue
            expires = min(expires, capture + MAP_AGE_MS + 1)
            df, dr = forward - before_f, right - before_r
            offset_f = df * math.cos(before_yaw) + dr * math.sin(before_yaw)
            offset_r = -df * math.sin(before_yaw) + dr * math.cos(before_yaw)
            delta = yaw - before_yaw
            row = (FORWARD * math.cos(delta) - RIGHT * math.sin(delta) + offset_f) / RESOLUTION + START[0]
            col = (FORWARD * math.sin(delta) + RIGHT * math.cos(delta) + offset_r) / RESOLUTION + START[1]
            row, col = np.round(row, 7), np.round(col, 7)
            view_clear = evidence[0] if evidence else view_free
            # One lookup carries the projected evidence. Border cells are neither
            # confirmed nor visible and cannot contribute an occupied hit.
            votes = np.empty((SHAPE[0] + 1, SHAPE[1] + 1), dtype=np.uint8)
            votes[0] = votes[:, 0] = 3
            votes[1:, 1:] = ((~view_clear).astype(np.uint8)
                             | ((~view_free).astype(np.uint8) << 1)
                             | (view_occupied.astype(np.uint8) << 2))
            if len(evidence) > 3 and evidence[3] is not None:
                votes[1:, 1:] |= evidence[3].astype(np.uint8) << 3

            def neighbours(axis, size):
                pair = np.array((np.floor(axis), np.ceil(axis)), dtype=int)
                return np.where((pair >= 0) & (pair < size), pair + 1, 0)

            y0, y1 = neighbours(row, SHAPE[0])
            x0, x1 = neighbours(col, SHAPE[1])
            combined = votes[y0, x0] | votes[y0, x1] | votes[y1, x0] | votes[y1, x1]
            confirmed = (combined & 1) == 0
            visible = (combined & 2) == 0
            projected_hits = (combined & 4) != 0
            occupied = (occupied & ~confirmed) | projected_hits
            projected_ambiguous = (combined & 8) != 0
            ambiguous = (ambiguous & ~visible & ~projected_hits) | projected_ambiguous
            free = (free | visible) & ~projected_hits & ~ambiguous
        free &= ~occupied
        grid = DepthGrid(free, occupied, free, ambiguous=ambiguous)
        self._fused_view = (latest, self.pose, stamp, expires, grid)
        return grid

    def discard_obstacle_history(self):
        self.obstacles = ObservedObstacles()
        self.near_obstacles = ObservedObstacles()
        self.near_projection = NearProjection()
        self.near_free = self.historical_free = self.historical_hits = None
        self.historical_layers = self.registered_history = ()
        self._fused_view = self._physical_views = None
        self.gap_recheck = None
        while len(self.views) > 1:
            self.views.popleft()

    def matches_route_view(self, depth):
        """Match the route's depth image to the projected observation."""
        if not self.current_frame:
            return False
        source = depth.get("source_stamp_ns")
        if (source, depth.get("source_key")) != (self.source_frame, self.view_source_key):
            return False
        if not self.receipt_only:
            return self.current_frame == depth.get("capture_ms")
        if source is not None:
            return True
        return self.current_frame == depth.get("frame_id")

    @staticmethod
    def _same_vantage(left, right):
        return (left.frame == right.frame and math.hypot(left.x - right.x, left.y - right.y) <= .18
                and abs(math.remainder(left.yaw - right.yaw, math.tau)) <= ANGLE / 2)

    def record_observation(self, pose):
        if not any(self._same_vantage(pose, view) for view in self.observed_world):
            self.observed_world.append(pose)

    def _already_observed(self, origin, angle):
        if self.observation_pose is not None:
            pose = self.observation_pose
            f, r = origin[0] - self.pose[0], origin[1] - self.pose[1]
            rotation = pose.yaw + self.pose[2]
            c, s = math.cos(rotation), math.sin(rotation)
            goal = replace(pose, x=pose.x + c*f + s*r, y=pose.y + s*f - c*r,
                           yaw=rotation - origin[2] - angle)
            if any(self._same_vantage(goal, view) for view in self.observed_world):
                return True
        return any(math.dist(origin[:2], view[:2]) <= .18
                   and abs(math.remainder(origin[2] + angle - view[2], math.tau)) <= ANGLE / 2
                   for view in self.observed_vantages)

    def retry_route(self, interval_ms):
        """Release an exhausted route search once per newer depth and budget interval."""
        frame = self.source_frame if self.source_frame is not None else self.current_frame
        if (self.active or not self.exhausted or not self.current_frame
                or (self.route_retry_frame is not None and frame - self.route_retry_frame < max(1, interval_ms))):
            return False
        self.route_retry_frame = frame
        self.rerouted = False
        return True

    def new_dwa_view(self):
        """Consume one distinct projected observation for recovery decisions."""
        source = self.source_frame
        key = (("source", source) if type(source) is int and source > 0
               else ("receipt" if self.receipt_only else "capture", self.current_frame))
        if self.dwa_view and key[0] == self.dwa_view[0] and key[1] <= self.dwa_view[1]:
            return False
        if self.dwa_view and key[0] != self.dwa_view[0]:
            self.dwa_failures = 0
        self.dwa_view = key
        return True

    def retire_motion(self):
        """Release an observation or leg while retaining its aligned evidence."""
        self.phase = "idle"
        self.attempted = self.exhausted = self.issued_yaw = False
        self.route_segment = self.occluded_route = self.rerouted = self.retry_after_hold = False
        self.result_frame = self.side_frame = self.dwa_failures = 0
        self.advance_m = self.advance_origin = self.route_retry_frame = None
        self.advance_commanded_m = 0.
        self.directions = ()
        self.origin_set = self.turn_depth_paused = False
        self.turn_until_ms = self.turn_feedback_ms = 0
        self.turn_stop_ms = self.turn_sweep = None
        self.turn_yaw = 0.

    def begin(self, directions, *, advance_m=None, turn_angle=ANGLE, route_segment=False,
              reroute=False, occluded_route=False):
        if not self.current_frame or (self.attempted and not reroute) or (reroute and self.rerouted):
            return False
        if not route_segment and not self.command_only:
            directions = tuple(side for side in directions
                               if not self._already_observed(self.pose, side * turn_angle))
        if not directions:
            return False
        if reroute:
            self.rerouted = True
            self.side_frame = 0
        self.new_dwa_view()
        self.directions = directions
        self.turn_angle = turn_angle
        self.route_segment = route_segment
        self.occluded_route = occluded_route
        self.advance_m, self.advance_origin, self.advance_commanded_m = advance_m, None, 0.
        self.attempted = True
        if not reroute:
            self.exhausted = False
        self.phase = "brake"
        self.origin_set = False
        self.turn_sweep = None
        self.turn_rate_scale = 1.
        self.start_ms = self.single_control_ms if self.command_only else self.poses[-1][0]
        self.still_since = self.start_ms
        self.timed_phase_s = self.timed_total_s = self.timed_turn_s = 0.
        self.timed_heading = 0.
        return True

    def try_other_side(self):
        self.directions = self.directions[1:]
        if not self.route_segment and not self.command_only:
            origin = self.origin if self.origin_set else self.pose
            self.directions = tuple(side for side in self.directions
                                    if not self._already_observed(origin, side * ANGLE))
        if self.directions:
            self.turn_angle = ANGLE
            self.phase = "brake"
            self.still_since = self.single_control_ms if self.command_only else self.poses[-1][0]
            self.timed_phase_s = self.timed_turn_s = 0.
        else:
            self.exhaust()
        return self.active

    def exhaust(self):
        """Finish a normal search whose candidate corridors were blocked."""
        self.issued_yaw = False
        self.interrupt()
        self.attempted = self.exhausted = True
        self.result_frame = 0

    def finish(self):
        self.result_frame = self.current_frame if self.route_segment else self.side_frame
        if self.route_segment:
            self.attempted = self.exhausted
            self.rerouted = False
        self.phase = "idle"

    def command(self, geometry, half_width, yaw_rate, watchdog_ms, obs_age_ms=500, *,
                min_yaw_rate=0., now_ms=None, tick_s=.1, previous_yaw=None, control_period_s=None,
                previous_command_s=None, yaw_limits=None, previous_linear=None, forward_limit=0.,
                min_forward_speed=0., min_moving_yaw=0., check_motion=None):
        if not self.active or self.ready:
            return ScanCommand()
        if self.command_only:
            if previous_yaw is not None and self.timed_turn_s:
                covered = min(tick_s, watchdog_ms / 1000) if previous_command_s is None else previous_command_s
                self.timed_heading -= previous_yaw * covered
            return self._timed_command(geometry, half_width, yaw_rate, watchdog_ms,
                                       obs_age_ms, min_yaw_rate, tick_s, previous_yaw is not None, yaw_limits)
        stamp = self.poses[-1][0]
        translating = math.hypot(*self.motion[:2]) > self.odom_linear_tolerance_mps
        if not self.current_frame:
            return self.interrupt("主动观察：观测超时，停车")
        directional = (previous_linear is not None and self.advance_m is not None
                       and self.motion[0] >= -self.odom_linear_tolerance_mps
                       and abs(self.motion[1]) <= self.odom_linear_tolerance_mps)
        rolling = directional and max(previous_linear, self.motion[0]) > STILL_LINEAR
        rolling_start = rolling and self.phase == "brake"
        if self.phase == "brake":
            yaw_to_settle = (self.motion[2] * self.directions[0] > STILL_YAW if rolling_start
                             else abs(self.motion[2]) > STILL_YAW)
            if ((translating and not rolling_start) or yaw_to_settle
                    or (self.pose_origin is not None and self.pose_feedback_since_ms < self.still_since)):
                return ScanCommand(reason="主动观察：等待底盘停稳")
            if not self.origin_set:
                self.origin, self.origin_set = self.pose, True
            self.still_since = stamp
            self.turn_progress_heading = self.pose[2]
            self.phase = "turn"
            if not rolling_start:
                return ScanCommand(reason="主动观察：确认底盘已停稳")
        # A released straight segment legitimately leaves the turn origin. A
        # replan hold after it must settle and replan, not lock on that travel.
        turning = (self.issued_yaw or rolling) and self.phase in ("turn", "return")
        if (self.phase != "brake_for_replan" and (not turning or self.turn_stop_ms is not None)
                and self.origin_set and self.advance_origin is None
                and math.dist(self.pose[:2], self.origin[:2]) > .18):
            return self.interrupt("主动观察：检测到平移，停车")
        if (self.receipt_only and translating and self.phase != "brake_for_replan"
                and not turning):
            return self.hold_for_replan("主动观察：检测到平移，停车后重规划", retry_scan=False)
        if self.phase == "brake_for_replan":
            if stamp <= self.replan_after_ms:
                return ScanCommand(reason="主动观察：停车确认运动反馈")
            if translating or abs(self.motion[2]) > STILL_YAW:
                motion = "检测到平移" if translating else "仍在转动"
                return ScanCommand(reason=f"主动观察：{motion}，停车后重规划")
            interrupted_turn = self.issued_yaw and self.advance_origin is None
            if self.retry_after_hold or not self.issued_yaw or self.advance_origin is not None:
                self.attempted = False
            elif interrupted_turn:
                # A stalled observation can hand off to a checked local route.
                self.exhausted = True
            self.retry_after_hold = self.rerouted = False
            self.route_segment = self.occluded_route = False
            self.advance_origin = self.advance_m = None
            self.side_frame = self.result_frame = 0
            self.phase = "idle"
            self.issued_yaw = False
            return ScanCommand(reason="主动观察：已停稳，重新规划", replanned_turn=interrupted_turn)
        if translating and not turning:
            return self.interrupt("主动观察：检测到平移，停车")
        if abs(self.motion[2]) > yaw_rate + .10:
            self.reduce_turn_speed(yaw_rate, self.motion[2])
        # Short route turns also use bounded bursts when only delayed velocity
        # feedback is available. Stop on the control clock even on a repeated sample.
        bounded_turn = self.pose_origin is not None or self.advance_m is not None or check_motion is not None
        control_ms = now_ms or self.control_ms or stamp
        wait_reason = "主动观察：停转等待新位姿" if self.pose_origin is not None else "主动观察：停转等待新速度反馈"
        if self.turn_until_ms and control_ms >= self.turn_until_ms:
            self.turn_stop_ms = control_ms
            self.turn_until_ms = 0
            return ScanCommand(reason=wait_reason)
        if self.turn_stop_ms is not None:
            # A stopped velocity alone can precede the chassis response. Allow
            # the prior command to expire, then require a new stopped sample.
            fresh = (self.pose_feedback_since_ms >= self.turn_stop_ms if self.pose_origin is not None
                     else stamp > self.turn_stop_ms + watchdog_ms)
            if not fresh or abs(self.motion[2]) > STILL_YAW or translating:
                return ScanCommand(reason=wait_reason)
            if self.pose_origin is None:
                # The chassis was commanded to stop during this interval.
                self.still_since += stamp - self.turn_stop_ms
            self.turn_stop_ms = None

        returning = self.phase == "return"
        heading = self.origin[2] if returning else self.origin[2] + self.directions[0] * self.turn_angle
        error = heading - self.pose[2]
        if self.turn_until_ms and (abs(error) <= ANGLE_TOLERANCE or self.turn_yaw * error > 0):
            self.turn_stop_ms = control_ms
            self.turn_until_ms = 0
            return ScanCommand(reason=wait_reason)
        turn_direction = -self.directions[0] if returning else self.directions[0]
        crossed_heading = self.issued_yaw and error * turn_direction <= 0.
        if abs(error) <= ANGLE_TOLERANCE or crossed_heading:
            if abs(self.motion[2]) > STILL_YAW or translating:
                return ScanCommand(reason="主动观察：等待转向停止")
            if returning:
                self.issued_yaw = False
            else:
                self.side_frame = self.current_frame
                if self.route_segment and self.advance_m is not None:
                    self.advance_m = max(0., self.advance_m - math.dist(self.pose[:2], self.origin[:2]))
                if self.views and self.views[-1][0] == self.current_frame:
                    vantage = self.views[-1][1]
                    if not self._already_observed(vantage, 0.):
                        self.observed_vantages.append(vantage)
            self.phase = "evaluate" if returning or self.receipt_only or self.advance_m is not None else "return"
            return ScanCommand(reason="主动观察：使用当前深度评估路线")
        if (self.receipt_only or check_motion is not None) and self.phase == "turn" and self.issued_yaw:
            if (self.pose[2] - self.turn_progress_heading) * turn_direction >= TURN_PROGRESS_MIN_RAD:
                self.turn_progress_heading, self.still_since = self.pose[2], stamp
            elif stamp - self.still_since >= TURN_PROGRESS_WINDOW_MS:
                return self.hold_for_replan("主动观察：转向无实测进展，停车后重规划", retry_scan=False)

        # Budget tracking latency and the watchdog, including a sink poll.
        horizon = (watchdog_ms + obs_age_ms + 50) / 1000
        if yaw_limits is not None:
            yaw_rate = min(yaw_rate, yaw_limits[0 if error > 0. else 1])
        if 0. < min_yaw_rate <= yaw_rate:
            yaw_rate = max(min_yaw_rate, yaw_rate * self.turn_rate_scale)
        else:
            yaw_rate *= self.turn_rate_scale
        if not (geometry.front >= 0 and geometry.rear > 0 and yaw_rate > 0) or yaw_rate < min_yaw_rate:
            return self.interrupt()
        if self.motion[2] * math.copysign(1., error) > STILL_YAW:
            return ScanCommand(reason="主动观察：等待反向转动停止")

        renew = self.buffered_turn and stamp > self.turn_feedback_ms
        if bounded_turn:
            minimum_s = tick_s
            if self.turn_until_ms and not renew:
                duration_ms = self.turn_until_ms - control_ms
                yaw_rate = min(yaw_rate, abs(self.turn_yaw))
            else:
                # A late tick has not consumed any of this new window.
                if control_period_s is not None:
                    minimum_s = control_period_s
                duration_ms = TURN_BURST_MS
                yaw_rate = min(yaw_rate, max(min_yaw_rate, abs(error) * 1000 / duration_ms))
                duration_ms = min(duration_ms, int((abs(error) + 2 * ANGLE_TOLERANCE) * 1000 / yaw_rate))
            if duration_ms < max(1, int(minimum_s * 1000)):
                self.turn_until_ms = 0
                self.turn_stop_ms = control_ms
                return ScanCommand(reason=wait_reason)
        vx = 0.
        yaw = -math.copysign(yaw_rate, error)
        if rolling and self.route_segment and yaw_rate >= min_moving_yaw:
            remaining = max(0., self.advance_m - math.dist(self.pose[:2], self.origin[:2]))
            vx = min(max(self.motion[0], previous_linear), forward_limit, remaining / horizon)
            if vx < min_forward_speed:
                vx = 0.
            if vx and self.occluded_route:
                arc = tuple((vx / yaw * math.sin(yaw * t), -vx / yaw * (1. - math.cos(yaw * t)))
                            for t in np.linspace(0., horizon, 6))
                if visible_prefix(arc, self.occlusion(geometry)) < len(arc):
                    vx = 0.
        checked = None
        if check_motion is not None:
            clear = check_motion((vx, 0., yaw))
            if not clear and vx:
                vx = 0.
                clear = check_motion((0., 0., yaw))
            if not clear and not self.route_segment:
                for scale in (.5, .25):
                    slower = yaw * scale
                    if abs(slower) < min_yaw_rate:
                        break
                    if check_motion((0., 0., slower)):
                        yaw, yaw_rate, clear = slower, abs(slower), True
                        break
        elif directional:
            near = self.near_squares
            occupied = self.grid(include_near=near is None)[1] | self.views[-1][3]
            view_pose = self.views[-1][1] if self.receipt_only else self.pose
            checked = CheckedTurnSweep(geometry, half_width, horizon, occupied, self.pose,
                                        ((previous_linear, 0., previous_yaw or 0.), (vx, 0., yaw)),
                                        view_pose, near)
            clear = checked.clear_motion(self.pose, self.motion)
            if not clear and vx:
                vx = 0.
                checked = replace(checked, twists=(checked.twists[0], (0., 0., yaw)))
                clear = checked.clear_motion(self.pose, self.motion)
        else:
            occupied = self.turn_obstacles()
            checked = CheckedTurnSweep(geometry, half_width, horizon, occupied, self.pose)
            clear = self.clear_sweep(geometry, half_width, self._turn_translation(horizon, self.motion),
                                     occupied=occupied)
        if not clear:
            if rolling_start:
                self.phase = "brake"
                self.origin_set = False
                return ScanCommand(reason="主动观察：当前速度下转身扫掠区有障碍，停车")
            if not self.issued_yaw and self.try_other_side():
                return ScanCommand(reason="主动观察：尝试另一侧的转身空间")
            if self.turn_rate_scale < 1. and abs(self.motion[2]) > STILL_YAW:
                return ScanCommand(reason=TURN_SPEED_REDUCTION)
            return self.interrupt("主动观察：转身扫掠区有障碍，停车")
        self.issued_yaw = True
        if self.buffered_turn:
            self.turn_sweep = checked
        if bounded_turn:
            if not self.turn_until_ms or renew:
                self.turn_until_ms = control_ms + duration_ms
                self.turn_feedback_ms = stamp
            self.turn_yaw = -math.copysign(yaw_rate, error)
        direction = "右" if error > 0 else "左"
        description = "回到观察前的朝向" if returning else f"向{direction}观察"
        if vx:
            description = f"边走边转，{description}"
        return ScanCommand(yaw, f"主动观察：{description}", vx=vx)

    def _timed_command(self, geometry, half_width, yaw_rate, watchdog_ms, obs_age_ms,
                       min_yaw, tick_s, tracks_commands, yaw_limits):
        self.timed_total_s += tick_s
        self.timed_phase_s += tick_s
        if not self.current_frame or self.timed_total_s * 1000 > 2 * SCAN_TIMEOUT_MS:
            return self.interrupt("主动观察：无反馈观察超时或深度失效，停车")
        if self.phase == "brake":
            if self.timed_phase_s * 1000 >= watchdog_ms + 50:
                self.phase = "turn"
                self.timed_phase_s = 0.
            return ScanCommand(reason="主动观察：停车，等待制动窗口")
        error = self.directions[0] * self.turn_angle - self.timed_heading
        if yaw_limits is not None:
            turn_direction = self.turn_yaw if self.timed_turn_s else error
            yaw_rate = min(yaw_rate, yaw_limits[0 if turn_direction > 0. else 1])
        if self.timed_turn_s and abs(self.turn_yaw) > yaw_rate:
            if yaw_rate <= 0. or yaw_rate < min_yaw:
                return ScanCommand(reason=TURN_SPEED_REDUCTION)
            self.timed_turn_s = self.timed_phase_s = 0.
        if not self.timed_turn_s:
            if abs(error) <= ANGLE_TOLERANCE:
                self.side_frame = self.current_frame
                self.phase = "evaluate"
                return ScanCommand(reason="主动观察：使用当前深度评估路线")
            if yaw_rate <= 0. or yaw_rate < min_yaw:
                return self.interrupt("主动观察：底盘无可用转速，停车")
            duration = max(TURN_BURST_MS / 1000, abs(error) / yaw_rate)
            if tick_s > 0.:
                duration = math.ceil(duration / tick_s) * tick_s
            if min_yaw:
                duration = min(duration, abs(error) / min_yaw)
            if duration <= 0.:
                return self.interrupt("主动观察：无可执行转向，停车")
            self.timed_turn_s = duration
            self.turn_yaw = math.copysign(min(yaw_rate, abs(error) / duration), error)
            self.timed_phase_s = 0.
        if self.timed_phase_s + tick_s > self.timed_turn_s + 1e-9:
            if tracks_commands and abs(error) > ANGLE_TOLERANCE:
                return self.interrupt("主动观察：转向指令未完成，停车")
            self.side_frame = self.current_frame
            self.phase = "evaluate"
            return ScanCommand(reason="主动观察：定时转向结束，评估路线")
        horizon = (watchdog_ms + obs_age_ms + 50) / 1000
        rate = abs(self.turn_yaw)
        if (rate <= 0. or rate < min_yaw or not self.clear_sweep(
                geometry, half_width, STILL_LINEAR * horizon)):
            if not self.issued_yaw and self.try_other_side():
                return ScanCommand(reason="主动观察：尝试另一侧的转身空间")
            return self.interrupt("主动观察：转身扫掠区有障碍，停车")
        self.issued_yaw = True
        return ScanCommand(-self.turn_yaw, "主动观察：有界短转向")

    def turn_obstacles(self):
        return self.grid()[1] | self.views[-1][3]

    def _turn_translation(self, horizon, motion):
        translation = math.hypot(*motion[:2]) * horizon
        if self.receipt_only and self.buffered_odom and self.pose_origin is None and translation:
            translation = max(translation, RESOLUTION)
        return translation

    def clear_sweep(self, geometry, half_width, translation, *, occupied=None):
        if occupied is None:
            occupied = self.turn_obstacles()
        return not motion_sweep_hits(occupied, geometry, half_width, 0., ((0., 0., 0.),),
                                     padding=translation).any()

    def pause_for_depth(self, stop_ms):
        if not self.buffered_turn or not self.issued_yaw:
            return self.hold_for_replan("主动观察：深度暂不可用，停车后重规划")
        # Keep the chosen heading and straight segment through a brief outage.
        # The next burst must use a new view and the normal stopped feedback.
        self.turn_depth_paused = True
        self.current_frame = self.turn_until_ms = 0
        if self.turn_stop_ms is None:
            self.turn_stop_ms = stop_ms
        return ScanCommand(reason=DEPTH_RECHECK_HOLD)

    def hold_for_replan(self, reason, *, retry_scan=True):
        if self.phase != "brake_for_replan":
            self.retry_after_hold = retry_scan
            self.replan_after_ms = self.poses[-1][0] if self.poses else 0
        self.phase = "brake_for_replan"
        self.current_frame = 0
        self.turn_until_ms = 0
        self.turn_stop_ms = None
        self.turn_depth_paused = False
        return ScanCommand(reason=reason)

    def interrupt(self, reason="主动观察：深度或里程计不可用，停车"):
        if self.active and self.issued_yaw and not self.command_only:
            return self.hold_for_replan(reason)
        self.phase = "idle"
        self.retry_after_hold = False
        self.turn_until_ms = 0
        self.turn_stop_ms = None
        return ScanCommand(reason=reason)

    def invalidate(self):
        stop = self.interrupt()
        self.dwa_failures, self.dwa_view = 0, None
        self.motion_frame = object()
        self.current_frame = 0
        self.pending_depth = None
        self._physical_views = self._pending_projection = self._fused_view = self._occlusion_view = None
        self.historical_free = self.near_free = None
        self.source_frame = self.view_source_key = None
        self.odom_source = None
        self.velocity_timeline = None
        self.route_retry_frame = None
        self.poses.clear()
        self.views.clear()
        self.observed_vantages.clear()
        self.observation_pose = None
        self.pose = (0., 0., 0.)
        self.pose_origin = None
        self.pose_registration = None
        self.pose_reference_missing = False
        self.registered_history = ()
        self.gap_recheck = None
        self.pose_feedback_since_ms = 0
        self.turn_stop_ms = None
        return stop

    def note_clear_path(self, frame):
        if not frame or not (self.attempted or self.result_frame):
            return
        self.rerouted = False
        self.route_retry_frame = None
        self.attempted = False
        self.exhausted = False
        self.issued_yaw = False
        self.result_frame = 0
