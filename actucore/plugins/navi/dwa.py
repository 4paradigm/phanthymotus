"""Bounded dynamic-window tracking of local route references.

All positions are robot-relative (forward, right) metres. Twist follows ROS:
(vx forward, vy left, wz counter-clockwise).  A* owns topology and the goal;
this module only selects a short executable command. No ROS or robot IDs.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections import OrderedDict
from struct import pack
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import product
from typing import Literal

import numpy as np

from . import local_path
from .kinematics import MotionCapabilities, adaptive_lookahead, build_reference, reference_speed
from .active_scan import STILL_YAW
from .motion import (FootprintSpec, MotionCheck, MotionTrace, Pose, Twist, _DEFAULT_ACCELERATION, _DEFAULT_BRAKING, _sample_allowance,
                     evaluate_motion, minimum_target_distance, packet_command, predict_motion, stopping_clearance_profile, stopping_horizon)


MAX_SEARCH_CANDIDATES = 64
ROUTE_SPEED_SCALES = (1., .75, .5, .25)
ROUTE_CRAWL_SCALE = .125
PREFERRED_CLEARANCE_M = .30


@dataclass(frozen=True)
class CandidateCheck:
    accepted: bool
    reason: str | None = None


@dataclass(frozen=True)
class CandidateScore:
    path: float
    progress: float
    obstacle: float
    smooth: float
    heading: float
    goal: float
    route_change: float = 0.
    route_clearance: float = 0.

    acceleration: float = 0.
    jerk: float = 0.

    @property
    def route_cost(self):
        return self.route_change + self.route_clearance

    @property
    def total(self):
        return self.path + self.progress + self.obstacle + self.smooth + self.heading + self.goal + self.route_cost + self.acceleration + self.jerk


@dataclass(frozen=True)
class Choice:
    command: Twist
    trajectory: tuple[Pose, ...]
    score: float
    progress: float
    clearance: float
    trace: MotionTrace | None = None
    check: MotionCheck | None = None

    components: CandidateScore | None = None
    reference_index: int = 0
    route_recovery: bool = False
    preserve_clearance_command: bool = False
    executable_prefix: tuple = ()
    straight_entry: bool = False


def _obstacle_key(layer):
    if isinstance(layer, tuple):
        return tuple(map(_obstacle_key, layer))
    if layer is None:
        return None
    if isinstance(layer, local_path.ObstacleSquares):
        return layer.yaw, layer.alignment_error, _array_key(layer.centers)
    return _array_key(layer)


def _array_key(array):
    return array.shape, array.dtype.str, array.tobytes()


def check_measured_standoff(trace, checked, measured_target, stop_distance):
    """Apply the measured target's spacing to the same complete physical trace."""
    if checked.accepted and measured_target is not None:
        point, registration_error = measured_target
        if minimum_target_distance(trace, point) < stop_distance + registration_error - 1e-10:
            return replace(checked, accepted=False, reason="target_standoff")
    return checked


@dataclass(frozen=True)
class MotionContext:
    """The exact inputs to a prediction and its complete-stop check."""

    measured: Twist
    previous: Twist
    horizon: float
    latency: float
    geometry: local_path.Geometry
    footprint: FootprintSpec
    occupied: object
    remembered: object
    supported_region: tuple | None
    target: tuple | None
    stop_distance: float
    acceleration: Twist = _DEFAULT_ACCELERATION
    braking: Twist = _DEFAULT_BRAKING
    rotation_center: tuple | None = None
    terminal_boundary: object = None
    frame: tuple = ()
    measured_target: tuple | None = None
    measured_standoff_m: float | None = None
    stop_validator: Callable | None = None

    def key(self):
        g = self.geometry
        mount = _array_key(g.base_from_optical) if g.base_from_optical is not None else None
        geometry = (g.horizontal, g.vertical, g.front, g.rear, g.height, g.free_space_validated,
                    g.frame, g.pivot, g.rotation_center, g.tracking_residual, g.startup_delay_s, mount)
        return (tuple(self.measured), tuple(self.previous), self.horizon, self.latency, geometry,
                self.footprint, _obstacle_key(self.occupied), _obstacle_key(self.remembered),
                tuple(map(tuple, self.supported_region)) if self.supported_region is not None else None,
                tuple(self.target) if self.target is not None else None, self.stop_distance,
                tuple(self.acceleration), tuple(self.braking),
                tuple(self.rotation_center) if self.rotation_center is not None else None,
                self.terminal_boundary, self.frame, self.measured_target, self.measured_standoff_m, self.stop_validator)

    @property
    def response_key(self):
        """Kinematics only. The selector always asks for the default step and a complete stop."""
        g = self.geometry
        center = self.rotation_center
        if center is not None and (type(center) is not tuple or len(center) != 2):
            return None
        center = center if center is not None else ()
        values = (*self.measured, *self.previous, self.horizon, self.latency,
                  *self.acceleration, *self.braking, g.front, g.rear, *center)
        # Preserve signed zero and scalar precision. Unusual numeric inputs
        # still use the original predictor and its validation directly.
        if not all(type(x) in (float, np.float64) and math.isfinite(x) for x in values):
            return None
        return (self.footprint.mode, self.rotation_center is None, g.pivot, g.rotation_center,
                g.tracking_residual, g.startup_delay_s, tuple(map(type, values)),
                pack(f"!{len(values)}d", *values),
                _array_key(g.base_from_optical) if g.base_from_optical is not None else None)

    @cached_property
    def prepared_layers(self):
        return local_path.PreparedObstacleLayers(self.occupied, self.remembered)

    def predict(self, command, second_stage=None):
        return predict_motion(
            self.measured, self.previous, command, hold_s=self.horizon, latency_s=self.latency,
            acceleration=self.acceleration, braking=self.braking, geometry=self.geometry,
            mode=self.footprint.mode, rotation_center=self.rotation_center, second_stage=second_stage)

    def evaluate(self, prediction):
        checked = evaluate_motion(
            prediction, footprint=self.footprint, occupied=self.occupied, remembered=self.remembered,
            supported_region=self.supported_region, original_goal=self.target,
            stop_distance_m=self.stop_distance, terminal_boundary=self.terminal_boundary,
            prepared_layers=self.prepared_layers)
        spacing = self.stop_distance if self.measured_standoff_m is None else self.measured_standoff_m
        checked = check_measured_standoff(prediction, checked, self.measured_target, spacing)
        if checked.accepted and self.stop_validator is not None:
            reason = self.stop_validator(prediction, self.footprint)
            if reason is not None:
                return replace(checked, accepted=False, reason=reason)
        return checked

    def check(self, command):
        prediction = self.predict(command)
        return prediction, self.evaluate(prediction)


class PredictionCache:
    """Bounded rigid-body responses. Physical and visibility checks stay decision-local."""

    def __init__(self):
        self.traces = OrderedDict()

    def get(self, context, command, second_stage=None):
        signature = context.response_key
        values = command if second_stage is None else (*command, second_stage[0], *second_stage[1])
        def predict():
            return context.predict(command) if second_stage is None else context.predict(command, second_stage)
        if signature is None or not all(type(x) in (float, np.float64) and math.isfinite(x) for x in values):
            return predict(), False
        key = signature, tuple(map(type, values)), pack(f"!{len(values)}d", *values)
        cached = self.traces.pop(key, None)
        if cached is not None:
            self.traces[key] = cached
            return cached, True
        trace = predict()
        self.traces[key] = trace
        if len(self.traces) > MAX_SEARCH_CANDIDATES:
            self.traces.popitem(last=False)
        return trace, False


@dataclass
class CandidateBudget:
    """Decision-local complete-stop outcomes and unused search capacity."""

    remaining: int
    outcomes: dict = field(default_factory=dict)
    predictions: PredictionCache | None = None
    time_left: Callable[[], float] | None = None
    early_return_s: float = math.inf

    def for_context(self, context):
        return self.outcomes.setdefault(context.key(), {})

    def short_window(self):
        return self.time_left is not None and self.time_left() <= self.early_return_s

    def expired(self):
        return self.time_left is not None and self.time_left() <= 0.


def _predict(command, measured, *, horizon, dt, acceleration, braking, stop):
    return predict_motion(measured, command, command, hold_s=horizon, latency_s=0.,
                          dt=dt, acceleration=acceleration, braking=braking,
                          stop=stop, geometry=None, mode="body")


def _rollout(command, measured, *, horizon, dt, acceleration, braking, stop=False):
    return _predict(command, measured, horizon=horizon, dt=dt, acceleration=acceleration,
                    braking=braking, stop=stop).poses


def _collides(poses, obstacles, geometry, half_width, cell_size, margin=0.):
    clearance, hit = local_path.rectangle_clearance(
        poses, local_path.ObstacleSquares(obstacles, 0.), geometry.front, geometry.rear, half_width,
        cell_size=cell_size, padding=margin)
    return hit is not None, clearance


@dataclass(frozen=True)
class _RouteSegment:
    start: tuple[float, float]
    delta: tuple[float, float]
    length: float
    length_squared: float
    walked: float
    tangent: tuple[float, float]


def _route_segments(route):
    segments = []
    walked = 0.
    for (fx, fy), (tx, ty) in zip(route, route[1:]):
        dx, dy = tx - fx, ty - fy
        length = math.hypot(dx, dy)
        if length < 1e-8:
            continue
        tangent = dx / length, dy / length
        if segments and tangent == segments[-1].tangent:
            # A straight run of grid cells is one projection segment. Retain
            # the input waypoints for topology, visibility and publication.
            prior = segments.pop()
            fx, fy = prior.start
            dx, dy = tx - fx, ty - fy
            length = math.hypot(dx, dy)
            walked = prior.walked
        segments.append(_RouteSegment((fx, fy), (dx, dy), length, length * length,
                                      walked, tangent))
        walked += length
    return tuple(segments)


def _project_to_route(point, route, segments=None):
    """Return signed route position, distance to the polyline, and its nearest tangent."""
    at, closest, tangent = 0.0, math.inf, (1., 0.)
    x, y = point
    for segment in _route_segments(route) if segments is None else segments:
        fx, fy = segment.start
        dx, dy = segment.delta
        t = max(0., min(1., ((x-fx)*dx+(y-fy)*dy) / segment.length_squared))
        error = math.hypot(x-fx-t*dx, y-fy-t*dy)
        if error < closest:
            at, closest, tangent = segment.walked + t * segment.length, error, segment.tangent
    if at == 0. and math.isfinite(closest):
        # A front-camera route starts ahead of the chassis pivot. Extend the
        # route coordinate backwards along its first tangent, while measuring
        # cross-track distance to the original finite polyline.
        dx, dy = x - route[0][0], y - route[0][1]
        at = min(0., dx*tangent[0] + dy*tangent[1])
    return at, closest, tangent


def _valid_axis(value, lower, upper, minimum):
    return lower <= value <= upper and (value == 0. or abs(value) >= minimum)


def _axis_values(lower, upper, floor, *references):
    """Sample target commands within signed limits and the downstream deadband."""
    options = {0., floor, -floor, *map(float, references)}
    for factor in (.25, .5, .75, 1.):
        options.update((upper * factor, lower * factor))
    return sorted(v for v in options if _valid_axis(v, lower, upper, floor))


def _legal_command(cmd, limits, floors):
    vx, vy, wz = cmd
    xl, yl, wl = limits
    return (any(cmd) and vx >= 0. and _valid_axis(vx, *xl, floors[0])
            and _valid_axis(vy, *yl, floors[1])
            and _valid_axis(wz, *wl, floors[3] if vx or vy else floors[2]))


def _neighbours(center, limits, floors, fraction):
    """Coordinate perturbations retain narrow signed axes and driver deadbands."""
    for axis, (lo, hi) in enumerate(limits):
        for sign in (-1., 1.):
            values = list(center)
            values[axis] = max(lo, min(hi, center[axis] + sign*fraction*(hi-lo)))
            cmd = tuple(values)
            if cmd != center and _legal_command(cmd, limits, floors):
                yield cmd


def _commands(previous, measured, preferred, limits, floors, extra, budget, *, recovery_speed=0., requested=None):
    xl, yl, wl = limits

    def legal(cmd):
        return _legal_command(cmd, limits, floors)

    # Keep a slow entry candidate when the declared upper limit widens the lattice.
    xs = _axis_values(*xl, floors[0], xl[1] / 8, previous[0], measured[0], *(p[0] for p in preferred))
    ys = _axis_values(*yl, floors[1], previous[1], measured[1], *(p[1] for p in preferred))
    yaw_refs = (previous[2], measured[2], *(p[2] for p in preferred))
    standing_yaws = _axis_values(*wl, floors[2], *yaw_refs)
    moving_yaws = _axis_values(*wl, floors[3], *yaw_refs)
    ws = sorted(set(standing_yaws).union(moving_yaws))
    if not xs or not ys or not ws:
        return (), []

    def route_seed(pref):
        vx = min(xs, key=lambda v: abs(v - pref[0]))
        vy = min(ys, key=lambda v: abs(v - pref[1]))
        yaws = moving_yaws if vx or vy else standing_yaws
        return vx, vy, min(yaws, key=lambda v: abs(v - pref[2]), default=0.)

    low = next((x for x in xs if x > 0.), 0.)
    families = [("low_straight", (low, 0., 0.))]
    for name, sign in (("left", 1), ("right", -1)):
        turns = [w for w in moving_yaws if sign * w > 0]
        if low and turns:
            families.extend(((name + "_arc", (low, 0., min(turns, key=abs))),
                             (name + "_turn", (low, 0., max(turns, key=abs)))))
        standing = [w for w in standing_yaws if sign * w > 0]
        if standing:
            families.append((name + "_standing_turn", (0., 0., min(standing, key=abs))))
        lateral = [y for y in ys if sign * y > 0]
        if lateral:
            families.append((name + "_lateral", (0., max(lateral, key=abs), 0.)))
    routes = [route_seed(pref) for pref in preferred]
    seeds = [("previous", previous), *(("route", cmd) for cmd in routes), *families]
    extra = [tuple(cmd) for cmd in extra if legal(cmd)]
    # Keep continuity and supplied motion first. The preferred route pair and
    # motion families get a turn before extra references fill the shortlist.
    ordered = dict.fromkeys(tuple(cmd) for cmd in
                            (previous, *extra[:1], *routes[:2], *(cmd for _, cmd in families),
                             *routes[2:], *extra) if legal(cmd))
    if budget >= 24:
        for center in (previous, *routes[:2]):
            ordered.update(dict.fromkeys(_neighbours(center, limits, floors, .12)))
    sampled = list(ordered)[:budget]
    slots = budget - len(sampled)
    if slots:
        pool = [cmd for cmd in product(xs, ys, ws) if legal(cmd) and cmd not in ordered]
        if len(pool) > slots:
            pool = [pool[i] for i in np.linspace(0, len(pool) - 1, slots, dtype=int)]
        # Substitute only the tail of the unseeded lattice. Adding a route
        # turn must not reshuffle the entire spread of lateral velocities.
        entry = dict.fromkeys((vx, 0., yaw) for _, _, yaw in routes[:2] if abs(yaw) >= .1
                              for vx in (0., low) if legal((vx, 0., yaw)))
        if 0. < recovery_speed < xl[1] / 8:
            # Use the unseeded tail for a single cell of travel in each legal axis.
            for vy in (0., recovery_speed, -recovery_speed):
                cmd = (recovery_speed, vy, 0.)
                if legal(cmd):
                    entry[cmd] = None
                    if len(pool) < slots and cmd not in ordered and cmd not in pool:
                        pool.append(cmd)
        missing_entry = [cmd for cmd in entry if cmd not in ordered and cmd not in pool]
        if missing_entry:
            for index in reversed(range(len(pool))):
                if pool[index] not in entry:
                    pool[index] = missing_entry.pop(0)
                    if not missing_entry:
                        break
        sampled.extend(pool)
    if requested is not None:
        requested.extend((name, cmd) for name, cmd in seeds if legal(cmd))
    missed = [name for name, cmd in seeds if legal(cmd) and tuple(cmd) not in sampled]
    return sampled, missed


def _score_route(points, coverage):
    """Give each route the same scoring length using its final known tangent."""
    result = [points[0]]
    remaining = coverage
    tangent = None
    for start, end in zip(points, points[1:]):
        length = math.dist(start, end)
        if length < 1e-8:
            continue
        tangent = tuple((b - a) / length for a, b in zip(start, end))
        if length >= remaining:
            result.append(tuple(a + remaining * direction for a, direction in zip(start, tangent)))
            return tuple(result)
        result.append(end)
        remaining -= length
    if tangent is None:
        return None
    result.append(tuple(a + remaining * direction for a, direction in zip(result[-1], tangent)))
    return tuple(result)


def _preferred_command(points, nominal, horizon, yaw_limit, *, differential=False):
    dx, dy = next(((f, r) for f, r in points[1:] if math.hypot(f, r) >= .45), points[-1])
    if differential and dx > 0.:
        # The circular arc from the body pivot to the lookahead point has
        # curvature 2*y / distance^2. Right in the grid is negative yaw.
        yaw = -2. * nominal * dy / (dx*dx + dy*dy)
        return nominal, 0., min(yaw_limit[1], max(yaw_limit[0], yaw))
    angle = math.atan2(dy, dx)
    turn = min(abs(angle) / max(.4, horizon), abs(yaw_limit[0]) if angle > 0. else yaw_limit[1])
    return max(0., nominal * math.cos(angle)), -nominal * math.sin(angle), -math.copysign(turn, angle)


def remaining_route_length(points, *, segments=None):
    segments = _route_segments(points) if segments is None else segments
    if not segments:
        return 0.
    progress, _, _ = _project_to_route((0., 0.), points, segments)
    return segments[-1].walked + segments[-1].length - max(0., progress)


def _rolling_prefix(points, limits, previous):
    """Return rolling room, or the first finite leg for a checked straight entry."""
    segments = _route_segments(points)
    remaining = remaining_route_length(points, segments=segments)
    if not segments or remaining <= 0.:
        return (), False
    at = segments[-1].walked + segments[-1].length - remaining
    prefix = [_lookahead_point(segments, remaining, 0.)]
    for index, segment in enumerate(segments):
        if segment.walked + segment.length <= at + 1e-8:
            continue
        endpoint = tuple(p+d for p,d in zip(segment.start, segment.delta))
        if not math.isfinite(local_path.route_velocity_change((*prefix, endpoint), *limits, previous)):
            if len(prefix) == 1:
                # Registering collinear grid cells can round their normalized
                # tangents differently. Stop at the first distinct direction.
                for continuation in segments[index + 1:]:
                    if math.dist(segment.tangent, continuation.tangent) > 1e-12:
                        break
                    endpoint = tuple(p+d for p,d in zip(continuation.start, continuation.delta))
                return (prefix[0], endpoint), True
            break
        prefix.append(endpoint)
    return (tuple(prefix) if len(prefix) > 1 else ()), False


def stays_on_route(points, positions, half_width, *, segments=None):
    segments = _route_segments(points) if segments is None else segments
    if not segments:
        return False
    limit = max(.30, half_width)
    for x, y in positions:
        for segment in segments:
            fx, fy = segment.start
            dx, dy = segment.delta
            t = max(0., min(1., ((x-fx)*dx+(y-fy)*dy) / segment.length_squared))
            if math.hypot(x-fx-t*dx, y-fy-t*dy) <= limit:
                break
        else:
            return False
    return True


def view_yaw_limits(limits, bearing, half_fov, horizon, *, protect_person_view=False):
    """Reserve room in the image for a target on the outside of a lateral detour."""
    view_edge = .50 if protect_person_view else .65
    if abs(bearing) <= view_edge * half_fov:
        return limits
    outward = max(0., (.85 * half_fov - abs(bearing)) / horizon)
    # Positive yaw turns left, moving a positive (rightward) image bearing
    # farther right. Leave steering back toward the target available.
    lower, upper = limits
    return (lower, min(upper, outward)) if bearing > 0. else (max(lower, -outward), upper)


def _lookahead_point(segments, remaining, distance):
    end = segments[-1].walked + segments[-1].length
    along = min(end, end - remaining + distance)
    segment = next((s for s in segments if s.walked + s.length >= along), segments[-1])
    return tuple(p + (along - segment.walked) * d for p, d in zip(segment.start, segment.tangent))


def _standing_bearing(segments, remaining, lookahead=.45):
    # The registered route starts in the current grid frame. A camera grid
    # already includes the camera-to-pivot offset in the predicted poses.
    forward, right = _lookahead_point(segments, remaining, lookahead)
    return math.atan2(right, forward)


def _aligns_requested_yaw(yaw, start, held, bearing):
    error = math.remainder(bearing - start, math.tau)
    # Positive requested yaw turns left, opposite the grid's rightward angle.
    # At a half-turn either direction can shorten the remaining turn.
    toward = yaw * error < 0. or abs(abs(error) - math.pi) <= 1e-10
    return yaw != 0. and toward and abs(math.remainder(bearing - held, math.tau)) < abs(error) - 1e-8


def _bearing_interval(bearing, error, start, held):
    # Absolute wrapped angular distances are piecewise linear in bearing.
    # Their difference reaches its minimum at an endpoint or one of these
    # zero/half-turn corners, including when a turn overshoots the target.
    candidates = [bearing-error, bearing+error]
    for yaw in (start, held):
        offset = math.remainder(yaw-bearing, math.tau)
        candidates.extend(bearing+offset+k*math.pi for k in (-2, -1, 0, 1, 2)
                          if -error <= offset+k*math.pi <= error)
    return candidates


def _relative_pivot_positions(poses, offset):
    ox, oy = offset
    pivot = np.array([(f - ox*math.cos(a) + oy*math.sin(a), r - ox*math.sin(a) - oy*math.cos(a))
                      for f, r, a in poses])
    return pivot - pivot[0]


def _straight_entry_progress(points, trace, segments, route_error):
    """Prove forward progress on this leg and track it through the complete stop."""
    if (len(segments) != 1 or segments[0].tangent[0] <= 0. or not trace.stopped
            or trace.command[0] <= 0. or any(trace.command[1:])):
        return None
    positions = _relative_pivot_positions(trace.body_poses, trace.body_offset)
    held_pivot = positions[trace.moving_count - 1]
    if held_pivot[0] * segments[0].tangent[0] <= 1e-8:
        return None  # Residual sideways motion alone cannot execute this leg.
    held = _project_to_route(held_pivot, points, segments)[0]
    start = _project_to_route(positions[0], points, segments)[0]
    if held <= start + 1e-8 or _project_to_route(positions[-1], points, segments)[0] <= start + 1e-8:
        return None
    tolerance = local_path.RESOLUTION - route_error - trace.residual_m
    if trace.straight_axis == 0:
        # Every delivery along the fixed forward axis lies between these
        # endpoints. The one-cell neighbourhood of a single leg is convex.
        positions = (positions[0], (trace.travel_bound_m, 0.))
    else:
        # A straight request can inherit a turn or slide from feedback.
        # Include intersample motion and delivery uncertainty for that sweep.
        tolerance -= trace.position_error + trace.half_travel + trace.delay_position_error
    if any(_project_to_route(p, points, segments)[1] > tolerance for p in positions):
        return None
    return held - start


def motion_position_errors(trace, *, pivot=False):
    """The same per-position uncertainty used by the complete physical sweep."""
    radius = 0. if pivot else math.hypot(*trace.body_offset)
    return _sample_allowance(trace, radius)[2]


def route_side_position_errors(trace, transform, route_error=0.):
    """Bound line registration at every compared pivot position, including its tail."""
    positions = _relative_pivot_positions(trace.body_poses, trace.body_offset)
    # A line's orientation error acts at the distance from its transform
    # origin to the point being compared, including beyond either endpoint.
    radius = np.linalg.norm(positions - (transform.forward, transform.right), axis=1).max()
    return motion_position_errors(trace, pivot=True) + route_error + transform.error(radius)


def _route_position_interval(point, radius, points, segments):
    """Bound nearest-route progress, retaining a proven single affine projection."""
    at, distance, _ = _project_to_route(point, points, segments)
    if radius <= 0.:
        return at, at, None
    intervals = []
    for index, segment in enumerate(segments):
        dx, dy = point[0] - segment.start[0], point[1] - segment.start[1]
        along = dx * segment.tangent[0] + dy * segment.tangent[1]
        clipped = min(segment.length, max(0., along))
        gap = math.hypot(dx - clipped * segment.tangent[0], dy - clipped * segment.tangent[1])
        # Distance to each segment and to their union is 1-Lipschitz. A
        # segment farther away cannot become the closest inside this disk.
        if gap <= distance + 2 * radius:
            low = along - radius if index == 0 else max(0., along - radius)
            high = along + radius if index == 0 else max(0., along + radius)
            gradient = (segment.tangent if (index == 0 or along-radius >= 0.)
                        and along+radius <= segment.length else None)
            intervals.append((segment.walked + min(segment.length, low),
                              segment.walked + min(segment.length, high), gradient))
    # Parallel segments can have different route-coordinate constants. A
    # unique tangent alone cannot rule out jumps at a nearest-segment boundary.
    gradient = intervals[0][2] if len(intervals) == 1 else None
    return min(lo for lo, _, _ in intervals), max(hi for _, hi, _ in intervals), gradient


def recovery_progress(points, trace, half_width, lookahead=.45, *, segments=None, straight_entry=False, route_error=0.,
                      heading_error=0., bounded=False, origin_error=0., origin_translation_error=0.):
    """Check the actual held movement against the finite path and its local heading."""
    segments = _route_segments(points) if segments is None else segments
    room = remaining_route_length(points, segments=segments)
    if room <= 0.:
        return None
    if straight_entry:
        progress = _straight_entry_progress(points, trace, segments, route_error)
        if progress is None or not bounded:
            return progress
    positions = (_relative_pivot_positions(trace.body_poses, trace.body_offset)
                 if straight_entry else trace.body_poses)
    start = positions[0]
    end = positions[trace.moving_count - 1]
    along = _project_to_route(end[:2], points, segments)[0] - _project_to_route(start[:2], points, segments)[0]
    errors = motion_position_errors(trace, pivot=straight_entry) + route_error if bounded else None
    if any(trace.command[:2]):
        if errors is not None:
            end_low, _, end_gradient = _route_position_interval(end[:2], errors[trace.moving_count-1], points, segments)
            _, start_high, start_gradient = _route_position_interval(start[:2], errors[0], points, segments)
            along = end_low - start_high
            if start_gradient is not None and end_gradient is not None:
                # One shared translation changes affine route progress by
                # (end_gradient-start_gradient) dot displacement. Only that
                # common part cancels; rotation and future drift stay charged.
                common = min(origin_translation_error, origin_error, errors[0], errors[trace.moving_count-1])
                along += common * max(0., 2. - math.dist(start_gradient, end_gradient))
            if any(_project_to_route(p[:2], points, segments)[1] + error > max(.30, half_width)
                   for p, error in zip(positions, errors)):
                return None
        if along <= 1e-8 or not stays_on_route(points, (p[:2] for p in positions[:trace.moving_count]),
                                                half_width, segments=segments):
            return None
    else:
        bearing = _standing_bearing(segments, room, lookahead)
        bearings = (bearing,)
        if errors is not None:
            point = _lookahead_point(segments, room, lookahead)
            common = route_error + origin_error
            shift = max(math.hypot(p[0]-start[0], p[1]-start[1]) + max(0., error-common)
                        for p, error in zip(trace.body_poses[:trace.moving_count], errors))
            distance = math.hypot(*point)
            if common + shift >= distance:
                return None
            # Check-to-wire origin displacement and route registration affect
            # both bearings together. Future motion error affects the held
            # bearing; charging it again at the measured start invents drift.
            bearings = _bearing_interval(bearing, math.asin(common / distance), start[2], end[2])
            heading_error += math.asin(shift / (distance-common)) + 2 * trace.residual_rad
        for bearing in bearings:
            if heading_error and (abs(math.remainder(bearing - end[2], math.tau)) + heading_error
                                  >= abs(math.remainder(bearing - start[2], math.tau)) - 1e-8):
                return None
            if not _aligns_requested_yaw(trace.command[2], start[2], end[2], bearing):
                return None
    return along


def poses_on_route_side(poses, offset, constraint, *, errors=None):
    """Compare the drive pivot with the registered route axis through braking."""
    positions = _relative_pivot_positions(poses, offset)
    if errors is None or constraint is None:
        return local_path.on_route_side(positions, constraint, require_entry=False)
    errors = np.asarray(errors)
    if errors.shape != (len(positions),) or not np.isfinite(errors).all() or np.any(errors < 0.):
        return False
    offsets = local_path.route_side_offset(*positions.T, constraint)
    low, high = offsets-errors, offsets+errors
    tolerance = local_path.RESOLUTION / 2
    possible_entry = high[0] >= -tolerance
    if possible_entry and low[0] < -tolerance:
        return False
    highest = high[0]
    for lower, upper in zip(low[1:], high[1:]):
        if (possible_entry and lower < -tolerance) or (not possible_entry and lower < highest-tolerance):
            return False
        possible_entry |= upper >= -tolerance
        highest = max(highest, upper)
    return True


def _route_recovery_commands(points, segments, limits, floors, previous, command_step, lookahead):
    xl, yl, wl = limits
    f, r = _lookahead_point(segments, remaining_route_length(points, segments=segments), lookahead)
    sign = -1. if r > 0. else 1.
    low = floors[0] or xl[1] / 8
    yaw = abs(wl[0] if sign < 0. else wl[1])
    lateral = abs(yl[0] if sign < 0. else yl[1])
    seeds = [('low_straight', (low, 0., 0.))]
    if abs(r) > 1e-8:
        if any(previous[:2]) and previous[2]*sign > 0.:
            seeds.extend((("previous_arc", previous),
                          ("release_arc", (previous[0], previous[1], previous[2]/2.))))
        seeds.extend((('low_arc', (low, 0., sign * max(floors[3], yaw / 2))),
                      ('standing_turn', (0., 0., sign * max(floors[2], yaw / 4))),
                      ('lateral', (0., sign * (floors[1] or lateral / 2), 0.)),
                      ('strong_arc', (low, 0., sign * yaw)),
                      ('mild_arc', (low, 0., sign * (floors[3] or yaw / 4)))))
    elif f < 0.:
        # Both signs shorten a half-turn to a registered reference directly behind.
        for family, limit in (("standing_left", wl[1]), ("standing_right", wl[0])):
            if limit:
                seeds.append((family, (0., 0., math.copysign(max(floors[2], abs(limit) / 4), limit))))
    result, unreachable = {}, []
    for family, seed in seeds:
        if not _legal_command(seed, limits, floors):
            continue
        command = packet_command(seed, previous, command_step)
        if not _legal_command(command, limits, floors):
            unreachable.append(family)
            continue
        if any(bool(v) != bool(w) or v*w < 0. for v, w in zip(seed, command)):
            unreachable.append(family)
        result.setdefault(command, family)
    return result, unreachable


def track_route(points, nominal, horizon, yaw_limit, *, body_origin, lateral, lookahead_m=None, yaw_floor=0.,
                lateral_floor=0., view_bearing=None, steering_horizon=None, hold_heading=False,
                ramping_lateral=0., lateral_step=0., previous_yaw=0., measured_yaw=0., yaw_step=0., motion=None, reference=None):
    """Track the finite visible polyline in the current forward/right grid."""
    segments = _route_segments(points)
    remaining = remaining_route_length(points, segments=segments)
    if remaining <= 1e-8:
        return None
    if reference is None and (motion is not None or lookahead_m is None):
        capabilities = motion or MotionCapabilities(limits=((0., nominal), (-nominal, nominal) if lateral else (0., 0.), yaw_limit))
        reference = build_reference(points, capabilities)
    lookahead = adaptive_lookahead(reference, nominal, remaining) if lookahead_m is None else lookahead_m
    point = _lookahead_point(segments, remaining, lookahead)
    f, r = (v - pivot for v, pivot in zip(point, body_origin))
    if f <= 0. and (not lateral or abs(r) <= abs(f)):
        return None
    speed = min(nominal, remaining / horizon)
    if motion is not None and reference:
        arc = segments[-1].walked + segments[-1].length - remaining + lookahead
        ref_speed = reference_speed(reference, arc, motion)
        if ref_speed:
            speed = min(speed, ref_speed)
    if not lateral and r and not hold_heading:
        # Preserve the requested curvature at a tight bend when yaw saturates.
        yaw_cap = -yaw_limit[0] if r > 0. else yaw_limit[1]
        speed = min(speed, yaw_cap * (f * f + r * r) / (2. * abs(r)))
    turn_horizon = horizon if steering_horizon is None else steering_horizon
    vx, vy, wz = _preferred_command(((0., 0.), (f, r)), speed, turn_horizon, yaw_limit, differential=not lateral)
    if 0. < abs(vy) < lateral_floor:
        # A small pursuit change should not reset a started same-side Driver ramp.
        # The caller still sweeps the resulting floor-speed command.
        keep_ramp = ramping_lateral * vy > 0. and lateral_floor - abs(vy) <= lateral_step
        sidestep = hold_heading and abs(vy) >= lateral_floor / 2
        vy = math.copysign(lateral_floor, vy) if keep_ramp or sidestep else 0.
    if 0. < abs(wz) < yaw_floor:
        # A lateral offset resolved by the grid needs steering, even at low speed.
        minimum = math.copysign(yaw_floor, wz)
        turn = abs(r) >= local_path.RESOLUTION / 2 or abs(wz) >= yaw_floor / 2
        wz = minimum if turn and yaw_limit[0] <= minimum <= yaw_limit[1] else 0.
    if lateral and view_bearing is not None and wz * view_bearing >= 0.:
        # Sideways translation follows the route while the chassis keeps the
        # camera on the target. The caller still sweeps this exact twist.
        correction = -math.copysign(max(yaw_floor, abs(view_bearing) / (2. * turn_horizon)), view_bearing)
        if yaw_limit[0] <= correction <= yaw_limit[1]:
            wz = correction
    if wz * previous_yaw < 0.:
        # Brake toward zero before requesting the other direction. If the
        # Driver has a yaw deadband, zero is the next executable request.
        braking_yaw = math.copysign(max(0., abs(previous_yaw) - yaw_step), previous_yaw)
        wz = (braking_yaw if yaw_step > 0. and yaw_limit[0] <= braking_yaw <= yaw_limit[1]
              and abs(braking_yaw) >= yaw_floor else 0.)
    elif not previous_yaw and wz * measured_yaw < -STILL_YAW * abs(wz):
        wz = 0.
    return (vx, vy, wz), remaining


def _obstacle_score(check, profile=None):
    # Only rank sweeps that already passed the hard footprint checks.
    if profile is not None:
        return 1.5 * profile.cost
    return 1.5 * max(0., PREFERRED_CLEARANCE_M - check.min_clearance_m) / PREFERRED_CLEARANCE_M


def pursuit_cost(command, previous, nominal_speed, yaw_limit, check, *, lateral_camera=False, profile=None):
    """Rank checked arcs by continuity, progress, and speed near an obstacle."""
    speed_scale = max(.1, nominal_speed)
    speed_fraction = min(1., math.hypot(*command[:2]) / speed_scale)
    change = .6 * math.dist(command[:2], previous[:2]) / speed_scale
    change += .75 * abs(command[2] - previous[2]) / max(.2, *map(abs, yaw_limit))
    # A lateral route can run parallel to the same obstacle at several
    # speeds. Rank by the clearance of each complete stop in that case.
    clearance = _obstacle_score(check, profile)
    # Unknown contributes the same soft shortfall at every speed. Apply the
    # additional speed penalty only where occupied evidence actually limits the stop.
    speed_cost = 0. if lateral_camera else speed_fraction * min(clearance, _obstacle_score(check))
    return change + .75 * (1. - speed_fraction) + clearance + speed_cost


def _separating_command(layers, footprint, limits, floors, speed, lookahead):
    """A forward-going adjustment away from a flank beside the starting body."""
    front, rear = footprint.front, footprint.rear
    gaps = [math.inf, math.inf]
    for square, _ in layers.layers:
        f, r = square.centers.T
        extent = local_path.RESOLUTION/2 * (abs(math.cos(square.yaw))+abs(math.sin(square.yaw))) + square.alignment_error
        flank = (f >= -rear-extent) & (f <= front+extent)
        for i, sign in enumerate((-1., 1.)):
            across = (sign*r)[flank & (sign*r > 0.)]
            if len(across):
                gaps[i] = min(gaps[i], float(across.min())-extent-footprint.half_width-footprint.clearance_margin_m)
    if min(gaps) >= PREFERRED_CLEARANCE_M or abs(gaps[0]-gaps[1]) < local_path.RESOLUTION:
        return None
    sign = 1. if gaps[1] < gaps[0] else -1.
    # A finite route may already steer away, and turning the other way at a
    # bend would compete with its committed corner. Only add a straight-lane correction.
    if abs(lookahead[1]) > local_path.RESOLUTION or lookahead[0] <= 0.:
        return None
    speed = min(limits[0][1], speed)
    lateral = abs(limits[1][1 if sign > 0. else 0])
    yaw = abs(limits[2][1 if sign > 0. else 0])
    if lateral:
        return speed, sign*min(lateral, max(floors[1], PREFERRED_CLEARANCE_M/2)), 0.
    if yaw:
        return speed, 0., sign*min(yaw, max(floors[3], yaw/2))
    return None


def pursuit_options(yaw_limit, scales=ROUTE_SPEED_SCALES, *, fallback_scales=()):
    headings = (yaw_limit, (0., 0.)) if any(yaw_limit) else (yaw_limit,)
    yield from product(headings, scales)
    yield from product(((0., 0.),), fallback_scales)


def score_candidate(command, trace, check, reference, previous, *, half_width, limits,
                    progress_scale, target, segments=None, initial_position=None, guidance=False, standing_bearing=None,
                    previous_acceleration=None, control_dt=.1, acceleration=_DEFAULT_ACCELERATION, scoring_horizon=None):
    """Score the held part of a physically admissible trace on one reference."""
    poses = trace.camera_poses if trace.mode == "camera_approx" else trace.body_poses
    if segments is None:
        segments = _route_segments(reference)
    count = trace.moving_count if scoring_horizon is None else min(trace.moving_count, max(2,bisect_right(trace.times,scoring_horizon)))
    end_pose = poses[count - 1]
    end_position, error, tangent = _project_to_route(end_pose[:2], reference, segments)
    start_body, end_body = trace.body_poses[0], trace.body_poses[count - 1]
    if trace.mode == "camera_approx":
        end_position = _project_to_route(end_body[:2], reference, segments)[0]
    if initial_position is None:
        initial_position = _project_to_route(start_body[:2], reference, segments)[0]
    progress = end_position - initial_position
    desired_heading = math.atan2(tangent[1], tangent[0])
    standing = not any(command[:2])
    if standing:
        desired_heading = standing_bearing
        if desired_heading is None:
            room = remaining_route_length(reference, segments=segments)
            desired_heading = _standing_bearing(segments, room)
    elif guidance and end_position < segments[-1].walked + segments[-1].length - local_path.RESOLUTION:
        # Aim back onto the route. Its tangent alone can reward driving
        # parallel to a shifted doorway approach with the body off-centre.
        desired_heading = math.atan2(reference[-1][1] - end_pose[1], reference[-1][0] - end_pose[0])
    heading_error = abs(math.remainder(end_pose[2] - desired_heading, math.tau))
    initial_error = abs(math.remainder(poses[0][2] - desired_heading, math.tau))
    if standing and not _aligns_requested_yaw(command[2], poses[0][2], end_pose[2], desired_heading):
        return None, progress, "insufficient_progress"
    if not standing and (progress <= 1e-8 or
                         (command[2] and heading_error > initial_error + .05 and
                          progress < .2*progress_scale)):
        return None, progress, "insufficient_progress"
    errors = [_project_to_route(p[:2], reference, segments)[1] for p in poses[:count:4]]
    # A reference approximates the free channel to grid resolution. Small
    # offsets remain soft. Sustained departures beyond a body half-width plus
    # one map cell leave this channel even when the footprint itself is clear.
    channel = max(local_path.RESOLUTION, half_width) + local_path.RESOLUTION
    full_end_error = (error if count == trace.moving_count else
                      _project_to_route(poses[trace.moving_count-1][:2], reference, segments)[1])
    if not standing and max(full_end_error, error, *errors) > channel:
        return None, progress, "off_route"
    path = 3.0 * (sum(errors) / len(errors)) / max(.15, half_width)
    along_route = -2.0 * progress / progress_scale
    obstacle = 0. if check is None else _obstacle_score(check)
    x_limit, y_limit, yaw_limit = limits
    smooth = .6 * (abs(command[0] - previous[0]) / max(.1, x_limit[1])
                   + abs(command[1] - previous[1]) / max(.1, max(abs(y_limit[0]), y_limit[1])))
    smooth += .75 * abs(command[2] - previous[2]) / max(.2, max(abs(yaw_limit[0]), yaw_limit[1]))
    heading = .45 * heading_error / max(.15, half_width) if guidance else .5 * heading_error / math.pi
    goal = 0.
    if target is not None:
        initial_range = math.dist(start_body[:2], target)
        end_range = math.dist(end_body[:2], target)
        goal = .10 * (end_range - initial_range) / max(1., initial_range)
    effort, jerk = _rate_cost(command, previous, acceleration, control_dt, previous_acceleration)
    return CandidateScore(path, along_route, obstacle, smooth, heading, goal, acceleration=effort, jerk=jerk), progress, None


def _rate_cost(command, previous, acceleration, dt, previous_acceleration):
    rates = tuple((v-old)/max(.001,dt) for v,old in zip(command,previous))
    effort = sum(min(1.,abs(a)/limit) for a,limit in zip(rates,acceleration))/3.
    jerk = (sum(min(1.,abs(a-old)/limit) for a,old,limit in zip(rates,previous_acceleration,acceleration))/3.
            if previous_acceleration is not None else 0.)
    # Additional acceleration while already translating consumes braking room.
    # Preserve the ability to start from rest or steer into a bend.
    accelerating = sum(min(1., abs(rate)/limit) for rate,old,limit in
                       zip(rates[:2], previous[:2], acceleration[:2]) if rate*old > 0.) / 3.
    return .15*effort + .3*accelerating, .45*jerk


def select(*, route, grid, geometry, half_width=None, measured, previous,
           x_limit, y_limit, yaw_limit, floors, target=None, stop_distance=0.,
           horizon=1.2, max_candidates=MAX_SEARCH_CANDIDATES, allow_yaw=True,
           acceleration=_DEFAULT_ACCELERATION, braking=_DEFAULT_BRAKING,
           candidate_commands: tuple[Twist, ...] = (), straight_handoff_limit=None, command_step=None,
           validate_candidate: Callable[[Twist, tuple[Pose, ...], float], CandidateCheck] | None = None,
           footprint_mode: Literal["body", "camera_approx"] = "body",
           rotation_center: tuple[float, float] | None = None, diagnostics: dict | None = None,
           footprint: FootprintSpec | None = None, latency_s=0., remembered=None,
           supported_region=None, terminal_boundary=None, occupied=None, alternate_routes=(),
           candidate_budget: CandidateBudget | None = None, motion_frame=(), measured_target=None,
           measured_standoff_m=None, preferred_standoff_m=None, view_bearing=None,
           guidance=False, follow_published=False, route_error=0., handoff_yaw_step=0., retry_from_rest=False,
           steering_horizon=None, lateral_step=0., clearance_evidence=None, goal_approach=False, stop_validator=None,
           motion=None, previous_acceleration=None) -> Choice | None:
    """Select a legal target velocity whose complete predicted stop is admissible.

    Routes, occupied cells and targets share the current grid frame. Each
    alternate uses the same physical context and optional full-stop validator.
    The validator receives the mode's reference poses and full stop time.
    Older callers pass a laterally padded half_width. A physical FootprintSpec
    carries its own single margin and takes precedence over that legacy width.
    A route is finite by default. A direct approach can use its geometric
    reference for steering when the physical proof independently enforces the
    original or measured target's standoff.
    """
    diag = diagnostics if diagnostics is not None else {}
    rejected = {}
    diag.update(sampled_candidates=0, admissible_candidates=0, physical_evaluations=0, bound_skips=0, response_reuse=0, rejected=rejected,
                reason="invalid_inputs", uncovered_families=[], considered_candidates=0,
                cached_candidates=0, reference_scores=0, scores_by_reference=[], refined_candidates=0, two_stage_evaluations=0)
    if (route is None or len(route) < 2 or grid is None or geometry is None
            or measured is None or max_candidates < 1 or not 0.1 <= horizon <= 3.
            or not 0. <= latency_s <= horizon or len(measured) != 3 or len(previous) != 3
            or not math.isfinite(stop_distance) or stop_distance < 0.
            or footprint_mode not in ("body", "camera_approx")):
        return None
    if not all(math.isfinite(float(v)) for v in (*measured, *previous, *acceleration, *braking,
                                                  *x_limit, *y_limit, *yaw_limit, *floors, *(rotation_center or ()))):
        return None
    if min(*acceleration, *braking) <= 0.:
        return None
    points = tuple((float(f), float(r)) for f, r in route)
    if target is not None and not all(map(math.isfinite, target)):
        return None
    routes = (points,) if follow_published else (points, *(tuple((float(f), float(r)) for f, r in alt) for alt in alternate_routes))
    if not all(len(ref) >= 2 and all(math.isfinite(f) and math.isfinite(r) for f, r in ref)
               for ref in routes):
        return None
    legacy_camera = footprint is None and footprint_mode == "camera_approx"
    if footprint is None:
        if half_width is None:
            return None
        if footprint_mode == "camera_approx" and validate_candidate is None:
            diag["reason"] = "missing_candidate_validator"
            return None
        footprint = FootprintSpec(geometry.front, geometry.rear, half_width, 0., footprint_mode)
    else:
        footprint_mode = footprint.mode
        half_width = footprint.half_width + footprint.clearance_margin_m
    if footprint_mode == "body" and target is not None:
        mount = geometry.base_from_optical
        if mount is None or not all(map(math.isfinite, (mount[0, 3], mount[1, 3]))):
            diag["reason"] = "invalid_camera_offset"
            return None
    if not allow_yaw:
        yaw_limit = (0., 0.)
    limits = (x_limit, y_limit, yaw_limit)
    # Branch restrictions (such as direct approach with no lateral motion)
    # narrow the negotiated chassis capabilities for this decision.
    capabilities = MotionCapabilities(limits, floors, acceleration, braking, previous, measured, command_step,
                                      motion.control_dt if motion is not None else .1)
    travel_limits = local_path.executable_limits(limits, (floors[0], floors[1], floors[3]))
    # A route may stop, change heading, and drive the next leg. Each
    # required signed turn still needs either legal standing or rolling yaw.
    topology_limits = local_path.executable_limits(limits, (floors[0], floors[1], min(floors[2:])))
    x_speed, y_speed = travel_limits[0][1], max(map(abs, travel_limits[1]))
    # Include residual/previous motion in the held-distance window. Both
    # references see the same window and score normalization.
    speed = max(math.hypot(x_speed, y_speed), math.hypot(*measured[:2]), math.hypot(*previous[:2]))
    coverage = max(.45, speed * horizon)
    if guidance:
        # Include the body length so bends are visible before the leading corners enter them.
        coverage += geometry.front + geometry.rear
    references = routes if follow_published else tuple(_score_route(ref, coverage) for ref in routes)
    if any(ref is None for ref in references):
        return None
    speed_now = math.hypot(*measured[:2])
    translation_speed = math.hypot(x_speed, y_speed)
    reachable = speed_now*horizon + .5*math.hypot(*acceleration[:2])*horizon*horizon
    progress_scale = max(.001, min(translation_speed*horizon, reachable))
    budget = candidate_budget if candidate_budget is not None else CandidateBudget(max_candidates)
    if budget.expired():
        diag["reason"] = "search_deadline"
        return None
    can_translate = True
    if follow_published and not math.isfinite(local_path.route_velocity_change(points, *travel_limits, previous)):
        executable_prefix, straight_entry = _rolling_prefix(points, travel_limits, previous)
        can_translate = bool(executable_prefix) and not straight_entry
        if can_translate:
            points = executable_prefix
            routes = references = (points,)
    profiles_by_route = tuple(build_reference(ref, capabilities) for ref in routes)
    # A body-origin differential pursuit point inside the footprint can chase
    # a grid bend the nose has already reached. Follow the path ahead of it.
    body_pursuit = follow_published and footprint_mode == "body" and not y_speed
    nose = geometry.front if body_pursuit else 0.
    lookaheads = tuple(max(adaptive_lookahead(profile, speed_now), min(nose, profile[-1].arc_length))
                       if profile else 0. for profile in profiles_by_route)
    scoring_windows = tuple(min(horizon, max(latency_s + capabilities.control_dt,
                            horizon/(1.+.15*speed_now*max((abs(p.curvature) for p in profile
                                                       if p.arc_length <= distance),default=0.))))
                            for profile,distance in zip(profiles_by_route,lookaheads))
    motion_costs = tuple(local_path.route_motion_costs(ref, *topology_limits, previous) for ref in routes)
    turn_then_drive = tuple(topology_limits != travel_limits and math.isfinite(min(cost))
                            and not math.isfinite(local_path.route_velocity_change(ref, *travel_limits, previous))
                            for ref, cost in zip(routes, motion_costs))
    # A short steering hint can extrapolate only on an explicitly requested
    # direct approach with independent physical standoff protection.
    has_standoff = ((target is not None and stop_distance > 0.) or
                    (measured_target is not None and (measured_standoff_m or 0.) > 0.))
    finite_route = not (goal_approach and has_standoff and len(routes) == 1 and not guidance and not follow_published)
    route_costs = tuple((.25*(1.-1./(1.+min(costs))) if len(routes)>1 else 0.)
                        if math.isfinite(min(costs)) else math.inf for costs in motion_costs)
    nominal = min(max(x_speed, y_speed), .35)
    turn_horizon = horizon if steering_horizon is None else steering_horizon
    reference_order = sorted(range(len(routes)), key=routes.__getitem__)
    preferences = (_preferred_command(references[i], nominal, turn_horizon, travel_limits[2],
                                      differential=guidance and not y_speed and footprint_mode == "body")
                   for i in reference_order if math.isfinite(route_costs[i]))
    preferred = tuple(tuple(min(hi, max(lo, v)) for v, (lo, hi) in zip(cmd, travel_limits)) for cmd in preferences)

    slots = min(budget.remaining, max_candidates)
    # Only reserve work for an abrupt release of an ongoing turn. Smaller
    # tracking corrections already use the regular route score and Driver ramp.
    transition_yaw = previous[2] - math.copysign(handoff_yaw_step, previous[2])
    ongoing_turn = bool(slots > 1 and handoff_yaw_step > 0. and any(previous[:2])
                        and abs(previous[2]) > 2 * handoff_yaw_step)
    transition_slot = ongoing_turn and (not follow_published or _valid_axis(transition_yaw, *yaw_limit, floors[3]))
    entry_slot = (slots > 1 and guidance and not follow_published and target is not None
                  and any(yaw_limit) and any(abs(r - ref[0][1]) >= local_path.RESOLUTION / 2
                                             for ref in routes for _, r in ref[1:]))
    slots -= int(transition_slot or entry_slot)
    obstacles = local_path.occupied_squares(grid[1]) if occupied is None else occupied
    context = MotionContext(measured, previous, horizon, latency_s, geometry, footprint, obstacles, remembered,
                            supported_region, target, stop_distance, acceleration, braking, rotation_center,
                            terminal_boundary, motion_frame, measured_target, measured_standoff_m, stop_validator)

    if clearance_evidence is None:
        supported = grid[0] | grid[1]
        ambiguous = getattr(grid, "ambiguous", None)
        if ambiguous is not None:
            supported &= ~ambiguous
        survey_view = local_path.GridTransform()
        measured_faces = None
    else:
        supported, survey_view, faces = clearance_evidence
        measured_faces = local_path.PreparedObstacleLayers(faces, ())
    survey = local_path.ClearanceSurvey(supported, survey_view)
    route_layers = context.prepared_layers
    if len(routes) > 1:
        # A public caller can supply a topology-only grid and empty hard layers.
        # Its occupancy is still a map prior, never a packet collision certificate.
        if not route_layers.layers and clearance_evidence is None:
            route_layers = local_path.PreparedObstacleLayers(grid[1], ())
        clearance_costs = []
        for ref, (fixed, steered) in zip(routes,motion_costs):
            if budget.expired():
                diag["reason"] = "search_deadline"
                return None
            if not math.isfinite(min(fixed, steered)):
                clearance_costs.append(math.inf)
                continue
            clearance_costs.append(4.*local_path.route_clearance_cost(
                ref, route_layers, geometry, half_width, lateral=fixed <= steered,
                margin=footprint.clearance_margin_m, measured_faces=measured_faces, unknown=survey))
    else:
        clearance_costs = (0.,)
    lookahead = lookaheads[0]
    def separating_on(ref, cost):
        segments = _route_segments(ref)
        if not segments or not math.isfinite(cost):
            return None
        room = remaining_route_length(ref, segments=segments)
        return _separating_command(measured_faces if measured_faces is not None else context.prepared_layers,
                                   footprint, travel_limits, floors, x_speed, _lookahead_point(segments, room, lookahead))
    separating_by_ref = tuple(separating_on(ref, cost) for ref, cost in zip(routes,route_costs))
    separating_commands = sorted({cmd for cmd in separating_by_ref if cmd is not None})
    profiles = {}
    def profile_for(trace, check):
        if trace.command not in profiles:
            if check.min_clearance_m >= PREFERRED_CLEARANCE_M and survey.covers_bounds(
                    check.swept_bounds, PREFERRED_CLEARANCE_M):
                profiles[trace.command] = local_path.ClearanceProfile(PREFERRED_CLEARANCE_M, PREFERRED_CLEARANCE_M,
                                                                     0., 0., 0., 0.)
            else:
                profiles[trace.command] = stopping_clearance_profile(trace, footprint, context.prepared_layers,
                                                                     PREFERRED_CLEARANCE_M, survey)
        return profiles[trace.command]

    outcomes = budget.for_context(context)

    def prediction_for(command, new_slot):
        if budget.expired() or diag["considered_candidates"] >= max_candidates:
            return None
        if command in outcomes:
            diag["cached_candidates"] += 1
        elif new_slot and budget.remaining > 0:
            if budget.predictions is None:
                trace = context.predict(command)
            else:
                trace, reused = budget.predictions.get(context, command)
                diag["response_reuse"] += int(reused)
            outcomes[command] = trace, None
            budget.remaining -= 1
            diag["sampled_candidates"] += 1
        else:
            return None
        diag["considered_candidates"] += 1
        return outcomes[command][0]

    def physical_check(command, prediction):
        check = outcomes[command][1]
        if check is None and not budget.expired():
            check = context.evaluate(prediction)
            outcomes[command] = prediction, check
            diag["physical_evaluations"] += 1
        return check

    # Check the finite endpoint and progress on each actual reference before
    # its scoring polyline is extended to the common lookahead.
    def finite_reference(ref, straight_entry=False):
        segments = _route_segments(ref)
        return ref, segments, remaining_route_length(ref, segments=segments) - route_error, straight_entry

    whole = tuple(finite_reference(ref) for ref in routes)
    if any(not segments for _, segments, _, _ in whole):
        return None
    standing_bearings = tuple(_standing_bearing(segments, remaining_route_length(ref, segments=segments))
                              for ref, segments, _, _ in whole)
    # A translating packet cannot pass a corner that requires a standing
    # turn. A standing packet is checked against the original finite route.
    rolling = tuple(finite_reference(*_rolling_prefix(ref, travel_limits, previous)) if required else full
                    for ref, required, full in zip(routes, turn_then_drive, whole))
    finite_checks = {}

    def reference_rejection(prediction, index, stage=None):
        identity = prediction.command, index, stage
        if identity not in finite_checks:
            ref, segments, room, straight_entry = (rolling if any(prediction.command[:2]) else whole)[index]
            if not ref:
                reason = "unreachable_reference"
            elif prediction.travel_bound_m > room:
                reason = "insufficient_room"
            elif recovery_progress(ref, prediction, footprint.half_width, segments=segments,
                                   straight_entry=straight_entry, route_error=route_error) is None:
                reason = "insufficient_progress"
            else:
                reason = None
            finite_checks[identity] = reason
        return finite_checks[identity]

    refine_slots = min(12, slots//4) if slots >= 24 else 0
    # A committed route can extend behind the robot and beyond the current
    # motion window. Only nearby bends justify a staged or refined request.
    def nearby_bend(index, profile):
        remaining = whole[index][2] + route_error
        start = profile[-1].arc_length - remaining
        end = start + max(lookaheads[index], min(reachable, speed*scoring_windows[index]))
        return any(start <= sample.arc_length <= end and abs(sample.curvature) > .08
                   for sample in profile[1:-1])

    bend = any(nearby_bend(i, profile) for i, profile in enumerate(profiles_by_route))
    stage_slots = min(3, refine_slots//3) if bend and latency_s < .6*horizon else 0

    def route_score(command, trace, check, index, *, future=False):
        return score_candidate(
            command, trace, check, references[index], previous, half_width=half_width,
            limits=limits, progress_scale=progress_scale, target=target,
            segments=score_segments[index], guidance=guidance, standing_bearing=standing_bearings[index],
            previous_acceleration=previous_acceleration, control_dt=capabilities.control_dt,
            acceleration=acceleration, scoring_horizon=None if future else scoring_windows[index])

    score_segments = tuple(_route_segments(ref) for ref in references)

    def stage_cost(cmd, index):
        if (diag["two_stage_evaluations"] >= stage_slots or budget.expired()
                or budget.remaining <= 0 or diag["considered_candidates"] >= max_candidates
                or not cmd[2] or not any(cmd[:2])):
            return None
        continuation = packet_command((cmd[0], cmd[1], 0.), cmd, command_step)
        if continuation == cmd or not _legal_command(continuation, limits, floors):
            return None
        stage = (.6*horizon, continuation)
        if budget.predictions is None:
            trace = context.predict(cmd, stage)
        else:
            trace, reused = budget.predictions.get(context, cmd, stage)
            diag["response_reuse"] += int(reused)
        budget.remaining -= 1
        diag["sampled_candidates"] += 1
        diag["considered_candidates"] += 1
        diag["two_stage_evaluations"] += 1
        diag["physical_evaluations"] += 1
        physical = context.evaluate(trace)
        if not physical.accepted or (finite_route and reference_rejection(trace, index, stage)):
            return None
        poses = trace.camera_poses if footprint_mode == "camera_approx" else trace.body_poses
        if validate_candidate is not None and not validate_candidate(cmd, poses, trace.duration).accepted:
            return None
        future, _, _ = route_score(cmd, trace, physical, index, future=True)
        if future is None:
            return None
        profile = stopping_clearance_profile(trace, footprint, context.prepared_layers, PREFERRED_CLEARANCE_M, survey)
        return replace(future, obstacle=_obstacle_score(physical, profile)).total, continuation

    def record(choice):
        if choice is not None:
            profile = profiles.get(choice.command)
            if profile is not None:
                index = choice.reference_index
                # Keep exact clearance-sensitive actions local to their own
                # stopped sweep; pruning a different command cannot affect them.
                preserve = finite_route and (turn_then_drive[index] or separating_by_ref[index] is not None
                                             or choice.check.min_clearance_m < PREFERRED_CLEARANCE_M
                                             or 1e-8 < profile.cost < 1.-1e-8)
                ref, _, _, straight_entry = (rolling if any(choice.command[:2]) else whole)[index]
                choice = replace(choice, executable_prefix=ref if finite_route else (), preserve_clearance_command=preserve,
                                 straight_entry=finite_route and straight_entry)
                diag["clearance_profile"] = dict(minimum_m=profile.minimum, exit_m=profile.exit,
                                                 low_length_m=profile.low_distance, low_time_s=profile.low_extent,
                                                 mean_shortfall=profile.exposure,
                                                 observed_support=survey.view is not None and survey.observed is not None and bool(survey.observed.any()))
        return choice

    def interpolate(choice, room=math.inf):
        if (not (transition_slot or entry_slot) or choice is None or not any(choice.command[:2]) or budget.expired()
                or finite_route and reference_rejection(choice.trace, choice.reference_index) is not None):
            return choice
        vx, vy, wz = choice.command
        delta = wz - previous[2]
        entry_yaw = 0.
        if entry_slot and vx > 0. and vy == 0.:
            # Track the selected reference at the incoming forward speed.
            # The first packet can turn without reopening the route decision.
            body_origin = ((rotation_center or (-geometry.lens_front_offset, 0.))
                           if footprint_mode == "camera_approx" else (0., 0.))
            tracked = track_route(routes[choice.reference_index], vx, horizon, yaw_limit,
                                  body_origin=body_origin, lateral=False,
                                  lookahead_m=lookaheads[choice.reference_index], yaw_floor=floors[3])
            route_yaw = tracked[0][2] if tracked is not None else 0.
            if wz * route_yaw >= 0. and abs(wz) < abs(route_yaw):
                entry_yaw = route_yaw
            elif not wz:
                return choice
        if entry_yaw:
            command = vx, 0., entry_yaw
        else:
            if not transition_slot or abs(wz) >= handoff_yaw_step or abs(delta) <= 2 * handoff_yaw_step:
                return choice
            command = vx, vy, previous[2] + math.copysign(handoff_yaw_step, delta)
        command = packet_command(command, previous, command_step)
        if not _legal_command(command, limits, floors):
            return choice
        prediction = prediction_for(command, True)
        if (prediction is None or prediction.travel_bound_m > room
                or finite_route and reference_rejection(prediction, choice.reference_index) is not None):
            return choice
        reference = points if follow_published else references[choice.reference_index]
        components, progress, _ = score_candidate(
            command, prediction, None, reference, previous, half_width=half_width, limits=limits,
            progress_scale=progress_scale, target=target, guidance=guidance)
        if components is None or progress < choice.progress - local_path.RESOLUTION / 2:
            return choice
        check = physical_check(command, prediction)
        if check is None or not check.accepted or budget.expired():
            return choice
        poses = prediction.camera_poses if footprint_mode == "camera_approx" else prediction.body_poses
        if validate_candidate is not None and not validate_candidate(command, poses, prediction.duration).accepted:
            return choice
        obstacle = _obstacle_score(check, profile_for(prediction, check))
        if obstacle > choice.components.obstacle + local_path.RESOLUTION/PREFERRED_CLEARANCE_M:
            return choice
        components = replace(components, obstacle=obstacle,
                             route_change=choice.components.route_change,
                             route_clearance=choice.components.route_clearance)
        diag["entry_arc_selected" if entry_yaw else "handoff_yaw_interpolated"] = True
        diag["admissible_candidates"] += 1
        return Choice(command, poses[:prediction.moving_count], components.total, progress,
                      check.min_clearance_m, prediction, check, components, choice.reference_index)

    if follow_published:
        can_translate = can_translate or rolling[0][3]
        separating = separating_by_ref[0]
        # Pursuit has priority. Recovery stays on this exact finite reference.
        body_origin = ((rotation_center or (-geometry.lens_front_offset, 0.))
                       if footprint_mode == "camera_approx" else (0., 0.))
        lookahead = lookaheads[0]
        segments = _route_segments(points)
        room = remaining_route_length(points, segments=segments)
        if footprint_mode == "camera_approx" and not y_speed and lookahead < .45:
            # A short lookahead can miss a bend or steer toward the previous leg.
            near = _lookahead_point(segments, room, lookahead)[1] - body_origin[1]
            ahead = _lookahead_point(segments, room, .45)[1] - body_origin[1]
            half_cell = local_path.RESOLUTION / 2
            if abs(ahead) >= half_cell and (abs(near) < half_cell or near * ahead < 0.):
                lookahead = .45
        best = None
        best_rank = None
        swept_into_obstacle = skip_turn_samples = False
        try_sidestep = (bool(y_speed) and 0. < handoff_yaw_step < floors[3] and view_bearing is None
                        and (previous[2] != 0. or abs(measured[2]) > STILL_YAW))
        ramping_lateral = previous[1] if abs(measured[1]) < floors[1] else 0.
        scales = ROUTE_SPEED_SCALES[:len(ROUTE_SPEED_SCALES) - int(ongoing_turn)]
        fallback_scales = ()
        if (y_speed and floors[3] > 0.) or (not y_speed and footprint_mode == "camera_approx"):
            # Keep the normal pursuit ranking. Try the freed slot and a
            # lower forward speed only when the turn sweep left no successor.
            if ongoing_turn and not transition_slot:
                fallback_scales = ROUTE_SPEED_SCALES[-1:]
            if floors[0] <= x_speed * ROUTE_CRAWL_SCALE:
                fallback_scales += (ROUTE_CRAWL_SCALE,)
        pursuit_slots = slots if y_speed and slots >= 8 else max(1, slots - min(2, slots // 3))
        tried = set()
        room_excluded = set()
        diag["finite_room_exclusions"] = []
        pursuit_incomplete = False
        options = list(pursuit_options(yaw_limit, scales, fallback_scales=fallback_scales)) if can_translate else []
        if separating is not None:
            options.insert(1, (None, 1.))
            diag["uncovered_families"].append("separating")
        for steering, scale in options:
            attempt_window = budget.time_left() if budget.time_left is not None else None
            if attempt_window is not None and attempt_window <= 0.:
                pursuit_incomplete = True
                break
            if scale in fallback_scales and (best is not None or not swept_into_obstacle):
                break
            separate = steering is None
            if separate:
                hold_heading = False
                command = separating
            else:
                hold_heading = steering != yaw_limit
                if hold_heading and not (try_sidestep or (best is None and swept_into_obstacle)):
                    break
                if skip_turn_samples and not hold_heading:
                    continue
                tracked = track_route(points, x_speed * scale, horizon, steering,
                                      body_origin=body_origin, lateral=bool(y_speed), lookahead_m=lookahead,
                                      yaw_floor=floors[3], lateral_floor=floors[1],
                                      view_bearing=view_bearing, steering_horizon=steering_horizon,
                                      hold_heading=hold_heading, motion=motion, reference=profiles_by_route[0],
                                      ramping_lateral=ramping_lateral, lateral_step=lateral_step,
                                      previous_yaw=previous[2], measured_yaw=measured[2], yaw_step=handoff_yaw_step)
                if tracked is None:
                    break
                command, room = tracked
            command = packet_command(command, previous, command_step)
            if separate and (not _legal_command(command, limits, floors)
                             or any(bool(a) != bool(b) or a*b < 0. for a,b in zip(separating, command))):
                diag.setdefault("unreachable_families", []).append("separating")
                diag["uncovered_families"].remove("separating")
                continue
            if (not any(command[:2]) or not _legal_command(command, limits, floors)
                    or (hold_heading and not command[1] and not swept_into_obstacle)):
                continue
            if command in tried:
                if separate:
                    diag["uncovered_families"].remove("separating")
                    category = "finite_room_exclusions" if command in room_excluded else "covered_families"
                    diag.setdefault(category, []).append("separating")
                continue
            new_limit = slots if best else min(slots, pursuit_slots)
            prediction = prediction_for(command, diag["sampled_candidates"] < new_limit)
            if prediction is None:
                pursuit_incomplete = True
                continue
            tried.add(command)
            if prediction.travel_bound_m > room - route_error:
                room_excluded.add(command)
                if separate:
                    diag["uncovered_families"].remove("separating")
                    diag["finite_room_exclusions"].append("separating")
                rejected["insufficient_room"] = rejected.get("insufficient_room", 0) + 1
                continue
            check = physical_check(command, prediction)
            if check is None or budget.expired():
                break
            if separate:
                diag["uncovered_families"].remove("separating")
                diag.setdefault("covered_families", []).append("separating")
            if not check.accepted:
                swept_into_obstacle |= bool(command[2] and check.reason in ("footprint_collision", "remembered_obstacle"))
                rejected[check.reason] = rejected.get(check.reason, 0) + 1
                continue
            poses = prediction.camera_poses if footprint_mode == "camera_approx" else prediction.body_poses
            if validate_candidate is not None:
                visible = validate_candidate(command, poses, prediction.duration)
                if not visible.accepted:
                    rejected[visible.reason] = rejected.get(visible.reason, 0) + 1
                    continue
            start = _project_to_route(prediction.body_poses[0][:2], points, segments)[0]
            progress = _project_to_route(prediction.body_poses[prediction.moving_count - 1][:2], points, segments)[0] - start
            if progress <= 0. or reference_rejection(prediction, 0) is not None:
                continue
            components = CandidateScore(0., -progress, _obstacle_score(check, profile_for(prediction, check)), 0., 0., 0.)
            diag["admissible_candidates"] += 1
            cost = pursuit_cost(command, previous, max(x_speed, y_speed), yaw_limit, check,
                                profile=profile_for(prediction, check), lateral_camera=bool(y_speed) and footprint_mode == "camera_approx")
            # Among complete safe stops, prefer one with room for the next feedback update.
            # If every safe arc is close, keep the normal pursuit ranking.
            near_limit = (preferred_standoff_m is not None and measured_target is not None
                          and minimum_target_distance(prediction, measured_target[0])
                          < preferred_standoff_m + measured_target[1])
            cost += sum(_rate_cost(command, previous, acceleration, capabilities.control_dt, previous_acceleration))
            rank = near_limit, cost
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = Choice(command, poses[:prediction.moving_count], components.total, progress,
                              check.min_clearance_m, prediction, check, components, route_recovery=separate)
                best_room = room - route_error
            if attempt_window is not None:
                remaining = budget.time_left()
                if 0. < remaining <= attempt_window - remaining:
                    # Another complete check may consume the remaining search
                    # window. Return the proved command for normal publication.
                    count = diag["admissible_candidates"]
                    diag.update(reference_scores=count, scores_by_reference=[count], reason=None)
                    return record(best)
            # Slower collinear packets cannot gain survey support when even
            # the whole interval of their possible body centers is unobserved.
            straight_unknown = False
            if (scale == 1. and not y_speed and not any((*command[1:], *previous[1:], *measured[1:]))
                    and min(command[0], previous[0], measured[0]) >= 0. and check.min_clearance_m >= PREFERRED_CLEARANCE_M
                    and profile_for(prediction, check).cost >= 1.-1e-10):
                shift = (footprint.front - footprint.rear)/2
                endpoints = [(poses[i][0]+shift, poses[i][1]) for i in (0,-1)]
                straight_unknown = survey.unsupported_centers(endpoints)
            if (scale == 1. and not near_limit and (profile_for(prediction, check).cost == 0. or straight_unknown)
                    and command[2] * previous[2] >= 0.):
                if not try_sidestep and (separating is None or separate):
                    break
                skip_turn_samples = True
        if (best is not None and refine_slots and not best.route_recovery and bend
                and not (swept_into_obstacle and not best.command[2])):
            # The committed channel remains fixed. Compare nearby requests
            # with the same held/stopping footprint and publisher constraints.
            anchor_score, _, _ = route_score(best.command, best.trace, best.check, 0)
            anchor_cost = (replace(anchor_score, obstacle=_obstacle_score(best.check, profile_for(best.trace, best.check))).total
                           if anchor_score is not None else math.inf)
            stage = stage_cost(best.command, 0)
            if stage is not None:
                anchor_cost = min(anchor_cost, .6*anchor_cost + .4*stage[0])
            for raw in _neighbours(best.command, limits, floors, .06):
                # Differential pursuit already picked the yaw toward the path.
                # A coordinate perturbation can turn away while scoring well
                # on the short translation. Keep its checked steering request.
                if body_pursuit and raw[2] != best.command[2]:
                    continue
                command = packet_command(raw, previous, command_step)
                if (diag["refined_candidates"] >= refine_slots or budget.expired()
                        or budget.remaining <= int(transition_slot) or diag["considered_candidates"] >= max_candidates):
                    break
                if command in tried or not _legal_command(command, limits, floors) or not any(command[:2]):
                    continue
                tried.add(command)
                diag["refined_candidates"] += 1
                trace = prediction_for(command, True)
                if trace is None or reference_rejection(trace, 0) is not None:
                    continue
                check = physical_check(command, trace)
                if check is None or not check.accepted:
                    continue
                poses = trace.camera_poses if footprint_mode == "camera_approx" else trace.body_poses
                if validate_candidate and not validate_candidate(command, poses, trace.duration).accepted:
                    continue
                components, progress, _ = route_score(command, trace, check, 0)
                if components is None:
                    continue
                components = replace(components, obstacle=_obstacle_score(check, profile_for(trace,check)))
                cost = components.total
                stage = stage_cost(command, 0)
                if stage is not None:
                    cost = min(cost, .6*cost + .4*stage[0])
                near_limit = (preferred_standoff_m is not None and measured_target is not None
                              and minimum_target_distance(trace, measured_target[0]) < preferred_standoff_m + measured_target[1])
                if (near_limit, cost) < (best_rank[0], anchor_cost):
                    anchor_cost = cost
                    best_rank = (near_limit, cost)
                    best = Choice(command, poses[:trace.moving_count], components.total, progress,
                                  check.min_clearance_m, trace, check, components)
                diag["admissible_candidates"] += 1
        if best is not None:
            diag.update(reference_scores=diag["admissible_candidates"],
                        scores_by_reference=[diag["admissible_candidates"]], reason=None)
            choice = best if best.route_recovery else interpolate(best, best_room)
            if not budget.expired():
                return record(choice)
            diag["reason"] = "search_deadline"
            return None
        remaining = remaining_route_length(points, segments=segments)
        room = remaining - route_error
        diag.setdefault("covered_families", [])
        if room <= 0.:
            rejected["insufficient_room"] = rejected.get("insufficient_room", 0) + 1
        else:
            seeds, unreachable = _route_recovery_commands(points, segments, limits, floors, previous, command_step, lookahead)
            diag.setdefault("unreachable_families", []).extend(unreachable)
            diag["uncovered_families"].extend(seeds.values())
            for command, family in seeds.items():
                if not can_translate and any(command[:2]):
                    diag["uncovered_families"].remove(family)
                    diag["unreachable_families"].append(family)
                    continue
                if budget.expired():
                    break
                if command in tried:
                    diag["uncovered_families"].remove(family)
                    category = "finite_room_exclusions" if command in room_excluded else "covered_families"
                    diag[category].append(family)
                    continue
                prediction = prediction_for(command, True)
                if prediction is None:
                    continue
                if budget.expired():
                    break
                reason = None
                ref, ref_segments, ref_room, straight_entry = (rolling if any(command[:2]) else whole)[0]
                if prediction.travel_bound_m > min(room, ref_room):
                    reason = "insufficient_room"
                else:
                    check = physical_check(command, prediction)
                    if check is None or budget.expired():
                        break
                    reason = check.reason if not check.accepted else None
                    poses = prediction.camera_poses if footprint_mode == "camera_approx" else prediction.body_poses
                    if reason is None and validate_candidate is not None:
                        visible = validate_candidate(command, poses, prediction.duration)
                        if not visible.accepted:
                            reason = visible.reason or "candidate_guard"
                    if reason is None:
                        progress = recovery_progress(ref, prediction, half_width, segments=ref_segments,
                                                     straight_entry=straight_entry, route_error=route_error)
                        if progress is None:
                            reason = "insufficient_progress"
                if budget.expired():
                    break
                diag["uncovered_families"].remove(family)
                category = "finite_room_exclusions" if reason == "insufficient_room" else "covered_families"
                diag[category].append(family)
                if reason is not None:
                    rejected[reason] = rejected.get(reason, 0) + 1
                    continue
                cost = pursuit_cost(command, previous, max(x_speed, y_speed), yaw_limit, check,
                                    profile=profile_for(prediction, check))
                rank = (not any(command[:2]), cost)
                diag["admissible_candidates"] += 1
                if best_rank is None or rank < best_rank:
                    components = CandidateScore(0., -progress, _obstacle_score(check, profile_for(prediction, check)), 0., 0., 0.)
                    best = Choice(command, poses[:prediction.moving_count], components.total, progress,
                                  check.min_clearance_m, prediction, check, components, route_recovery=True)
                    best_rank = rank
        if budget.expired():
            diag["reason"] = "search_deadline"
            return None
        if best is not None:
            diag.update(reference_scores=diag["admissible_candidates"], scores_by_reference=[diag["admissible_candidates"]], reason=None)
            return record(best)
        diag["committed_search_complete"] = (room <= 0. or (not pursuit_incomplete and not diag["uncovered_families"]
                                             and not diag.get("unreachable_families")))
        diag["reason"] = ("candidate_budget" if diag["uncovered_families"] or pursuit_incomplete and room > 0.
                          else "no_admissible_candidates")
        return None
    straight = (x_speed, 0., 0.)
    continuing = previous == straight
    straight_reference = (len(routes) == 1 and candidate_budget is not None and target is not None and target[0] > 0.
                          and abs(math.atan2(target[1], target[0])) <= .1
                          and all(f >= 0. and abs(r) <= (max(1e-8, min(local_path.RESOLUTION / 2, .1 * f))
                                                         if continuing else 1e-8)
                                  for f, r in references[0]))

    # Only this one straight command may retain the incoming tracking speed.
    # A close obstacle or a stop beyond the observed reference restores the detour limit.
    handoff = (previous[0], 0., 0.)
    try_handoff = (len(routes) == 1 and straight_handoff_limit is not None and x_speed < previous[0] <= straight_handoff_limit
                   and previous[0] >= floors[0] and not previous[1] and straight_reference and slots > 1
                   and all(f >= 0. and abs(r) <= local_path.RESOLUTION / 2 for f, r in route))

    slots -= stage_slots
    family_commands = []
    family_packets = set()
    def commands():
        # The legal previous twist is normally the first seed. Build the rest
        # only if its full current-view check or the straight preference fails.
        first = (straight_reference and continuing and slots == MAX_SEARCH_CANDIDATES
                 and _legal_command(previous, limits, floors))
        if try_handoff:
            yield handoff
        if first:
            yield previous
        recovery_speed = local_path.RESOLUTION / horizon if retry_from_rest else 0.
        twist_seeds = tuple(min(ref, key=lambda p: abs(p.arc_length-distance)).reference_twist
                            for ref,distance in zip(profiles_by_route,lookaheads) if ref)
        extra = (*separating_commands, *candidate_commands)
        distinct, missing = _commands(previous, measured, (*preferred, *twist_seeds), limits, floors, extra,
                                      max_candidates-refine_slots-stage_slots, recovery_speed=recovery_speed, requested=family_commands)
        family_packets.update(packet_command(cmd, previous, command_step) for _,cmd in family_commands)
        diag["uncovered_families"] = missing
        cached = (cmd for cmd in outcomes if _legal_command(cmd, limits, floors))
        shaped = (packet_command(cmd, previous, command_step) for cmd in (*distinct, *cached))
        seen = dict.fromkeys(shaped)
        for cmd in seen:
            if (not first or cmd != previous) and _legal_command(cmd, limits, floors):
                yield cmd

        if refine_slots and entries and not budget.expired() and slots:
            # Anchor refinement on the best checked coarse sample; a blocked
            # coarse search spends the reserve on broader exploration.
            anchor = None
            for _, _, cmd, scores, _ in sorted(entries, key=lambda entry: entry[0]):
                if scores and admissible(cmd) is not None:
                    anchor = cmd
                    break
            centers = (anchor,) if anchor is not None else (*preferred, previous)
            added = 0
            for fraction in ((.06, .03, .12) if anchor is not None else (.3,.5)):
                for center in centers:
                    for raw in _neighbours(center, limits, floors, fraction):
                        cmd = packet_command(raw, previous, command_step)
                        if cmd not in seen and _legal_command(cmd, limits, floors):
                            seen[cmd] = None
                            added += 1
                            diag["refined_candidates"] += 1
                            yield cmd
                            if added >= refine_slots:
                                return

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    checked_commands = {}
    def admissible(cmd):
        if cmd not in checked_commands:
            checked_commands[cmd] = validate(cmd)
        return checked_commands[cmd]

    def validate(cmd):
        prediction, check = outcomes[cmd]
        if check is None:
            if budget.expired():
                return None
            check = context.evaluate(prediction)
            outcomes[cmd] = prediction, check
            diag["physical_evaluations"] += 1
        if not check.accepted:
            reason = "collision" if legacy_camera and check.reason == "footprint_collision" else check.reason
            reject(reason)
            return None
        poses = prediction.camera_poses if footprint_mode == "camera_approx" else prediction.body_poses
        if validate_candidate is not None:
            checked = validate_candidate(cmd, poses, prediction.duration)
            if not checked.accepted:
                reject(checked.reason or "candidate_guard")
                return None
        return prediction, check, poses

    best = None
    scores_by_reference = [0] * len(references)
    segments_by_reference = score_segments
    initial_positions = None
    bounded = candidate_budget is not None
    entries = []
    first_checked = None
    straight_check = None
    # Reserve a physical representative for each materially different requested heading.
    # Identical shaped twists share one check, but scoring one twist on every reference
    # cannot establish that all their requested directions were tried.
    def direction(command):
        return tuple(int(np.sign(x)) for x in command[1:])
    pending = {direction(pref) for pref in preferred}
    pending.update(direction(cmd) for cmd in separating_commands)
    attempted = set()
    def report_directions():
        diag["covered_directions"] = sorted(attempted)
        diag["uncovered_directions"] = sorted(pending)
        if family_commands:
            covered, uncovered, unreachable = set(), set(), set()
            for name, seed in family_commands:
                shaped = packet_command(seed, previous, command_step)
                if not _legal_command(shaped, limits, floors) or any(
                        bool(a) != bool(b) or a*b < 0. for a,b in zip(seed,shaped)):
                    unreachable.add(name)
                elif shaped in checked_commands and outcomes[shaped][1] is not None:
                    covered.add(name)
                else:
                    uncovered.add(name)
            diag["covered_families"] = sorted(covered)
            diag["uncovered_families"] = sorted(uncovered)
            diag["unreachable_families"] = sorted(unreachable)
    skipped_for_slots = False
    for ordinal, cmd in enumerate(commands()):
        if budget.expired():
            break
        if cmd in outcomes:
            prediction, check = outcomes[cmd]
            diag["cached_candidates"] += 1
        elif slots:
            if budget.predictions is None:
                prediction = context.predict(cmd)
            else:
                prediction, reused = budget.predictions.get(context, cmd)
                diag["response_reuse"] += int(reused)
            check = None
            outcomes[cmd] = prediction, check
            slots -= 1
            budget.remaining -= 1
            diag["sampled_candidates"] += 1
        else:
            skipped_for_slots = True
            continue
        diag["considered_candidates"] += 1
        if initial_positions is None:
            start = prediction.body_poses[0][:2]
            initial_positions = tuple(_project_to_route(start, ref, segments)[0]
                                      for ref, segments in zip(references, segments_by_reference))
        scores, rejection = [], None
        for index, reference in enumerate(references):
            scores_by_reference[index] += 1
            unreachable = not math.isfinite(route_costs[index])
            if unreachable and (len(routes) > 1 or guidance):
                rejection = "unreachable_reference"
                continue
            components, progress, reason = score_candidate(
                cmd, prediction, None, reference, previous, half_width=half_width, limits=limits,
                progress_scale=progress_scale, target=target, segments=segments_by_reference[index],
                initial_position=initial_positions[index], guidance=guidance, standing_bearing=standing_bearings[index],
                previous_acceleration=previous_acceleration, control_dt=capabilities.control_dt, acceleration=acceleration,
                scoring_horizon=scoring_windows[index])
            if components is not None:
                if finite_route:
                    # A sole finite leg can still accept a short axial entry.
                    # A protected direct target bearing is only a steering hint.
                    if unreachable and any(cmd[:2]) and any(
                            _project_to_route(pose[:2], routes[index], whole[index][1])[1] > local_path.RESOLUTION
                            for pose in prediction.body_poses):
                        rejection = "unreachable_reference"
                        continue
                    rejection = reference_rejection(prediction, index)
                    if rejection is not None:
                        continue
                if separating_by_ref[index] is not None:
                    components = replace(components, path=.25*components.path, smooth=.2*components.smooth)
                components = replace(components, route_change=route_costs[index] if math.isfinite(route_costs[index]) else 0.,
                                     route_clearance=clearance_costs[index] if math.isfinite(clearance_costs[index]) else 0.)
                scores.append((components, progress, index))
            else:
                rejection = reason
        witness = direction(cmd) in pending and any(cmd[:2])
        if bounded and not scores:
            # After the first physical obstruction, cover each legal family
            # through its stop even if route scoring alone rules it out.
            # This distinguishes exhausted physical alternatives from timeout.
            if (cmd in family_packets and diag["physical_evaluations"] and
                    rejection in ("insufficient_progress", "off_route") and admissible(cmd) is None):
                continue
            reject(rejection)
            continue
        retaining_speed = try_handoff and cmd == handoff
        capped_straight = (ordinal == 0 and straight_reference and cmd == straight
                           and (continuing or (not any(previous) and x_speed == nominal)))
        early_translation = budget.short_window() and any(cmd[:2]) and not retaining_speed and first_checked is None
        # Complete one translating candidate before spending the time budget
        # ranking alternatives. Its braking and visibility checks still apply.
        seed = budget.time_left is not None and first_checked is None and any(cmd[:2]) and not retaining_speed
        preferred_check = (retaining_speed or capped_straight) and bool(scores) and scores[0][2] == 0
        representative = bounded and cmd in family_packets and not budget.short_window()
        if scores and (preferred_check or early_translation or seed or representative or witness and bounded):
            checked = admissible(cmd)
            if witness and outcomes[cmd][1] is not None:
                pending.discard(direction(cmd))
                attempted.add(direction(cmd))
            if checked is None:
                continue
            prediction, check, poses = checked
            if capped_straight:
                straight_check = checked
            obstacle = _obstacle_score(check, profile_for(prediction, check))
            components, progress, index = (scores[0] if preferred_check and not early_translation
                                           else min(scores, key=lambda item: (item[0].total, routes[item[2]])))
            components = replace(components, obstacle=obstacle)
            choice = Choice(cmd, poses[:prediction.moving_count], components.total, progress,
                            check.min_clearance_m, prediction, check, components, index)
            if preferred_check and obstacle == 0. and len(routes) == 1 and (not retaining_speed or all(
                    0. <= f <= route[-1][0] and abs(r) <= local_path.RESOLUTION / 2 for f, r, _ in poses)):
                diag.update(admissible_candidates=1, reference_scores=sum(scores_by_reference),
                            scores_by_reference=scores_by_reference, reason=None)
                report_directions()
                return record(interpolate(choice))
            if not retaining_speed and (first_checked is None or choice.score < first_checked.score):
                first_checked = choice
        if retaining_speed:
            continue  # Ordinary detour ranking only admits speeds inside its cap.
        lower = min(((score.total, routes[index], index, ordinal) for score, _, index in scores),
                    default=(math.inf, (), 0, ordinal))
        entries.append((lower, ordinal, cmd, scores, rejection))

    report_directions()
    if not diag["considered_candidates"]:
        if budget.expired():
            diag["reason"] = "search_deadline"
        else:
            diag["reason"] = "sample_budget_exhausted" if slots == 0 else "no_legal_commands"
        return None

    # Collision cost is nonnegative. Only skip when neither route smoothness
    # nor the tracking score can beat an already physically admitted winner.
    score_band = local_path.RESOLUTION / progress_scale
    def ranking_bound(entry):
        (score, reference, index, ordinal), _, cmd, _, _ = entry
        if cmd == previous and cmd[0] > 0. and (cmd[1] or cmd[2]):
            score -= score_band
        return guidance and not any(cmd[:2]), score, reference, cmd

    if bounded:
        entries.sort(key=ranking_bound)
    best_key = None
    retained = None
    for position, entry in enumerate(entries):
        if budget.expired():
            break
        _, ordinal, cmd, scores, rejection = entry
        if bounded and best_key is not None and ranking_bound(entry) >= best_key:
            diag["bound_skips"] += len(entries) - position
            break
        checked = straight_check if ordinal == 0 and straight_check is not None else admissible(cmd)
        if direction(cmd) in pending and outcomes[cmd][1] is not None:
            pending.discard(direction(cmd))
            attempted.add(direction(cmd))
        if checked is None:
            continue
        prediction, check, poses = checked
        if not scores:
            reject(rejection)
            continue
        diag["admissible_candidates"] += 1
        obstacle = _obstacle_score(check, profile_for(prediction, check))
        for components, progress, index in scores:
            components = replace(components, obstacle=obstacle)
            # Follow an admissible forward arc on the route before falling back
            # to a stationary heading change.
            key = (guidance and not any(cmd[:2]), components.total, routes[index], cmd)
            if (cmd == previous and cmd[0] > 0. and (cmd[1] or cmd[2]) and obstacle == 0.
                    and (retained is None or components.total < retained.score)):
                retained = Choice(cmd, poses[:prediction.moving_count], components.total, progress,
                                  check.min_clearance_m, prediction, check, components, index)
            if best_key is None or key < best_key:
                best_key = key
                best = Choice(cmd, poses[:prediction.moving_count], components.total, progress,
                              check.min_clearance_m, prediction, check, components, index)
    if best is not None and stage_slots and not budget.expired():
        # Every alternative first packet already has an independent complete
        # stop. A future packet can improve ranking only after its own sweep.
        alternatives = [(best.command,best.reference_index,best.components)]
        for _, _, cmd, scores, _ in sorted(entries,key=lambda entry: entry[0]):
            if cmd == best.command or not scores or not cmd[2] or not any(cmd[:2]):
                continue
            alternatives.append((cmd,scores[0][2],scores[0][0]))
            if len(alternatives) >= stage_slots+1:
                break
        ranked_cost = best.score
        for cmd, index, base in alternatives:
            if not cmd[2] or not any(cmd[:2]) or budget.expired() or budget.remaining <= 0:
                continue
            if diag["two_stage_evaluations"] >= stage_slots or diag["sampled_candidates"] >= max_candidates:
                break
            checked = admissible(cmd)
            if checked is None:
                continue
            stage = stage_cost(cmd, index)
            if stage is None:
                continue
            future_cost, continuation = stage
            first, check, first_poses = checked
            original, progress, _ = route_score(cmd, first, check, index)
            if original is None:
                continue
            original = replace(original, obstacle=_obstacle_score(check, profile_for(first, check)),
                               route_change=base.route_change, route_clearance=base.route_clearance)
            joint = .6*original.total + .4*(future_cost + original.route_cost)
            if joint < ranked_cost:
                ranked_cost = joint
                best = Choice(cmd,first_poses[:first.moving_count],original.total,progress,
                              check.min_clearance_m,first,check,original,index)
                diag["predicted_continuation"] = continuation

    if (retained is not None and best is not None and retained.reference_index == best.reference_index
            and math.dist(retained.trajectory[-1][:2], best.trajectory[-1][:2])
                + half_width * abs(retained.trajectory[-1][2] - best.trajectory[-1][2]) <= local_path.RESOLUTION / 2
            and retained.progress >= best.progress - local_path.RESOLUTION / 2
            and retained.score <= best.score + score_band):
        best = retained
    if best is None and first_checked is not None and budget.expired():
        best = first_checked
        diag["admissible_candidates"] += 1
    report_directions()
    diag["reference_scores"] = sum(scores_by_reference)
    diag["scores_by_reference"] = scores_by_reference
    diag["reason"] = None if best is not None else (
        "search_deadline" if budget.expired() else
        "candidate_budget" if skipped_for_slots or diag["uncovered_families"] and (budget.remaining <= 0 or diag["sampled_candidates"] >= max_candidates) else
        "no_admissible_candidates")
    return record(interpolate(best))
