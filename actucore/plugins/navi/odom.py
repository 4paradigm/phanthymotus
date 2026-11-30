"""Reading `motus.odom/1`, from the consumer's side.

**This deliberately re-implements the reader rather than importing one.** The
producing half lives in `phanthymotus-driver/common/odom.py`, in a different
repository and a different container image, so importing it is not available —
but even if it were, the project's rule for cross-repo protocols applies:

    the spec is a document, not a shared library; both sides implement against
    it and each run their own contract tests

(CLAUDE.md, on `motus.vla/1`, and the same reasoning that keeps `motus.control/1`
from having a shared schema package.) A shared module couples the two release
cadences to each other's implementation details; the `schema` field is what
decouples them.

So what is here is small on purpose — three functions and one rule.

── the rule ─────────────────────────────────────────────────────────────────

**`None` is not `0.0`.** An axis a robot does not measure arrives as JSON
`null`, and it must stay `None` all the way to the stuck detector. A robot with
no odometry reporting 0.0 m/s is indistinguishable from a robot that has
stopped, and the stuck detector would then fire on every robot without
odometry, on its first step. That is the failure the whole format is shaped
around, and this file is where a consumer would undo it — one `or 0.0` is all
it takes.

Spec: `phanthymotus-driver/README_dev.md` § "Robot Odometry (motus.odom/1)".
"""

from __future__ import annotations

from bisect import bisect_left
import math
from dataclasses import dataclass, field, replace

SCHEMA = "motus.odom/1"

# Must match the producer's order, which is `motus.control/1` twist order. The
# contract test in tests/test_navi_odom.py pins it against the descriptor this
# card negotiates with, so a divergence is caught here rather than as a robot
# comparing its forward speed against its yaw rate.
AXES = ("vx", "vy", "vz", "wx", "wy", "wz")

BODY_FRAME = "body"


def planar_axes(odom):
    """Use measured axes first, filling missing axes with recent pose deltas."""
    sample = odom or {}
    estimated = sample.get("pose_feedback") or (None, None, None)

    def valid(value):
        try:
            return (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value))
        except OverflowError:
            return False

    return tuple(value if valid(value) else fallback if valid(fallback) else None
                 for value, fallback in zip((sample.get(axis) for axis in ("vx", "vy", "wz")), estimated))


def planar_feedback(odom):
    motion = planar_axes(odom)
    return motion if all(v is not None for v in motion) else None


@dataclass(frozen=True)
class PlanarPose:
    stamp_ms: int
    frame: tuple
    x: float
    y: float
    yaw: float
    # Only sub-millisecond measurements need the extra precision. Existing
    # millisecond-only fixes and registration clients keep their original shape.
    precise_ns: int | None = None

    @property
    def stamp_ns(self):
        if self.precise_ns is not None and self.precise_ns // 10**6 == self.stamp_ms:
            return self.precise_ns
        return self.stamp_ms * 10**6

    def relative_to(self, origin):
        dx, dy = self.x - origin.x, self.y - origin.y
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        return c * dx + s * dy, -s * dx + c * dy, math.remainder(self.yaw - origin.yaw, math.tau)

    def feedback_since(self, previous, max_gap_ms):
        dt = self.stamp_ms - previous.stamp_ms
        if self.frame != previous.frame or not 0 < dt <= max_gap_ms:
            return None
        motion = tuple(-1000 * v / dt for v in previous.relative_to(self))
        return motion if all(math.isfinite(v) for v in motion) else None


def planar_pose(sample, stamp_ms):
    """Read a body-oriented tracking pose and preserve its continuity identifiers."""
    pose = sample.get("pose")
    if sample.get("schema") != SCHEMA or sample.get("valid") is False or stamp_ms is None or not isinstance(pose, dict):
        return None
    vendor = sample.get("vendor")
    vendor = vendor if isinstance(vendor, dict) else {}
    slam = vendor.get("motus_slam")
    slam = slam if isinstance(slam, dict) else {}
    if slam.get("status", vendor.get("status", "tracking")) != "tracking":
        return None
    if slam.get("stamp_source", "measurement") != "measurement":
        return None
    parent, child = pose.get("frame_id"), pose.get("child_frame_id")
    if not all(isinstance(frame, str) and frame for frame in (parent, child)):
        return None
    reference = vendor.get("pose_reference")
    if reference not in ("body", "body_axes") and (
            reference is not None or child not in ("base_link", "base_footprint", "body")):
        return None
    pos, quat = pose.get("position"), pose.get("quaternion")
    if not all(isinstance(vec, list) and len(vec) == size and
               all(type(value) in (float, int) and math.isfinite(value) for value in vec)
               for vec, size in ((pos, 3), (quat, 4))):
        return None
    norm = math.hypot(*quat)
    if not .99 <= norm <= 1.01:
        return None
    x, y, z, w = (value / norm for value in quat)
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    frame = (parent, child, reference, slam.get("segment_id", vendor.get("segment_id")),
             vendor.get("calibration_id"))
    return PlanarPose(stamp_ms, frame, pos[0], pos[1], yaw)


def axis_of(sample: dict, name: str):
    """One axis out of a sample, or `None` if unmeasured, absent or unusable.

    Returns `None` — never 0.0 — for every kind of absence, including a sample
    in the wrong frame. A world-frame reading is real odometry, but comparing
    it against a body-frame command needs the robot's heading and a rotation;
    treating it as body-frame silently gives a wrong answer whenever the robot
    is not facing along world x.
    """
    if not isinstance(sample, dict):
        return None
    if sample.get("schema") != SCHEMA:
        return None
    if sample.get("frame") != BODY_FRAME:
        return None
    try:
        index = AXES.index(name)
    except ValueError:
        return None
    values = sample.get("twist") or []
    if index >= len(values):
        return None
    value = values[index]
    if value is None or isinstance(value, bool):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def interface_provides(info: dict, name: str) -> bool:
    """Whether a driver declared, at start, that it measures this axis.

    Read once from the state card's `info()`. The per-sample `None`s say "not
    in this frame"; this says "not ever", which is what lets the card tell an
    operator that it has no stuck protection instead of appearing to have one.
    """
    interface = (info or {}).get("odom_interface") or {}
    if interface.get("schema") != SCHEMA:
        return False
    return name in (interface.get("provides") or [])


def measured_obstacle_pose(sample, camera_vendor):
    """Read a stamped body pose in the same host time as depth."""
    pose = sample.get("pose")
    stamp = pose.get("stamp_ms") if isinstance(pose, dict) else None
    if type(stamp) is not int or stamp <= 0:
        return None
    mount = camera_vendor.get("body_mount")
    if isinstance(mount, dict) and mount.get("parent_frame") != pose.get("child_frame_id"):
        return None
    body = planar_pose(sample, stamp)
    if body is None:
        return None

    ns = stamp * 10**6
    vendor = sample.get("vendor")
    slam = vendor.get("motus_slam") if isinstance(vendor, dict) else None
    measurement = slam.get("measurement") if isinstance(slam, dict) else None
    if isinstance(measurement, dict):
        precise = measurement.get("stamp_ns")
        if (type(precise) is int and precise // 10**6 == stamp
                and measurement.get("frame_id") == pose.get("frame_id")):
            ns = precise
        continuity = (measurement.get("clock_epoch"), measurement.get("source_generation"))
        body = replace(body, frame=body.frame + continuity)
    return ns, replace(body, precise_ns=ns) if ns % 10**6 else body


def obstacle_pose_at(history, ns, *, max_gap_ms=250):
    for index, (stamp, pose) in enumerate(history):
        if stamp == ns:
            return pose
        if stamp > ns:
            if not index:
                return None
            previous, before = history[index-1]
            if before.frame != pose.frame or not 0 < stamp - previous <= max_gap_ms * 10**6:
                return None
            part = (ns - previous) / (stamp - previous)
            return PlanarPose(ns // 10**6, pose.frame,
                              before.x + part * (pose.x - before.x),
                              before.y + part * (pose.y - before.y),
                              before.yaw + part * math.remainder(pose.yaw - before.yaw, math.tau),
                              ns if ns % 10**6 else None)
    return None


def capture_pose_at(history, timeline, ns):
    """Resolve one exposure on a comparable clock, in a measured body frame."""
    absolute = obstacle_pose_at(history, ns)
    if absolute is not None or timeline is None:
        return absolute
    pose = timeline.at_ns(ns)
    if pose is None or not history:
        return pose
    # Keep extrapolation anchored to the original preceding absolute fix.
    # A future fix can refine its bracket, but cannot move older intervals.
    anchor = next((p for stamp, p in reversed(history) if stamp <= ns), history[0][1])
    return timeline.register(anchor, pose) or pose


def capture_registration(history, timeline, first_ns, last_ns, *, max_gap_ms=250):
    """Return measured endpoints and observed translation/heading disagreement in metres/radians."""
    if first_ns > last_ns:
        return None
    before = capture_pose_at(history, timeline, first_ns)
    after = capture_pose_at(history, timeline, last_ns)
    if before is None or after is None or before.frame != after.frame:
        return None
    # Exact absolute fixes across a dropout may still name the same map.
    if history and history[0][0] <= first_ns and last_ns <= history[-1][0]:
        previous = None
        for stamp, pose in history:
            if previous is not None and stamp > first_ns and previous[0] < last_ns:
                if pose.frame != previous[1].frame or stamp - previous[0] > max_gap_ms * 10**6:
                    break
            if stamp >= last_ns:
                return before, after, 0., 0.
            previous = stamp, pose
    if timeline is not None:
        start, end = timeline.at_ns(first_ns), timeline.at_ns(last_ns)
        # Relative frames are unique to uninterrupted, fully measured planar segments.
        if start is not None and end is not None and start.frame == end.frame:
            if before.frame == start.frame:
                return before, after, 0., 0.
            # The anchored velocity path and intermittent absolute fixes are
            # independent measurements. Preserve their greatest discrepancy,
            # including the final reference, for the geometric proof.
            shift_error = turn_error = 0.
            fixes = (pose for stamp, pose in history if first_ns < stamp < last_ns)
            for measured in (*fixes, after):
                expected = timeline.register(before, timeline.at_ns(measured.stamp_ns))
                if expected is None or expected.frame != measured.frame:
                    return None
                dx, dy, yaw = measured.relative_to(expected)
                if not all(math.isfinite(value) for value in (dx, dy, yaw)):
                    return None
                shift_error = max(shift_error, math.hypot(dx, dy))
                turn_error = max(turn_error, abs(yaw))
            return before, after, shift_error, turn_error
    return None


def connected_capture_poses(history, timeline, first_ns, last_ns, *, max_gap_ms=250):
    """Strict endpoint-only lookup for consumers which cannot carry spatial error."""
    registered = capture_registration(history, timeline, first_ns, last_ns, max_gap_ms=max_gap_ms)
    if registered is None or max(registered[2:]) > 1e-9:
        return None
    return registered[:2]


def _integrate_interval(pose, a, b, stamp, max_gap_ms, lateral_bias):
    _, t0, v0 = a
    _, t1, v1 = b
    if (not 0 < t1 - t0 <= max_gap_ms or v0 is None or v1 is None
            or not all(type(v) in (float, int) and math.isfinite(v) for v in (*v0, *v1))):
        return pose
    # Linearly interpolated endpoint rates average to the rate at the
    # midpoint of the clipped interval, including when the base is inside it.
    fraction = ((pose.stamp_ms - t0) + (stamp - t0)) / (2 * (t1 - t0))
    vx, vy, wz = (lo + (hi - lo) * fraction for lo, hi in zip(v0, v1))
    dt = (stamp - pose.stamp_ms) / 1000
    mid = pose.yaw + wz * dt / 2
    vy -= lateral_bias
    return PlanarPose(stamp, pose.frame, pose.x + dt * (vx * math.cos(mid) - vy * math.sin(mid)),
                      pose.y + dt * (vx * math.sin(mid) + vy * math.cos(mid)), pose.yaw + wz * dt)


def trim_velocity_history(rows, cutoff_ms):
    """Keep the receipt-time window and the adjacent left interpolation knot."""
    while len(rows) > 1 and rows[1][0] <= cutoff_ms:
        rows.popleft()


def integrate_velocity_history(pose: PlanarPose, stamp_ms: int, history: tuple, *,
                               max_gap_ms: int, lateral_bias: float = 0.0) -> PlanarPose:
    """Integrate contiguous instantaneous body-origin speeds on their mapped source clock."""
    ordered = {}
    for row in history:
        source = row[1]
        if type(source) is not int or source <= 0:
            continue
        previous = ordered.setdefault(source, row)
        if previous[2] != row[2]:
            ordered[source] = previous[0], source, None
    rows = sorted(ordered.values(), key=lambda row: row[1])
    for a, b in zip(rows, rows[1:]):
        if b[1] <= pose.stamp_ms:
            continue
        if pose.stamp_ms >= stamp_ms or a[1] > pose.stamp_ms:
            break
        advanced = _integrate_interval(pose, a, b, min(stamp_ms, b[1]), max_gap_ms, lateral_bias)
        if advanced is pose:
            break
        pose = advanced
    return pose


@dataclass(frozen=True, eq=False)
class VelocityTimeline:
    """Immutable canonical body poses and producer knots, including the retained left boundary."""
    rows: tuple = ()
    poses: tuple = ()
    epoch: object = None
    revision: int = 0
    evicted: bool = False
    gap_ms: int = 250
    bias: float = 0.
    stream: object = field(default_factory=object)

    # A measured absolute fix can remain the frame origin after its raw
    # speed knots expire. Retain only its already integrated relative pose.
    anchor_reference: PlanarPose | None = None

    def insert(self, row, *, gap_ms, bias=0., limit=32, retain_ms=None):
        receipt, stamp, twist = row
        rows = list(self.rows)
        if rows and stamp < rows[0][1] and self.evicted:
            return self
        index = len(rows) if not rows or stamp > rows[-1][1] else bisect_left(rows, stamp, key=lambda r: r[1])
        revised = index < len(rows) or (bool(rows) and (bias != self.bias or gap_ms != self.gap_ms))
        if index < len(rows) and rows[index][1] == stamp:
            old = rows[index]
            if old[2] == twist or old[2] is None:
                return self
            rows[index] = old[0], stamp, None
        else:
            rows.insert(index, row)

        def origin(t):
            return PlanarPose(t, ("navi_relative", (self.stream, t)), 0., 0., 0.)

        poses = [self.poses[0] if self.rows and rows[0][1] == self.rows[0][1] else origin(rows[0][1])]
        if index and bias == self.bias and gap_ms == self.gap_ms:
            poses = list(self.poses[:index])
        for a, b in zip(rows[len(poses)-1:], rows[len(poses):]):
            pose = integrate_velocity_history(poses[-1], b[1], (a, b), max_gap_ms=gap_ms, lateral_bias=bias)
            if pose.stamp_ms != b[1]:
                pose = origin(b[1])
            poses.append(pose)
        # Dropping rows also commits the retained boundary pose and its original twist.
        if retain_ms is None:
            keep = max(0, len(rows) - limit)
            while keep + 1 < len(rows) and rows[-1][1] - rows[keep+1][1] > gap_ms * limit:
                keep += 1
        else:
            # Keep one left interpolation endpoint. Source knots have unique
            # integer millisecond stamps, bounding this window to retain_ms + 2.
            keep = max(0, bisect_left(rows, rows[-1][1] - retain_ms, key=lambda r: r[1]) - 1)
        # An uncovered interval starts a new frame even on a chronological append.
        broken = (self.poses and poses[-1].frame != self.poses[-1].frame
                  and (self.rows[-1][2] is not None or rows[-1][2] is not None))
        return replace(self, rows=tuple(rows[keep:]), poses=tuple(poses[keep:]),
                       revision=self.revision + int(bool(revised or broken)), evicted=self.evicted or bool(keep),
                       gap_ms=gap_ms, bias=bias)

    def at_ns(self, ns):
        i = bisect_left(self.rows, ns, key=lambda row: row[1] * 10**6)
        if i < len(self.rows):
            row, pose = self.rows[i], self.poses[i]
            delta_ns = ns - row[1] * 10**6
            if delta_ns == 0:
                return pose if row[2] is not None else None
            if delta_ns < 0:
                if not i or self.poses[i-1].frame != pose.frame:
                    return None
                left, right = self.rows[i-1], row
                # Calculate the fraction relative to the left knot; a large Unix
                # timestamp converted to float first would alias distinct exposures.
                base = self.poses[i-1]
                offset = (ns - left[1] * 10**6) / 10**6
                local = _integrate_interval(replace(base, stamp_ms=0), (0, 0, left[2]),
                                            (0, right[1]-left[1], right[2]), offset, self.gap_ms, self.bias)
                return replace(local, stamp_ms=ns // 10**6, precise_ns=ns if ns % 10**6 else None)
        return None

    def at(self, stamp_ms):
        return self.at_ns(stamp_ms * 10**6)

    def register(self, base, target):
        reference = self.at_ns(base.stamp_ns)
        if reference is None and self.anchor_reference is not None and self.anchor_reference.stamp_ns == base.stamp_ns:
            reference = self.anchor_reference
        if reference is None or target is None or reference.frame != target.frame:
            return None
        f, left, _ = target.relative_to(reference)
        c, s = math.cos(base.yaw), math.sin(base.yaw)
        return PlanarPose(target.stamp_ms, base.frame, base.x + c*f - s*left, base.y + s*f + c*left,
                          base.yaw + target.yaw - reference.yaw, target.precise_ns)

    def transport(self, base, stamp_ms):
        """Keep the original fix when source coverage cannot extend it."""
        if not self.rows:
            return base
        target = self.at(min(stamp_ms, self.rows[-1][1]))
        return self.register(base, target) or base
