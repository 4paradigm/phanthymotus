"""The navi card — go to a thing you can see.

Three wires in (what is there, how far away it is, and optionally how fast we
are actually going) and one command stream out. The card's own job is small:
negotiate at start, then run `policy.step` on a timer and publish what it
returns. All of the behaviour is in `policy.py`, all of the geometry in
`depth.py`, and both are ROS-free so they can be tested without a robot.

Built on the same skeleton as `plugins/vla/plugin.py`, including the several
rules in it that were learned the hard way and apply verbatim here:

* the downstream action space arrives as `control_interface` on `start`; with
  no downstream card there is nothing to negotiate against and the card refuses
  rather than publishing into a void;
* `negotiate.check` failing means **refuse to start**, not start and fail once
  per command — at 10 Hz the second outcome is a stopped robot with no reason
  given anywhere an operator looks;
* `input_topic` and `input_topics` are both read and unioned, because
  agent-core sends both and reading only the plural binds the card to nothing;
* inputs are assigned to roles by **what is on the topic**, never by its name;
* `start`/`stop` are absent from `x-action-params`: agent-core turns each entry
  into an LLM-callable function, and this card's `start` needs both an input
  topic and a downstream descriptor that only agent-core can supply. A model
  that stopped it could not start it again.

── one way this card is not like the vla card ───────────────────────────────

`navigate_to` **completes**. A policy runs until stopped, which is why the vla
card cannot declare `x-completion`; arriving somewhere is a finite action with
an answer, so this one does, and pushes the ACP callback when it gets there.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
import json
import logging
from collections.abc import Mapping
from functools import partial
import math
import queue
import sys
import threading
import time
from weakref import WeakKeyDictionary, WeakSet
import uuid
from dataclasses import dataclass, field, replace
from statistics import median

import numpy as np

from ..control_stream import build as build_message
from ..control_stream import negotiate
from ..control_stream.message import STATE_EVIDENCE_SCHEMA, validate_state_evidence
from . import timing as timing_mod
from . import dwa
from . import camera as camera_mod
from . import depth as depth_mod
from . import motion
from . import local_path
from . import odom as odom_mod
from . import policy as policy_mod
from .track import TargetObservation, corroborated_crops, reprojected_crops, paired_inputs, COASTING, CONFIRMED, match_observation, observation_source, target_objects
from .active_scan import ActiveScan, DEPTH_RECHECK_HOLD, MAP_AGE_MS, TURN_SPEED_REDUCTION

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/navi/cmd"
CONTROL_MODE = "twist"
ACTION_DIM = 6
# The format the downstream port must speak. Only one, unlike the vla card:
# a body twist is the only thing this card knows how to produce.
TOPIC_FORMAT = "control/velocity"

# How often the descriptor is echoed back into the stream. See next_command.
_DESCRIPTOR_EVERY = 50
_DWA_LOG_EVERY = 100


def _decision_log(trace):
    # logsafe caps lines at about 4 KiB. Report route corners instead of every
    # collinear grid sample; the card state retains the original references.
    record = trace.copy()
    for key in ("reference", "topology_reference"):
        if not record.get(key):
            continue
        corners = []
        for f, r in record[key]:
            point = (round(1000 * f), round(1000 * r))
            if corners and corners[-1] == point:
                continue
            if len(corners) >= 2:
                a, b = corners[-2:]
                dx, dy = b[0] - a[0], b[1] - a[1]
                nx, ny = point[0] - b[0], point[1] - b[1]
                if dx * ny == dy * nx and dx * nx + dy * ny > 0:
                    corners.pop()
            corners.append(point)
        record[key] = [(x / 1000, y / 1000) for x, y in corners]
    message = json.dumps(record, ensure_ascii=False)
    if len(message.encode()) > 3800:
        # Keep a parseable decision and its aggregate rejection counts even
        # for long winding paths and repeated searches.
        for key in ("topology_reference", "reference", "attempts"):
            if key in record:
                record[key + "_count"] = len(trace[key] or ())
                del record[key]
        message = json.dumps(record, ensure_ascii=False)
    return message


def _motion_inputs(objects, depth, odom):
    depth, odom = depth or {}, odom or {}
    return ((local_path.array_revision(depth.get("map")), local_path.array_revision(depth.get("ground")),
             local_path.array_revision(depth.get("body_from_optical")), depth.get("obstacle_capture_pose"),
             depth.get("source_stamp_ns", depth.get("frame_id")), depth.get("mount_accuracy_validated"),
             depth.get("capture_ms"), depth.get("capture_invalid"), depth.get("body_mount_required"),
             depth.get("front_flank_ms"), depth.get("blind_passing_flank_ms"), depth.get("obstacle_driver_ms"),
             depth.get("obstacle_driver_pose"), getattr(depth.get("surface_evidence"), "revision", None), depth.get("source_key"),
             depth.get("motion_revision", odom.get("motion_revision", 0))),
            (odom_mod.planar_feedback(odom), odom.get("source_sample_id", odom.get("received_ms")),
             odom.get("stamp_ms"), odom.get("motion_pose"), odom.get("obstacle_pose"),
             tuple(odom.get("velocity_history", ()))),
            ((observation_source(objects), getattr(depth.get("target_observation"), "revision", None), tuple(
                (obj.get("name"), policy_mod.hue_of(obj), obj.get("confidence"), tuple(obj.get("position") or ()),
                 tuple(obj.get("bbox_norm") or ())) for obj in objects.get("objects") or ()))
             if isinstance(objects, Mapping) else None))


def _only_expired_views(before, after, now_ms):
    """Dropping expired oldest obstacle layers cannot invalidate the earlier sweep."""
    if before == after:
        return True
    if not before or not after or before[:-1] != after[:-1]:
        return False
    previous, current = before[-1], after[-1]
    removed = len(previous) - len(current)
    if not current or removed <= 0 or previous[removed:] != current:
        return False
    return all(now_ms - (view[4][0][0] if view[4] else view[0]) > policy_mod.MAP_AGE_MS
               for view in previous[:removed])


def _same_sweep_memory(before, after, now_ms):
    if _only_expired_views(before, after, now_ms):
        return True
    if before and after and before[:5] == after[:5] and before[6:] == after[6:]:
        # sources.stamp is a fallback for undated near/historical layers.
        # Independently dated layers retain their original registration.
        near_stamp, near_origin, near_cells, history = after[8:12]
        if (near_cells is None or near_stamp or near_origin is not None) and all(pose for pose, _ in history):
            return True
    # With no near, historical or rolling layers there is nothing to move
    # when the pose or fallback control timestamp changes.
    return all(revision and revision[10] is None and not revision[11] and not revision[-1]
               for revision in (before, after))


def _feedback_pose_jump(before, after, gap_ms, config):
    """A new stamp within a continuous interval cannot rebase the world by metres."""
    if not before or before[1] == after[1]:
        return False
    old, new = before[1], after[1]
    if old[1] is None or new[1] is None or not 0 <= new[1] - old[1] <= gap_ms:
        return False
    if not old[5] or not new[5] or old[5][-1] not in new[5] or new[5][-1][1] != new[1]:
        return False
    overlap = new[5].index(old[5][-1]) + 1
    if (new[5][:overlap] != old[5][-overlap:] or overlap == len(new[5]) or old[5][-1][1] != old[1]
            or any(row[2] is None for row in new[5][overlap:])):
        return False
    rates = [row[2] for row in new[5] if row[2] is not None]
    speed = max([math.hypot(config.vx_max, config.vy_max)] + [math.hypot(*v[:2]) for v in rates])
    yaw_rate = max([config.wz_max] + [abs(v[2]) for v in rates])
    for previous, current in zip(old[3:5], new[3:5]):
        if (previous is None or current is None or previous.frame != current.frame
                or not 0 <= current.stamp_ms - previous.stamp_ms <= gap_ms):
            continue
        # The full tolerated sampling interval accommodates asynchronous speed
        # and pose reports. A grid cell absorbs translational quantisation.
        if (math.hypot(current.x - previous.x, current.y - previous.y) > speed * gap_ms / 1000 + local_path.RESOLUTION
                or abs(math.remainder(current.yaw - previous.yaw, math.tau)) > yaw_rate * gap_ms / 1000 + 1e-9):
            return True
    return False


def _continuous_feedback_update(before, after, max_gap_ms, *, stationary, unchanged=False, speed_only=False):
    """Verify overlapping, ordered feedback in one pose frame and an unchanged scene."""
    if before[0] != after[0] or before[2] != after[2]:
        return False
    old_twist, old_id, old_stamp, old_pose, old_obstacle, old_history = before[1]
    twist, sample_id, stamp, pose, obstacle, history = after[1]
    stopped = (0., 0., 0.)
    if (old_twist is None or twist is None or (stationary and not old_twist == twist == stopped)
            or (unchanged and old_twist != twist)
            or old_id is None or sample_id is None
            or not 0 <= sample_id - old_id <= max_gap_ms or not old_history or not history
            or (not speed_only and (pose is None or old_pose is None))
            or (stamp is None) != (old_stamp is None)
            or (stamp is not None and not 0 <= stamp - old_stamp <= max_gap_ms)):
        return False
    rates = [row[2] for row in history if row[2] is not None]
    if not rates:
        return False
    # Pose and speed are sampled separately. Even the entire allowed input
    # gap at the largest measured rate must reach the new pose in this frame.
    reach = max_gap_ms / 1000 * max(math.hypot(*v[:2]) for v in rates)
    turn = max_gap_ms / 1000 * max(abs(v[2]) for v in rates)
    for previous, current in ((old_pose, pose), (old_obstacle, obstacle)):
        if previous is None and current is None:
            continue
        if (previous is None or current is None or not 0 <= current.stamp_ms - previous.stamp_ms <= max_gap_ms
                or previous.frame != current.frame
                or ((stationary or unchanged or previous.stamp_ms == current.stamp_ms)
                    and replace(previous, stamp_ms=current.stamp_ms) != current)
                or math.hypot(current.x - previous.x, current.y - previous.y) > reach
                or abs(math.remainder(current.yaw - previous.yaw, math.tau)) > turn):
            return False
    if old_history[-1] not in history:
        return False
    overlap = history.index(old_history[-1]) + 1
    if ((sample_id == old_id and (stamp != old_stamp or overlap == len(history)))
            or history[:overlap] != old_history[-overlap:] or old_history[-1][1:] != (old_id, old_twist)
            or history[-1][1:] != (sample_id, twist)):
        return False
    receipt, source, rate = old_history[-1]
    for next_receipt, next_source, next_twist in history[overlap:]:
        if (next_source is None or not 0 <= next_source - source <= max_gap_ms
                or not 0 <= next_receipt - receipt <= max_gap_ms or next_twist is None
                # Pose can advance while the producer repeats its last speed
                # sample. The same speed stamp cannot identify different rates.
                or (next_source == source and next_twist != rate)
                or (stationary and next_twist != stopped) or (unchanged and next_twist != old_twist)):
            return False
        receipt, source, rate = next_receipt, next_source, next_twist
    return True


def _feedback_within_sweep(proof, revision, values, max_gap_ms):
    """Did only odometry advance, with every newer rate inside this sweep's speeds?

    A sweep is admitted until its deadline, which already allows its feedback
    sample to age. Its modeled response stays between the measured, wire and
    commanded rates on each axis. A continuous newer report inside that span
    does not contradict it. One outside the span has to be swept.
    """
    before = proof.input_revision
    if before is None or not _continuous_feedback_update(before, revision, max_gap_ms, stationary=False):
        return False
    guard = proof.motion_guard
    command = tuple(values[i] for i in (0, 1, 5))
    spans = tuple((min(axis), max(axis)) for axis in zip(guard.measured, guard.previous, command))
    history = revision[1][5]
    newer = history[history.index(before[1][5][-1]) + 1:]
    return all(low <= rate <= high for _, _, twist in newer for rate, (low, high) in zip(twist, spans))


def _rates_in_bounds(rows, bounds):
    low, high = bounds
    return all(all(lo <= v <= hi for v, lo, hi in zip(rate, low, high)) for _, _, rate in rows)


def _slower_forward_within_sweep(proof, revision, max_gap_ms):
    room = proof.forward_feedback_room_m
    before = proof.input_revision
    if room is None or not _continuous_feedback_update(before, revision, max_gap_ms, stationary=False):
        return False
    old, new = before[1], revision[1]
    guard = proof.motion_guard
    footprint = guard.footprint
    radius = math.hypot(max(footprint.front, footprint.rear) + footprint.clearance_margin_m,
                        footprint.half_width + footprint.clearance_margin_m)
    reach = radius + guard.trace.travel_bound_m + math.hypot(*guard.trace.camera_offset) + guard.trace.residual_m
    for a, b in zip(old[3:5], new[3:5]):
        if a is None and b is None:
            continue
        turn = abs(math.remainder(a.yaw - b.yaw, math.tau))
        if math.hypot(a.x - b.x, a.y - b.y) + reach * turn > room:
            return False
    history = new[5]
    first = history.index(old[5][-1]) + 1
    return all(0 <= vx <= old[0][0] and vy == wz == 0. for _, _, (vx, vy, wz) in history[first:])


def _sweep_shift_rates(trace, footprint, rates):
    radius = math.hypot(max(footprint.front, footprint.rear) + footprint.clearance_margin_m,
                        footprint.half_width + footprint.clearance_margin_m)
    reach = radius + trace.travel_bound_m + math.hypot(*trace.camera_offset) + trace.residual_m
    # Independent velocity bounds include mixed rectangle corners as well as
    # the stored low/high tuples, including opposite signed planar axes.
    linear = math.hypot(*(max(abs(v[axis]) for v in rates) for axis in (0, 1)))
    return linear, reach * max(abs(v[2]) for v in rates)


def _sweep_translation_room(trace, footprint, rates, room):
    """The common translation part of the same final elapsed-motion budget."""
    linear, angular = _sweep_shift_rates(trace, footprint, rates)
    return room * linear / (linear+angular) if linear+angular else 0.


def _speed_only_feedback_within_sweep(proof, revision, values, max_gap_ms, now_ms):
    before, guard = proof.input_revision, proof.motion_guard
    room = proof.forward_feedback_room_m
    if (room is None or before is None or guard.pose is None or guard.pose.frame[0] != "navi_relative"
            or before[1][3:5] != (None, None) or revision[1][3:5] != (None, None)
            or not _continuous_feedback_update(before, revision, max_gap_ms, stationary=False,
                                               unchanged=guard.trace.initial_body_bounds is None, speed_only=True)):
        return False
    elapsed = (now_ms - guard.checked_ms) / 1000
    rates = guard.measured, guard.previous, tuple(values[i] for i in (0, 1, 5))
    bounds = guard.trace.initial_body_bounds
    if bounds is not None:
        history = revision[1][-1]
        if not _rates_in_bounds(history[history.index(before[1][-1][-1]) + 1:], bounds):
            return False
        rates += bounds
    # Bound how far any point on the swept footprint can shift between
    # checking and writing, including rotation about the body pivot.
    shift = sum(_sweep_shift_rates(guard.trace, guard.footprint, rates))
    return 0 <= elapsed and elapsed * shift <= room


@dataclass(frozen=True)
class _TargetCaptureDependency:
    stamp_ns: int
    mounted: bool
    pose: odom_mod.PlanarPose | None
    mount_revision: tuple | None
    validated: bool | None
    ground_revision: tuple | None
    detector_ns: int | None
    registrations: tuple = ()

    @classmethod
    def from_sample(cls, sample, detector_ns=None, registrations=()):
        return cls(sample["source_stamp_ns"], bool(sample.get("body_mount_required")),
                   sample.get("obstacle_capture_pose"), local_path.array_revision(sample.get("body_from_optical")),
                   sample.get("mount_accuracy_validated"), local_path.array_revision(sample.get("ground")),
                   detector_ns, registrations)


@dataclass
class _DetectorOrder:
    """Ingress tickets for one binding generation, protected by the observation lock."""

    next_ticket: int = 0
    turn: int = 0


class _OutputLock:
    """Reentrant wire ownership. Expensive preparation temporarily yields all nested holds."""

    def __init__(self):
        self._lock = threading.RLock()
        self._held = threading.local()

    def __enter__(self):
        self._lock.acquire()
        self._held.depth = getattr(self._held, "depth", 0) + 1
        return self

    def __exit__(self, *_):
        self._held.depth -= 1
        self._lock.release()

    @contextmanager
    def preparing(self):
        depth = getattr(self._held, "depth", 0)
        for _ in range(depth):
            self.__exit__()
        try:
            yield
        finally:
            for _ in range(depth):
                self.__enter__()


class _WireSceneChanged(Exception):
    """Leave sensor/output commit without writing the overtaken candidate."""


@dataclass(frozen=True)
class _SweepEvidence:
    values: tuple
    planes: local_path.SweepPlanes = field(repr=False)
    region: int = field(repr=False)
    room: float
    capture: object
    view: local_path.GridTransform
    required_rays: int = field(repr=False, default=0)
    checked_revision: tuple | None = None
    deadline_at: float = math.inf


@dataclass(frozen=True)
class _ForwardCheck:
    geometry: local_path.Geometry
    frame_id: int
    source_id: int | None
    target_ms: int
    distance_m: float | None
    previous_twist: tuple
    mount_frame: tuple | None
    feedback_source: int | None
    feedback_ms: int | None
    remembered: object
    remembered_ms: int
    occupied: object = None
    remembered_squares: local_path.ObstacleSquares | None = None
    guard_horizon_s: float = 0.
    renewable: bool = True
    checked_ms: int | None = None
    motion_guard: policy_mod.DwaMotionGuard | None = None
    target: str = ""
    target_source: object = None
    front_required: bool = False
    target_receipt_ms: int = 0
    input_revision: tuple | None = None
    memory_revision: tuple | None = None
    target_revision: tuple | None = None
    depth_ms: int = 0
    planning_guard: policy_mod.DwaMotionGuard | None = None
    target_capture_ms: int | None = None
    target_detection: tuple | None = None
    direct_association: tuple | None = None
    direct_values: tuple | None = None  # exact shaped six-axis request used in the renewal sweep
    forward_feedback_room_m: float | None = None
    bearing_only: bool = False
    camera_passage: policy_mod.CameraPassage | None = None
    target_source_ms: int | None = None
    straight_handoff: policy_mod.DwaAcceptance | None = None
    straight_forward: bool = False

    source_key: tuple | None = None
    range_revision: object = None
    sweep_evidence: _SweepEvidence | None = None
    prior_range_revisions: tuple = ()
    admission_deadline_at: float = math.inf
    prior_range_deadline_ms: int | None = None
    range_pair: object = field(default=None, repr=False)
    coast_deadline_ms: int | None = None
    range_grid_point: tuple | None = None
    direct_sweep: _ForwardCheck | None = field(default=None, repr=False)

    def matches_target_receipt(self, receipt_ms):
        return (self.planning_guard.association is None or self.target_source is not None
                or receipt_ms == self.target_receipt_ms)


@dataclass(frozen=True)
class _DecisionIdentity:
    decision_id: int
    epoch: int
    state_id: int
    target: str
    action_id: str
    veto_reason: str | None = None
    expired_route: bool = False
    discarded_proposal: bool = False


@dataclass(frozen=True)
class _DwaOrigin:
    acceptance: policy_mod.DwaAcceptance
    epoch: int
    state_id: int
    target: str
    action_id: str
    constraints: tuple
    generation: int | None
    forward_check: _ForwardCheck | None = None
    handoff: bool = False
    tracking_command: tuple | None = None

    @property
    def diagnostic(self):
        return _DecisionIdentity(self.acceptance.decision_id, self.epoch, self.state_id, self.target, self.action_id)

    @property
    def identity(self):
        return self.epoch, self.state_id, self.acceptance.decision_id


@dataclass
class _ScheduledCommand:
    message: dict
    expires_ms: int
    expires_at: float
    turn: ActiveScan | None
    sent: bool = False
    leg: policy_mod.PathLeg | None = None
    feedback: ActiveScan | None = None
    depth_grid: tuple | None = None  # source identity, observation time, projected cells, occlusion
    checked_pose: tuple | None = None
    previous_motion: tuple = (0., 0.)
    forward_check: _ForwardCheck | None = None
    command_only: bool = False
    camera_arc_end_ms: int | None = None
    successor: _ScheduledCommand | None = None
    camera_successor_frame: int = 0
    dwa_origin: _DwaOrigin | None = None
    diagnostic: _DecisionIdentity | None = None
    stop_reason: str | None = None
    expiry_stop_reason: str | None = None
    repeat_until: tuple[int, float] | None = None
    previous_route: _ScheduledCommand | None = None
    checking: bool = False
    checking_new_target: bool = False
    retry_after_rejection: bool = False
    feedback_window_ms: int = 0
    pursuit_retry_option: int = 0  # ordering hint only; the next timer tick rechecks the live scene
    predicted_depth_ms: int | None = None
    pending_pair: _PendingPair | None = None


@dataclass(frozen=True)
class _PendingPair:
    source_ns: int
    original: TargetObservation
    physical: _ForwardCheck
    authority: _ForwardCheck
    values: tuple
    candidate: _ScheduledCommand | None
    observation_ms: int
    deadline_ms: int
    deadline_at: float


@dataclass(frozen=True)
class _PredictedRouteCheck:
    work: _ScheduledCommand
    revision: tuple
    objects_ms: int
    observation_ms: int
    deadline_ms: int
    depth_ms: int
    coast_end_ms: int | None = None
    motion_bounds: tuple | None = None
    wire_check: _ForwardCheck | None = None
    deadline_at: float = math.inf

# A direct hardware depth topic is allowed to come up after Navi.  Do not wait
# in ``start`` (that would turn an upstream loading delay into a canvas-wide
# timeout), but do not leave an untyped input retrying forever either.
_DEPTH_TYPE_WAIT_S = 5.0
_UNSENT_TURN = "主动观察：首条转向指令剩余窗口短于控制周期"
_DISCARD_WITHOUT_STOP = frozenset((
    "publish_expired", "stale_observation", "superseded", "no_feedback",
    "geometry_mismatch", "target_range_unavailable", "route_end",
    "publish_error", "planning_error", "postcheck_veto",
))

# The six twist axes. **The order is fixed by the protocol** — motus.control/1's
# MODES comment, loco_servo's AXIS_NAMES on the driver side and motus.odom/1's
# AXES are all this same list — so a twist producer knows what its six numbers
# are called without asking anything downstream. That is what lets this card
# name them even with no chassis wired, instead of leaving the renderer to call
# them joint1..joint6.
TWIST_AXES = ["vx", "vy", "vz", "wx", "wy", "wz"]

# These policy fields are shared by the operator's config dialog and the
# config action. Defaults come from startup configuration, before a particular
# downstream chassis adopts/clamps the effective policy limits.
_TUNING_FIELDS = ("stop_distance_m",)
_BOOL_TUNING_FIELDS = frozenset(("use_lateral",))
_RUNTIME_CONFIG_FIELDS = frozenset((*_TUNING_FIELDS, "obstacle_stop_m",
                                    "slow_distance_m", "align_full_stop",
                                    "vx_max", "vy_max", "wz_max",
                                    "search_rate", "use_lateral"))
# Older saved canvases still send these keys on start. Nominal gains and gain
# scheduling modes belong to startup YAML, not runtime operator controls;
# arrival tolerance belongs to one navigate_to action.
_IGNORED_LEGACY_FIELDS = frozenset(("k_yaw", "k_fwd", "adaptive_k_yaw",
                                    "adaptive_k_fwd", "response_yaw_gain",
                                    "stop_tolerance_m"))


def _policy_config(settings: dict) -> policy_mod.Config:
    # Restore the fixed margin from existing deployment YAML when it is valid.
    margin = settings.get("clearance_margin_m")
    if type(margin) not in (int, float) or not 0 <= margin <= sys.float_info.max:
        margin = None
    sources = {name: "configuration" for name, key in (
        ("acceleration", "motion_acceleration"), ("braking", "motion_braking"),
        ("startup_delay_s", "startup_delay_s")) if settings.get(key) is not None}
    return policy_mod.Config(_clearance_margin_override_m=margin, response_sources=sources, **{
        k: v for k, v in settings.items()
        if (k in policy_mod.Config.__dataclass_fields__
            and not (k in ("motion_acceleration", "motion_braking") and v is None)
            and k not in ("stop_tolerance_m", "lateral_step", "response_sources",
                          "state_evidence_schema",
                          "command_slew", "command_step", "_clearance_margin_override_m",
                          "body_extents", "body_half_length", "footprint_source", "body_sources", "rotation_center"))
    })


def _sensor_qos(depth=2):
    """BEST_EFFORT, to match what every producer this card reads actually uses.

    **A reliable subscriber does not match a best-effort publisher.** ROS2 treats
    that as an incompatible QoS pair and simply never delivers — no error on
    either side, no warning in any log, and `ros2 topic info` still shows one
    publisher and one subscription. The card reports "还没有收到任何检测结果"
    while vop is demonstrably publishing, which reads as a broken camera.

    Passing a bare `1` for the depth argument is what produced that: the integer
    form is shorthand for the *default* profile, and the default is RELIABLE.
    Every producer here is best-effort and deliberately so — perception's vop and
    visual_depth both use `_PUB_QOS`, the R1 driver's loco_state uses
    `_LOW_LAT_QOS`, and all three would rather drop a frame than block on one.

    Depth 2 rather than 10: this card only ever reads the newest sample, and a
    deeper queue just means the frame it eventually processes is older.
    """
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                           ReliabilityPolicy)

    return QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                      history=HistoryPolicy.KEEP_LAST,
                      depth=depth,
                      durability=DurabilityPolicy.VOLATILE)


class NaviPlugin:
    PREFIX = "navi"          # no underscore — dispatch routes on partition("_")

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        # DWA is standard for every card. Normalize the retired selector from
        # startup YAML and saved instances before starts rebuild the Config.
        self._cfg["local_controller"] = "dwa"
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._topic = self._cfg.get("topic") or DEFAULT_TOPIC
        # A second, human-only port. Derived from the command topic so a card
        # given a custom one keeps the pair together.
        self._view_topic = str(self._cfg.get("view_topic") or
                               (self._topic.rsplit("/", 1)[0] + "/view"))
        self._view_hz = float(self._cfg.get("view_hz", 5.0))
        # How much of the depth colour is mixed over the camera frame, 0..1.
        self._view_blend = max(0.0, min(1.0, float(
            self._cfg.get("view_blend", 1.0))))

        # Guards bookkeeping only — never a node start/stop, or a stop would
        # queue behind the start it is meant to cancel. Same rule as every
        # other plugin here that holds per-instance state.
        self._lock = threading.RLock()
        self._descriptor: dict = {}
        self._descriptor_changed = False
        self._node = None
        self._publisher = None
        self._timer = None
        self._command_timer = None
        self._running = False
        self._starting = False
        self._start_cancelled = False
        self._paused = False
        self._rate_hz = 10.0
        self._ttl_ms = 300
        self._seq = 0
        self._command_motion_revisions = deque(maxlen=64)
        self._published = 0
        self._last_error = ""
        self._last_decision = None
        self._last_tick = 0.0
        self._command_window = (0., 0.)
        # The velocity timer never takes the planner's lock.
        self._output_lock = _OutputLock()
        self._scheduled_command = None
        self._pending_route = None
        self._staged_forward_check = None
        self._staged_diagnostic = None
        self._staged_dwa_command = None
        self._dwa_last_published = None
        self._dwa_publication = None
        self._dwa_decision_log_state = None
        self._dwa_veto_detail = None
        self._wire_diagnostic = None
        self._wire_dwa_origin = None
        self._wire_forward_check = None
        self._wire_work = None
        self._output_epoch = 0
        self._feedback_check_window = None
        self._output_blocked = False
        self._output_stop = None
        self._wire_seq = 0
        self._wire_session = uuid.uuid4().hex
        self._wire_route_id = None
        self._last_wire_seq = 0
        self._can_replan_search = False
        self._wire_moving = False
        self._wire_twist = None

        self._config = _policy_config(self._cfg)
        self._state = policy_mod.State()

        # Observations. A separate lock from `_lock`: these are written by ROS
        # executor threads and read by the timer thread, and sharing would put
        # a publish behind the decode of a depth frame.
        self._obs_lock = threading.RLock()
        self._detector_ready = threading.Condition(self._obs_lock)
        self._detector_order = _DetectorOrder()
        self._input_epoch = 0
        self._pair_source = None
        self._target_capture_dependencies = WeakKeyDictionary()
        self._superseded_pair_revisions = WeakSet()
        self._pair_generation = 0
        self._pair_skew_ns = 0
        self._pair_diagnostics = deque(maxlen=64)
        self._pair_input_diagnostics = deque(maxlen=128)
        self._target_mount_required = False
        self._pair_projection_distortion = ()
        self._pair_compensation_mapped = False
        self._pair_clock_mapped = False
        self._target_observation = None
        self._projection_attempt = None
        self._paired_depth_high_ns = 0
        self._detector_high_ns = None
        self._depth_coordinate_frame = None
        self._pending_detections = {}
        # Retain the configured time window at sensor cadence. A separate byte
        # budget bounds decoded images without silently reducing that window to eight frames.
        self._depth_history = timing_mod.DepthHistory(retain_ms=max(1, int(self._cfg.get("target_history_ms", MAP_AGE_MS))),
            max_frames=(max(1, min(32, int(self._cfg["target_history_frames"])))
                        if self._cfg.get("target_history_frames") is not None else None),
            max_bytes=max(1, int(self._cfg.get("target_history_bytes", 64 * 1024**2))))
        self._objects = None
        self._view_publisher = None
        self._view_next_at = 0.0
        self._view_failed = False
        self._view_queue = None
        self._view_thread = None
        self._view_stop = threading.Event()
        # (width, height) of the frame vop's boxes are in, from its camera
        # declaration. (0, 0) until one arrives — and then no box is converted,
        # which is the honest answer rather than a guessed resolution.
        self._objects_frame = (0, 0)
        # Latest camera frame, still compressed. Optional input: without it the
        # overlay draws the depth map alone, exactly as before.
        self._image_jpeg = None
        self._image_ms = 0
        self._objects_ms = 0
        # The last N detection payloads, for `list_visible_objects` to intersect.
        # A deque rather than a list: this is written every frame on the hot
        # path and has to be bounded — a card left running for an hour should
        # not be holding thirty thousand frames of detections.
        self._recent = deque(maxlen=int(self._cfg.get("stable_frames", 10)))
        self._depth_map = None
        self._depth_ground = None
        self._depth_projection = None
        self._surface_previous = None
        self._surface_motion_revision = 0
        self._classified_pose = None
        self._surface_mount = None
        self._registration_times = deque()
        self._depth_front_flank_ms = (None, None)
        self._depth_passing_flanks = ((None, False), (None, False))
        self._depth_vertical = None
        self._depth_bands = {}
        self._depth_ms = 0
        self._depth_high_ns = None
        self._depth_source_ns = None
        self._depth_vendor = {}
        self._depth_inflight = set()
        self._compensation_revisions = {}
        self._pair_compensation_revision = None
        self._next_compensation_revision = 0
        self._lateral_depth_reference = None
        self._lateral_pose_bias = 0.
        self._mounts = {}
        self._obstacle_poses = deque(maxlen=MAP_AGE_MS + math.ceil(self._config.depth_age_limit_ms) + 2)
        self._odom = None
        self._odom_ms = 0
        self._odom_received_ms = 0
        self._odom_source_ms = None
        self._velocity_timeline = None
        self._motion_revision = 0
        self._retired_pose_frames = deque(maxlen=32)
        self._pose_segment_start_ns = 0
        self._retired_speed_epochs = deque(maxlen=32)
        self._velocity_history = deque(maxlen=32)
        self._received_speed_samples = deque(maxlen=2)
        self._motion_pose = None
        self._pose_feedback = None
        self._odom_stamp_verified = False
        self._odom_interface = {}
        self._odom_max_age_ms = int(self._config.max_obs_age_ms)
        self._binding = {}
        self._acp_action_id = ""
        self._limit_notes: list = []
        self._response_notes: list = []
        self._odom_notes: list = []
        # What `_adopt_camera` had to change or assume. Separate from
        # `_limit_notes` only because they are populated at different points in
        # `_start`; both end up in `degraded`.
        self._camera_notes: list = []
        # A depth input whose producer has not appeared yet.  Kept separately
        # from the policy timer so stop/unwind can cancel it explicitly instead
        # of relying on node destruction happening at the right instant.
        self._depth_bind_timer = None
        self._depth_bind_deadline = 0.0
        self._depth_bind_topic = ""

    # ── tool ─────────────────────────────────────────────────────────────────

    def get_tools(self) -> list:
        tuning_properties = {
            "stop_distance_m": {"type": "number", "minimum": 0,
                                "title": "目标停止距离 stop_distance_m（m）",
                                "description": "从任意方向接近时，期望相机与目标保持的距离，并朝向目标"},
        }
        stop_tolerance_spec = {
            "type": "number", "minimum": 0,
            "default": policy_mod.Config.__dataclass_fields__["stop_tolerance_m"].default,
            "title": "本次停止距离容差 stop_tolerance_m（m）",
            "description": "仅覆盖本次 navigate_to；不写入卡片配置。"
                           "未填时每次恢复 0.05m，用于容纳相机测距误差。"
                           "实测距离须落在停止距离加减该容差的范围内，并朝向目标。",
        }
        for key, spec in tuning_properties.items():
            spec["default"] = self._cfg.get(
                key, policy_mod.Config.__dataclass_fields__[key].default)
        return [{
            "name": "navi",
            "type": "processor",
            "multiInstance": False,
            "description": ("视觉导航：朝一个目标走过去。目标不在视野里时会**自行"
                            "原地转身搜索**，所以不需要先手动转动机器人。"
                            "路上按深度减速避障，到设定距离停下。"
                            "底盘速度范围、横移能力、搜索转速和转向响应均从"
                            "下游 Driver 描述符读取；未声明响应时使用通用默认"
                            "转向P。info 可查看最终采用的限制和增益。"),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": ["start", "stop", "list_visible_objects",
                                        "navigate_to", "stop_navigation",
                                        "pause", "resume", "info", "config"]},
                    "target": {"type": "string",
                               "description": "要走过去的东西。用 list_visible_objects "
                                              "返回的 key（如 chair#azure）最准；"
                                              "也接受纯名字，但同名多个时挑哪一个不保证"},
                    **{key: dict(spec) for key, spec in tuning_properties.items()},
                    "stop_tolerance_m": dict(stop_tolerance_spec),
                    # Handed over by agent-core from the card wired downstream.
                    # Not operator-editable: it is a reading of another card,
                    # and a hand-typed copy is a copy that goes stale.
                    "control_interface": {"type": "object"},
                },
                "required": ["action"],
                "x-action-params": {
                    "list_visible_objects": {
                        "params": [],
                        "description": "列出**当前视野里**稳定看到的物体（最近若干帧"
                                       "的交集，单帧检测会闪）。"
                                       "用在**需要甄别或让人挑选**的时候：眼前有好几"
                                       "个同类、要报给用户看、或者指令本身含糊（「过去"
                                       "那边」）。目的明确的寻找和跟随不用先调它，"
                                       "直接 navigate_to 即可。"
                                       "另外它只看得到眼前 —— 返回为空**不代表目标不"
                                       "存在**，navigate_to 会自己转身去找，别拿它当"
                                       "存在性检查。",
                    },
                    "navigate_to": {
                        "params": ["target", "stop_distance_m", "stop_tolerance_m"],
                        "description":
                            "朝目标走过去。**目标不必现在就看得见** —— 看不见时会"
                            "自行原地转身搜索，转满一圈仍未找到才算失败，所以不要"
                            "为了让它「先看见」而自己去发转向指令。已在导航时再调"
                            "即为换目标（旧目标立即作废）。异步：立即返回 "
                            "action_id，到达或失败时回调通知，失败的回调里带着原因"
                            "（没找到 / 被挡住 / 长时间没有进展）。"
                            "**如果失败原因是「没找到」，先调 list_visible_objects "
                            "看一眼机器人现在到底认出了什么**，再把看到的东西报给"
                            "用户让他确认 —— 检测模型给同一个物体的类别并不稳定"
                            "（同一个灭火器可能这一分钟叫 fire extinguisher、"
                            "下一分钟叫 bottle），所以「没找到」往往是名字对不上，"
                            "而不是东西不在。"
                            "**任务目的明确时直接调这个就行**（「去沙发那边」"
                            "「跟着那个人」），用普通名字即可，不必先 "
                            "list_visible_objects —— 那一步在这里只是多一次往返。",
                    },
                    "stop_navigation": {"params": [],
                                        "description": "停止导航，放弃当前目标"},
                    "pause": {"params": [], "description": "暂停，保留目标"},
                    "resume": {"params": [], "description": "继续"},
                    "config": {
                        "params": list(_TUNING_FIELDS),
                        "description": "配置默认停止距离。"
                                       "只更新填写的参数；配置保留到本进程后续"
                                       "启动，容器重启后需由画布配置或 YAML 恢复。",
                    },
                },
                # Unlike the vla card, this one finishes: arriving is an answer.
                "x-completion": {"actions": ["navigate_to"], "timeout": 300},
                "x-hooks": {"on_interrupt_all": {"action": "stop_navigation"},
                            "on_interrupt_motion": {"action": "stop_navigation"}},
                "x-is-dangerous": True,
                "x-resource": ["base"],
            },
            # agent-core submits schema defaults along with dialog values.
            # Tuning defaults must therefore reflect this card's startup YAML,
            # rather than overwrite it or copy a previous chassis's limits.
            "configSchema": {
                "type": "object",
                "properties": {
                    "rate_hz": {"type": "number", "default": 10,
                                "description": "指令频率，Hz。会被下游的 max_hz 夹住",
                                "scope": "instance"},
                    "dwa_horizon_s": {
                        "type": "number", "minimum": .2, "maximum": 3.,
                        "default": self._cfg.get("dwa_horizon_s", 1.2),
                        "description": "DWA 轨迹预测时长（秒）",
                        "scope": "instance"},
                    "dwa_samples": {
                        "type": "integer", "minimum": 1, "maximum": 256,
                        "default": self._cfg.get("dwa_samples", 64),
                        "description": "每次局部规划最多验证的 DWA 速度候选数量",
                        "scope": "instance"},
                    "obstacle_stop_m": {"type": "number",
                                        "default": self._cfg.get("obstacle_stop_m", policy_mod.Config.obstacle_stop_m),
                                        "description": "正前方障碍近于这个距离就完全"
                                                       "不前进（米）。达到或超过到达"
                                                       "距离阈值时，目标可能先被当作"
                                                       "障碍挡停；请结合底盘实际外廓核对",
                                        "scope": "instance"},
                    **{key: {**spec, "scope": "instance"}
                       for key, spec in tuning_properties.items()},
                },
                "required": [],
            },
            # Declared rather than discovered after start — a card that names no
            # topic until it runs leaves a downstream card with "missing topic"
            # the moment this one fails to start, which reads like a wiring
            # problem on a canvas that is wired correctly.
            "topic_out": [{"topic": self._topic, "format": TOPIC_FORMAT,
                           "desc": "motus.control/1 twist 指令流"},
                          {"topic": self._view_topic, "format": "image/jpeg",
                           "desc": "这张卡片看到的与决定的：深度图、走廊、目标框与"
                                   "距离、三个轴的指令。只给人看"}],
            "topic_in": [
                {"format": "data/json",
                 "desc": "vop 的检测结果（必需）"},
                {"format": "image/jpeg",
                 "desc": "原始相机画面（可选）—— 只用于 view 叠加图：深度按"
                         "「机器人是否在对这里做反应」做透明度，压在真实画面上，"
                         "于是一眼能同时看到它看见了什么和它在反应什么"},
                {"format": "image/depth-zlib",
                 "desc": "zlib 压缩深度图 640x480 uint16 mm（与深度摘要二选一）"},
                {"format": "state/odom",
                 "desc": "motus.odom/1（可选，接上才有卡死检测）"},
            ],
        }]

    def dispatch(self, name: str, args: dict):
        action = args.get("action") or name
        if action == "start":
            return self._start(args)
        if action == "stop":
            return self._stop()
        if action == "list_visible_objects":
            return self._list_visible_objects()
        if action == "navigate_to":
            return self._navigate_to(args)
        if action == "stop_navigation":
            return self._stop_navigation()
        if action == "pause":
            return self._halt(True)
        if action == "resume":
            return self._halt(False)
        if action == "info":
            return self._info()
        if action == "config":
            return self._config_action(args)
        return None

    # ── lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        """Bundle lifecycle. Deliberately inert — same rule as the driver cards.

        A container restart must not put a robot back on the move towards a
        target somebody asked for an hour ago.
        """

    def stop(self):
        self._stop()

    # ── actions ──────────────────────────────────────────────────────────────

    def _start(self, args: dict):
        with self._lock:
            if self._running or self._starting:
                return self._error("already running")
            self._starting = True
            self._start_cancelled = False
        try:
            result = self._start_impl(args)
            with self._lock:
                cancelled = self._start_cancelled
            if cancelled:
                self._unwind()
                return {"state": "idle", "message": "启动已取消"}
            return result
        finally:
            with self._lock:
                self._starting = False

    def _start_impl(self, args: dict):
        # No downstream is **not** a reason to refuse starting.
        #
        # "Don't wire the chassis yet, I just want to see what it computes" is a
        # legitimate way to bring this card up, and the most common one while
        # tuning it: the commands still go out on the topic, you watch them, and
        # the robot does not move. Refusing here demanded a robot that can move
        # before its decisions could be observed at all.
        #
        # Nothing is relaxed when a downstream *is* present — that is the case
        # where hardware moves, and a mismatched action space has to be refused
        # at start rather than failing one command at a time at 10 Hz.
        descriptor = args.get("control_interface") or {}
        capabilities = self._capabilities()

        if descriptor:
            problems = negotiate.check(capabilities, descriptor, label="策略")
            if problems:
                return self._error("导航策略与下游动作空间不匹配："
                                   + "；".join(problems))
            mode = descriptor.get("mode")
            if mode != CONTROL_MODE:
                return self._error(
                    f"下游 mode 是 {mode!r}，这张卡片只会产生 {CONTROL_MODE!r} —— "
                    "它输出的是底盘速度，不是关节角")
            problems = policy_mod.command_limit_problems(descriptor)
            if problems:
                return self._error("导航速度限制不兼容：" + "；".join(problems))

        # Fit the policy's ceilings to the robot before the first tick.
        #
        # Without this the card happily runs a configuration the chassis cannot
        # execute — a `wz_max` under the robot's own deadband means every turn
        # command snaps to all-or-nothing, and nothing anywhere says so. The
        # notes go into `degraded` so the adjustment is visible rather than
        # merely correct.
        # Rebuild the effective policy configuration for every start.
        # adopt_limits mutates its input; reusing the previous Config would
        # preserve the former chassis's yaw and velocity restrictions.
        self._config = _policy_config(self._cfg)
        rate = negotiate.effective_rate(capabilities, descriptor,
                                        self._cfg.get("rate_hz"))
        self._limit_notes = policy_mod.adopt_limits(self._config, descriptor, rate_hz=rate)
        self._response_notes = policy_mod.adopt_response(self._config, descriptor)

        inputs = list(args.get("input_topics") or [])
        single = args.get("input_topic")
        if single and single not in inputs:
            inputs.insert(0, single)

        with self._lock:
            if self._running:
                return self._error("already running")
            self._descriptor = descriptor
            self._rate_hz = rate
            self._ttl_ms = negotiate.ttl_ms(rate, descriptor)
            self._seq = 0
            self._command_motion_revisions.clear()
            self._published = 0
            self._paused = False
            self._last_error = ""
            self._state = policy_mod.State()
            self._last_tick = 0.
            self._command_window = (0., 0.)
            self._running = True

        with self._obs_lock:
            self._input_epoch += 1
            self._reset_detector_order()
            self._superseded_pair_revisions.update(self._target_capture_dependencies)
            self._target_capture_dependencies.clear()
            self._pair_source = None
            self._pair_diagnostics.clear()
            self._depth_coordinate_frame = None
            self._paired_depth_high_ns = 0
            self._detector_high_ns = None
            self._target_observation = None
            self._pending_detections.clear()
            self._depth_history.clear()
            self._objects, self._objects_ms = None, 0
            self._recent.clear()
            self._image_jpeg = None
            self._image_ms = 0
            self._depth_map = None
            self._depth_ground = None
            self._registration_times.clear()
            self._depth_projection = None
            self._surface_previous = None
            self._depth_front_flank_ms = (None, None)
            self._depth_passing_flanks = ((None, False), (None, False))
            self._depth_vertical = None
            self._depth_bands = {}
            self._depth_ms = 0
            self._depth_high_ns = None
            self._depth_source_ns = None
            self._depth_vendor = {}
            self._lateral_depth_reference = None
            self._lateral_pose_bias = 0.
            self._mounts.clear()
            self._obstacle_poses.clear()
            self._odom = None
            self._odom_ms = 0
            self._odom_received_ms = 0
            self._odom_source_ms = None
            self._reset_velocity_timeline()
            self._retired_pose_frames.clear()
            self._pose_segment_start_ns = 0
            self._retired_speed_epochs.clear()
            self._received_speed_samples.clear()
            self._motion_pose = None
            self._pose_feedback = None
            self._odom_stamp_verified = False

        try:
            self._open_publisher()
            binding, problem = self._bind_inputs(
                self._node, inputs, args.get("camera_info"),
                args.get("input_bindings"),
            )
        except Exception as error:                            # noqa: BLE001
            self._unwind()
            return self._error(f"启动失败：{error}")

        if problem:
            self._unwind()
            # Refused at start rather than running and publishing nothing: the
            # latter leaves the reason only in info().error while the canvas
            # shows a card that looks perfectly healthy.
            return self._error(problem)

        # Camera geometry, now that the inputs are bound and we know which
        # topic carries the depth. This has to come after `_bind_inputs` and
        # after `adopt_limits` — the corridor's half-width is read from the
        # chassis footprint and its *angular* extent from the camera, and both
        # have to be settled before the first tick converts one into the other.
        camera_problem = self._adopt_camera(args.get("camera_info"), binding)
        if camera_problem:
            self._unwind()
            return self._error(camera_problem)

        self._binding = binding
        from .camera import for_topic
        from .local_path import body_square, camera_square
        cfg = self._config
        if binding.get("depth_map") and cfg.footprint_source is not None:
            self._config.local_geometry = camera_square(
                cfg.depth_intrinsics, self._depth_vertical, cfg.half_width_m, at_front=True,
                half_length=cfg.body_half_length, body_extents=cfg.body_extents,
                rotation_center=cfg.rotation_center, tracking_residual=cfg.tracking_residual,
                startup_delay_s=cfg.startup_delay_s)
            depth_decl = for_topic(args.get("camera_info"), binding["depth_map"])
            self._config.scan_geometry = body_square(self._config.local_geometry,
                                                     depth_decl.get("vendor"))
            if self._config.scan_geometry is None:
                self._camera_notes.append("主动观察以相机作为底盘前缘，按最新有效单视角规划")
            else:
                self._config.local_geometry = self._config.scan_geometry
        self._config.local_planning = bool(
            binding.get("depth_map") and (binding.get("odom") or self._config.local_geometry is not None))
        if self._config.local_geometry is not None:
            # Local path search can miss several command periods. Its swept
            # motion already budgets the full downstream watchdog interval.
            self._ttl_ms = negotiate.ttl_ms(rate, descriptor, periods=4.)
        self._config.odom_expected = bool(binding.get("odom"))
        if self._config.local_planning and self._config.local_geometry is None:
            self._camera_notes.append("局部规划需要底盘半宽和完整深度相机内参；避让时保持停车")
        # Callers may supply producer contracts keyed by the actual wired
        # topic.  Selecting only after role binding prevents a second odometry
        # producer on the canvas from donating timing to the wrong stream.
        interfaces = args.get("odom_interfaces") or {}
        interface = (interfaces.get(binding.get("odom"))
                     if isinstance(interfaces, dict) else None)
        # One-release compatibility for callers that used the earlier scalar
        # hand-off. It is deliberately lower priority than the topic-keyed map.
        if interface is None:
            interface = args.get("odom_interface")
        self._adopt_odom_interface(interface, bound_topic=binding.get("odom"))
        if self._timer is not None and self._config.local_planning and self._config.local_geometry is not None:
            try:
                from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

                with self._output_lock:
                    self._output_blocked = self._wire_moving = False
                    self._wire_twist = None
                    self._wire_seq = 0
                    self._wire_session = uuid.uuid4().hex
                    self._wire_route_id = None
                    self._last_wire_seq = 0
                    self._command_timer = self._node.create_timer(
                        1.0 / rate, self._dispatch_command, callback_group=MutuallyExclusiveCallbackGroup())
            except Exception as error:                        # noqa: BLE001
                self._unwind()
                return self._error(f"速度发布定时器启动失败：{error}")
        log.info("navi started: topic=%s %.1f Hz ttl=%d ms inputs=%s",
                 self._topic, rate, self._ttl_ms, binding)
        return {"state": "running", "topic": self._topic, "rate_hz": rate,
                "ttl_ms": self._ttl_ms, "inputs": binding,
                "degraded": self._degradations()}

    def _adopt_odom_interface(self, interface, *, bound_topic=None):
        """Adopt timing declared by the state producer, never a robot constant.

        A driver may stamp a sample at measurement time or when the reply was
        received.  Navi does not guess which.  It uses the declared rate plus
        delay budget to decide how long a sample remains usable; old drivers
        that declare neither keep the existing observation-age fallback.
        """
        self._odom_interface = dict(interface) if isinstance(interface, dict) else {}
        self._odom_notes = []
        fallback = int(self._config.max_obs_age_ms)
        max_age = fallback
        try:
            if not self._odom_interface:
                if bound_topic:
                    self._odom_notes.append(
                        f"state/odom 未声明 timing，已使用通用 {fallback}ms 观测有效期")
                self._odom_max_age_ms = fallback
                return
            if self._odom_interface.get("schema") != "motus.odom/1":
                raise ValueError("schema must be motus.odom/1")
            declared_topic = self._odom_interface.get("topic")
            if declared_topic is not None and declared_topic != bound_topic:
                raise ValueError("declared topic does not match the bound odom topic")
            rate = self._odom_interface.get("rate_hz")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise ValueError("rate_hz must be a number")
            rate = float(rate)
            timing = self._odom_interface.get("timing") or {}
            if not isinstance(timing, dict):
                raise ValueError("timing must be an object")
            stamp_source = timing.get("stamp_source")
            delay = timing.get("max_measurement_delay_ms")
            if "max_measurement_delay_ms" in timing and (
                    delay is None or isinstance(delay, bool)):
                raise ValueError("invalid measurement delay")
            delay_ms = float(delay) if delay is not None else 0.0
            if (stamp_source not in {"robot", "received"}
                    or not math.isfinite(rate) or rate <= 0
                    or not math.isfinite(delay_ms) or delay_ms < 0):
                raise ValueError("invalid rate or timing")
            # Three source periods tolerate one delayed/missed poll. The
            # Driver's measurement-delay bound covers a sample stamped before
            # it became observable on the bus.
            max_age = int(math.ceil(3000.0 / rate + delay_ms))
            if delay is None:
                max_age = max(max_age, fallback)
                self._odom_notes.append(
                    f"state/odom 未声明测量延迟，已使用 {max_age}ms 里程计有效期")
        except (KeyError, TypeError, ValueError, OverflowError):
            if bound_topic:
                self._odom_notes.append(
                    "odom_interface 的 schema/topic/timing 声明无效，"
                    f"已使用通用 {fallback}ms 观测有效期")
            # A malformed declaration is the same as no timing contract. Keep
            # the legacy receipt-time semantics as well as the configured budget;
            # otherwise `_on_string` would trust an unvalidated producer stamp.
            self._odom_interface = {}
            max_age = fallback
        self._odom_max_age_ms = max(100, max_age)

    def _adopt_camera(self, declarations, binding: dict) -> str:
        """Adopt the depth camera's geometry; return a reason to refuse, or "".

        Two jobs, and only the second can refuse a start.

        **Adopt.** The half field of view belongs to the camera and used to be
        typed into this card's config by hand. On r1_sz it read 0.55 rad against
        a lens measuring 0.888, which made the metric corridor 1.86 m wide —
        wider than any door — so every doorframe counted as dead ahead and the
        robot turned away from openings it fitted through. Missing declarations
        are not fatal: the conservative fallback stands and `degraded` says so.

        **Check both eyes are the same eye.** vop reports a *normalised* lateral
        offset and the depth map is a grid of distances; this card turns both
        into metres with one field of view, which is only correct if both come
        from the same lens. Nothing has ever enforced that — inputs are bound by
        what they carry, deliberately, so wiring camera A's vop to camera B's
        depth has always been available and would produce confidently wrong
        distances. Now that both sides declare an `id`, it is a comparison.
        """
        from .camera import camera_id, for_topic, horizontal_intrinsics, vertical_intrinsics

        depth_topic = binding.get("depth_map") or binding.get("depth_summary")
        depth_decl = for_topic(declarations, depth_topic) if depth_topic else {}
        vendor = depth_decl.get("vendor")
        self._depth_vendor = vendor if binding.get("depth_map") and isinstance(vendor, dict) else {}
        self._camera_notes = policy_mod._adopt_camera(self._config, depth_decl)
        self._config.depth_intrinsics = (horizontal_intrinsics(depth_decl)
                                         if binding.get("depth_map") else None)
        if depth_decl and binding.get("depth_map") and self._config.depth_intrinsics is None:
            self._camera_notes.append("深度图缺少可用针孔内参 fx/cx，避障走廊按画面中心和水平视场角估算")
        if binding.get("depth_map"):
            self._depth_vertical = vertical_intrinsics(depth_decl)
            if self._depth_vertical is None:
                self._camera_notes.append("深度图缺少完整针孔内参，沿用原始深度判断障碍")

        objects_decl = for_topic(declarations, binding.get("objects"))
        self._objects_frame = (objects_decl.get("width") or 0,
                               objects_decl.get("height") or 0)
        if all(type(size) is int and size > 0 for size in self._objects_frame):
            self._config.detector_size = self._objects_frame
        source = camera_mod.registered_target_source(binding, objects_decl, depth_decl)
        with self._obs_lock:
            calibration = tuple(timing_mod.freeze({field: entry.get(field) for field in
                ("id", "width", "height", "K", "D", "distortion_model", "half_fov_rad", "crop", "roi", "pipeline", "vendor")})
                                for entry in (objects_decl, depth_decl))
            identity = self._input_epoch, source, calibration
            if getattr(self, "_pair_binding", None) != identity:
                self._pair_binding = identity
                self._reset_pair_source(source)
            vendors = self._depth_vendor, (objects_decl.get("vendor") or {})
            self._target_mount_required = bool(binding.get("body_mount") or any(
                isinstance(v.get("body_mount"), dict) and v["body_mount"].get("mode") == "dynamic" for v in vendors))
            distortion = depth_decl.get("D")
            self._pair_projection_distortion = (() if distortion is None else tuple(distortion)
                if isinstance(distortion, (list, tuple)) and all(type(value) in (int, float)
                    and math.isfinite(value) for value in distortion) else None)
            self._pair_clock_mapped = (source is not None and any(camera_mod.source_capture_clock(v) for v in vendors)
                                       and all(v.get("timestamp_source") != "driver_receive" for v in vendors))
            self._pair_compensation_mapped = self._pair_clock_mapped and all(
                camera_mod.source_capture_clock(v) for v in vendors)
            if source is not None and not self._pair_clock_mapped and not self._target_mount_required:
                self._camera_notes.append("相机未声明映射到主机的采集时钟，目标测距按检测与深度中较早的接收时间过期")
            self._pair_skew_ns = (min(self._depth_history.retain_ns, max(0, int(
                self._cfg.get("target_pair_max_delta_ns", 0)))) if source and source[0] == "registered" else 0)
        depth_id, objects_id = camera_id(depth_decl), camera_id(objects_decl)
        if depth_id and objects_id and depth_id != objects_id:
            return (f"两路输入来自不同的相机：检测结果来自 {objects_id}，深度图来自 "
                    f"{depth_id}。这张卡片用同一个视场角把两者都换算成米，"
                    f"两颗镜头就会算出看起来合理但错的距离 —— 请把 vop 和 "
                    f"visual_depth 接到同一颗相机上")
        return ""

    def _capabilities(self) -> dict:
        return {"control_mode": CONTROL_MODE,
                "action_dim": ACTION_DIM,
                "control_hz": float(self._cfg.get("rate_hz") or 10.0),
                "chunk_size": 1,
                "model": "visual-servo/1"}

    def _list_visible_objects(self):
        """当前稳定看到的东西，按可靠程度排序。

        取最近 N 帧的**交集**而不是最新一帧：单帧检测会闪 —— 一把确实在那里的
        椅子可能十帧里只出现七帧，而某一帧会凭空多出一个 0.4 置信度的东西。把
        单帧结果交给 LLM 去挑目标，它迟早会挑到一个下一帧就不存在的，然后卡片
        立刻进入搜索模式，表现为机器人朝一个从来没有过的方向转圈。

        每一项都带 `key`，那是 navigate_to 应当收到的东西：名字区分不了两把不同
        颜色的椅子，而 key 可以。
        """
        with self._obs_lock:
            frames = list(self._recent)
            pair = self._usable_target_pair()
        depth, target_config = paired_inputs(pair, self._config, int(time.time() * 1000))
        if not frames:
            # Report your own state before pointing at anyone else's. A card
            # that is not running receives nothing, of course — and this used to
            # answer "check that vop is running and the camera has a picture"
            # regardless, sending people upstream to investigate something that
            # was working, when the answer was in this card's own state.
            if not self._running:
                return {"objects": [], "frames": 0,
                        "message": "本卡片未在运行（state=idle），因此没有订阅任何"
                                   "输入。请在画布上启动项目 —— 容器重启后卡片不会"
                                   "自行恢复订阅。"}
            if not self._binding.get("objects"):
                return {"objects": [], "frames": 0,
                        "message": "没有接 vop 的检测结果输入，无从列出物体"}
            return {"objects": [], "frames": 0,
                    "message": f"已订阅 {self._binding['objects']}，但还没收到任何"
                               f"检测结果 —— 确认 vop 卡片在运行且相机有画面"}

        # Keep the object inventory stable across detector flicker. Target
        # association itself uses the current matching detection.
        need = self._stability_bar(len(frames))
        items = policy_mod.stable_objects(frames, min_frames=need,
                                          config=self._config)
        out = []
        for item in items:
            distance = None
            crop = pair.crop_for(item["object"]) if depth is not None and pair.matches(frames[-1]) else None
            if crop is not None:
                distance = policy_mod.target_distance(crop, depth, target_config)
            out.append({
                "key": item["key"],
                "name": item["name"],
                # Colour as readable text, not raw fields. Under
                # `publish_color: full` vop carries twelve numbers per object;
                # on r1_sz this reply reached 7356 characters, and it goes into
                # LLM context whole on every call. None of those numbers helps
                # the caller, who is choosing a target and needs only the key
                # and a description.
                "color": policy_mod.colour_text(item["object"]),
                "bearing": round(item["bearing"], 3),
                "distance_m": distance,
                "confidence": item["confidence"],
                "stability": f"{item['seen_in_frames']}/{item['of_frames']} 帧",
                "description": policy_mod.describe(item["object"], distance),
            })
        return {"objects": out, "count": len(out),
                "frames": len(frames), "min_frames": need,
                # Carry the degradations here too: whether `distance_m` is a
                # number or None depends on which depth source is wired, and the
                # list alone does not show the difference.
                "degraded": self._degradations()}

    def _navigate_to(self, args: dict):
        target = (args.get("target") or "").strip()
        if not target:
            return self._error("navigate_to 需要 target —— 一个 vop 认得的名字")
        with self._lock:
            if self._starting:
                return self._error("卡片正在启动，请稍后再试")
            if not self._running:
                return {"state": "idle",
                        "message": "卡片未在运行，请先在画布上启动"}
            # Tolerance is a property of this action, not persistent card
            # configuration.  Start each target from the strict default so a
            # generous tolerance used for one approach cannot leak into the
            # next one.
            distance_updates = {
                "stop_tolerance_m":
                    policy_mod.Config.__dataclass_fields__["stop_tolerance_m"].default,
            }
            for key in ("stop_distance_m", "stop_tolerance_m"):
                if key not in args or args[key] is None:
                    continue
                try:
                    if isinstance(args[key], bool):
                        raise ValueError("must be a finite nonnegative number")
                    value = float(args[key])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("must be a finite nonnegative number")
                    distance_updates[key] = value
                except (TypeError, ValueError, OverflowError) as error:
                    return self._error(f"配置 {key} 无效：{error}")
            try:
                candidate = replace(self._config, **distance_updates)
            except (TypeError, ValueError, OverflowError) as error:
                return self._error(f"停止距离配置无效：{error}")
            self._config = candidate
            # A new target discards everything remembered about the old one —
            # the search direction and the stuck timer both refer to a target
            # that is no longer being chased.
            self._publish_stop_if_moving()
            self._cancel_active_action("导航被新指令替换")
            obstacles = self._state.active_scan.obstacles
            self._state = policy_mod.State(target=target)
            self._state.active_scan.obstacles = obstacles
            self._last_decision = None
            self._last_tick = 0.
            self._command_window = (0., 0.)
            self._paused = False
            with self._output_lock:
                self._output_blocked = False
            # **The card mints this, agent-core does not supply it.** The ACP
            # contract runs the other way from what it looks like: an async tool
            # returns an `action_id` in its reply, agent-core parses it out and
            # registers the pending action (`mcp_client.py`, the ACP section),
            # and the completion later refers back to it. Reading it out of
            # `args` — which is what this did first — finds nothing, so no
            # pending is ever registered and no completion can be matched.
            action_id = self._acp_action_id = f"navi_{uuid.uuid4().hex[:12]}"
            arrival = {"stop_distance_m": self._config.stop_distance_m,
                       "stop_tolerance_m": self._config.stop_tolerance_m,
                       "arrival_distance_m": self._config.arrival_distance_m}
        log.info("navi navigate_to: target=%r", target)
        out = {"state": "running", "target": target, "topic": self._topic,
               # agent-core reads this back out to register the pending action.
               # Without it in the reply the action completes instantly as far
               # as the barrier is concerned, and the completion POST below
               # later refers to an id nobody is waiting on.
               "action_id": action_id,
               **arrival,
               "degraded": self._degradations()}

        # Answer "is this target visible right now" immediately.
        #
        # Not visible is **not** a refusal — "turn around and find the chair" is
        # legitimate, and the target may well be out of frame. But replying only
        # "running" is not enough either: that is what this did, so a mistyped
        # key bought a cheerful "started", and the reason surfaced sixteen
        # seconds later in info().last, after a full turn, long after the caller
        # had stopped looking. It can be known at the moment of the call.
        visible = self._visible_keys()
        if visible and not self._matches_anything(target, visible):
            out["warning"] = (f"目标 {target!r} 不在当前可见列表里，将转身搜索；"
                              f"若它其实就在眼前，多半是 key 抄错了")
            out["visible_now"] = visible
        return out

    def _stability_bar(self, frames: int) -> int:
        """How many of `frames` an object must appear in to count as really there."""
        ratio = self._config.confirm_hits / max(1, self._config.confirm_window)
        return max(1, min(frames, int(round(frames * ratio))))

    def _visible_keys(self) -> list:
        with self._obs_lock:
            frames = list(self._recent)
        if not frames:
            return []
        return [o["key"] for o in policy_mod.stable_objects(
            frames, min_frames=self._stability_bar(len(frames)),
            config=self._config)]

    @staticmethod
    def _matches_anything(target: str, keys) -> bool:
        """和 select_target 同一套宽松度：key 全等，或名字部分匹配。"""
        wanted = target.strip().lower()
        return any(wanted == k.lower() or wanted in k.split("#")[0].lower()
                   for k in keys)

    def _stop_navigation(self):
        self._cancel_scheduled_motion(block=True)
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            self._publish_stop_if_moving()
            self._cancel_active_action("用户停止导航")
            obstacles = self._state.active_scan.obstacles
            self._state = policy_mod.State()
            self._state.active_scan.obstacles = obstacles
        return {"state": "running", "message": "已停止导航，卡片仍在运行"}

    def _halt(self, halted: bool):
        if halted:
            self._cancel_scheduled_motion(block=True)
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            # A paused policy does not tick, so it cannot clear its own gain
            # schedule before resume. Keep the track, but restart gain gently.
            if halted:
                self._publish_stop_if_moving()
                self._state.active_scan.invalidate()
                self._state.commanded = (0., 0., 0.)
            if self._paused != bool(halted):
                self._last_tick = 0.
                self._command_window = (0., 0.)
                self._state.moving_for_s = 0.
                self._state.dwa_progress.rebaseline()
            self._state.adaptive_fwd_scale = 1.0
            self._paused = bool(halted)
            if not halted:
                with self._output_lock:
                    self._output_blocked = False
        return {"state": "paused" if halted else "running",
                "target": self._state.target}

    def _stop(self, *, cancel_start=True):
        self._cancel_scheduled_motion(block=True)
        with self._lock:
            if self._starting and cancel_start:
                self._start_cancelled = True
            if not self._running:
                return {"state": "idle"}
            self._publish_stop_if_moving()
            self._cancel_active_action("导航卡片已停止")
            self._running = False
            self._paused = False
            node, self._node = self._node, None
            timer, self._timer = self._timer, None
            with self._output_lock:
                command_timer, self._command_timer = self._command_timer, None
                self._publisher = None

        # Detach before destroying handles that may still be in the wait set.
        if node is not None and self._executor is not None:
            try:
                self._executor.remove_node(node)
            except Exception:                                 # noqa: BLE001
                pass
        self._cancel_pending_depth_bind(node)
        if node is not None:
            for active_timer in (timer, command_timer):
                if active_timer is not None:
                    try:
                        node.destroy_timer(active_timer)
                    except Exception:                         # noqa: BLE001
                        pass
            try:
                node.destroy_node()
            except Exception:                                 # noqa: BLE001
                pass
        return {"state": "stopped"}

    def _unwind(self):
        self._stop_view_thread()
        self._stop(cancel_start=False)

    def _stop_view_thread(self):
        self._view_stop.set()
        thread, self._view_thread = self._view_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._view_queue = None

    def _config_action(self, args: dict):
        changed = {}
        ignored = []
        for key, value in (args or {}).items():
            if key in _IGNORED_LEGACY_FIELDS:
                ignored.append(key)
                continue
            field = policy_mod.Config.__dataclass_fields__.get(key)
            if field is None:
                continue
            if key not in _RUNTIME_CONFIG_FIELDS:
                ignored.append(key)
                continue
            if value is None:
                if key in _BOOL_TUNING_FIELDS:
                    return self._error(f"配置 {key} 无效：must be a boolean")
                continue
            # Coerce to the field's own type. Blanket `float()` turned
            # `use_lateral` into 1.0 — truthy, so it worked, which is exactly
            # how a field ends up holding the wrong type for a year.
            cast = (bool if field.type in ("bool", bool)
                    else int if field.type in ("int", int) else float)
            try:
                if key in _BOOL_TUNING_FIELDS and not isinstance(value, bool):
                    raise ValueError("must be a boolean")
                if key not in _BOOL_TUNING_FIELDS and isinstance(value, bool):
                    raise ValueError("must be a finite nonnegative number")
                changed[key] = cast(value)
                if key not in _BOOL_TUNING_FIELDS:
                    if not math.isfinite(changed[key]) or changed[key] < 0:
                        raise ValueError("must be a finite nonnegative number")
            except (TypeError, ValueError, OverflowError) as error:
                return self._error(f"配置 {key} 无效：{error}")

        with self._lock:
            refresh = "control_interface" in args
            if self._starting and (changed or refresh):
                return self._error("卡片正在启动，暂不能修改参数")
            descriptor = self._descriptor
            if refresh:
                if not self._running:
                    return {"status": "idle"}
                descriptor = args["control_interface"]
                if (not self._descriptor or not isinstance(descriptor, dict)
                        or {key: value for key, value in self._descriptor.items() if key != "limits"}
                        != {key: value for key, value in descriptor.items() if key != "limits"}):
                    return self._error("下游动作空间已变更，请重新启动 Navi")
                limits = descriptor.get("limits")
                if not isinstance(limits, dict) or any(
                        not isinstance(limits.get(key), (tuple, list))
                        or len(limits[key]) != ACTION_DIM
                        or any(type(value) not in (int, float) or not math.isfinite(value)
                               for value in limits[key])
                        for key in ("lower", "upper", "min_magnitude", "min_magnitude_moving",
                                    "max_delta_per_step")
                        if key in ("lower", "upper") or key in limits):
                    return self._error("下游速度限制无效")
                if any(lo > hi for lo, hi in zip(limits["lower"], limits["upper"])):
                    return self._error("下游速度限制无效")
                problems = policy_mod.command_limit_problems(descriptor)
                if problems:
                    return self._error("导航速度限制不兼容：" + "；".join(problems))
            # Stage a complete replacement so the policy never observes half
            # of a config request. Copy effective geometry adopted from the
            # camera/chassis; rebuilding from YAML would discard that reading.
            try:
                candidate = replace(self._config, **changed)
            except (TypeError, ValueError, OverflowError) as error:
                return self._error(f"配置无效：{error}")
            notes = self._limit_notes
            if self._running and (changed or refresh):
                # Restore requested ceilings before adoption, including those
                # unchanged by this request. Otherwise an already-clamped
                # ceiling loses its explanatory note on the next gain change.
                for key in ("vx_max", "vy_max", "wz_max", "search_rate", "use_lateral"):
                    setattr(candidate, key, changed.get(
                        key, self._cfg.get(
                            key, policy_mod.Config.__dataclass_fields__[key].default)))
                notes = policy_mod.adopt_limits(candidate, descriptor, rate_hz=self._rate_hz)
            if any(key in changed and getattr(candidate, key) != getattr(self._config, key)
                   for key in ("stop_distance_m",
                               "stop_tolerance_m", "slow_distance_m")):
                # A successful gain/boundary change starts a fresh schedule;
                # tracker state and unrelated navigation counters stay intact.
                self._state.adaptive_fwd_scale = 1.0
            if changed or (refresh and descriptor != self._descriptor):
                if self._command_timer is not None or self._staged_dwa_command is not None:
                    self._publish_stop_if_moving()
                    self._command_window = (0., 0.)
            self._config = candidate
            self._cfg.update(changed)
            self._limit_notes = notes
            if refresh and descriptor != self._descriptor:
                self._descriptor = descriptor
                self._descriptor_changed = True
            result = {"status": "configured", "config": changed,
                      "effective_config": {key: getattr(candidate, key)
                                           for key in changed}}
            if refresh:
                result["control_interface_updated"] = True
            if ignored:
                result["ignored_parameters"] = ignored
            return result

    def _info(self):
        with self._obs_lock:
            pairing = dict(source_key=self._pair_source, capture_clock_mapped=self._pair_clock_mapped,
                           history_frames=self._depth_history.max_frames,
                           history_ms=self._depth_history.retain_ns // 10**6, max_pair_delta_ns=self._pair_skew_ns,
                           pending=sum(ns > self._paired_depth_high_ns for ns in self._pending_detections),
                           samples=[dict(row) for row in self._pair_diagnostics],
                           recent_inputs=[dict(row) for row in self._pair_input_diagnostics])
        with self._lock, self._output_lock:
            decision = self._last_decision
            return {
                "state": ("running" if self._running and not self._paused else
                          "paused" if self._running else "idle"),
                "topic": self._topic,
                # **agent-core registers monitored topics from here, not from
                # the tool schema.** After starting each card, api/config.py
                # takes `topic_out` out of its `info()` reply and calls
                # `register_topic_internal`; inspection subscribes off the back
                # of that, and only then does the canvas data-flow panel have
                # anything to show. Without it the card is entirely healthy, the
                # messages really are on the bus, and the panel is empty for
                # ever — which is exactly how it presented on r1_sz: subscribing
                # to /actucore/navi/cmd with rclpy received commands at 10 Hz
                # while the canvas showed nothing.
                # Both ports. agent-core registers the bus topics off this
                # reply, so a port missing here is a card that publishes into a
                # topic the dashboard never subscribes to — healthy everywhere,
                # invisible in the panel.
                "topic_out": [{"topic": self._topic, "format": TOPIC_FORMAT},
                              {"topic": self._view_topic,
                               "format": "image/jpeg"}],
                "target": self._state.target,
                "rate_hz": self._rate_hz,
                "body_model": {"footprint_source": self._config.footprint_source,
                               "sources": dict(self._config.body_sources),
                               "declared_front_rear_m": self._config.body_extents,
                               "declared_half_length_m": self._config.body_half_length,
                               "pivot_forward_right_m": self._config.rotation_center,
                               "half_width_m": self._config.half_width_m},
                "motion_response": {"command_slew": self._config.command_slew,
                                    "acceleration": self._config.motion_acceleration,
                                    "braking": self._config.motion_braking,
                                    "axis_units": ("m/s²", "m/s²", "rad/s²"),
                                    "sources": {"acceleration": "generic_default", "braking": "generic_default",
                                                **self._config.response_sources},
                                    "startup_delay_s": self._config.startup_delay_s,
                                    "tracking_residual": (vars(self._config.tracking_residual).copy()
                                                          if self._config.tracking_residual else None)},
                "config": {**{key: getattr(self._config, key)
                              for key in _TUNING_FIELDS},
                           "max_obs_age_ms": self._config.max_obs_age_ms,
                           "max_depth_age_ms": self._config.depth_age_limit_ms,
                           "scan_odom_linear_tolerance_mps": self._config.scan_odom_linear_tolerance_mps,
                           "max_feedback_gap_ms": self._config.max_feedback_gap_ms,
                           "max_speed_age_ms": policy_mod.SPEED_SAMPLE_MAX_AGE_MS,
                           "use_obstacle_history": self._config.use_obstacle_history,
                           "stop_tolerance_m": self._config.stop_tolerance_m,
                           "arrival_distance_m": self._config.arrival_distance_m,
                           "k_fwd": self._config.k_fwd,
                           "adaptive_k_fwd": self._config.adaptive_k_fwd,
                           "k_yaw": self._config.k_yaw,
                           "response_yaw_gain": self._config.response_yaw_gain,
                           "vx_max": self._config.vx_max,
                           "vy_max": self._config.vy_max,
                           "wz_max": self._config.wz_max,
                           "search_rate": self._config.search_rate,
                           "use_lateral": self._config.use_lateral,
                           "obstacle_stop_m": self._config.obstacle_stop_m,
                           "slow_distance_m": self._config.slow_distance_m,
                           "side_clearance_m": self._config.side_clearance_m,
                           "local_planning": self._config.local_planning,
                           "local_controller": self._config.local_controller,
                           "dwa_horizon_s": self._config.dwa_horizon_s,
                           "dwa_samples": self._config.dwa_samples,
                           "local_geometry_ready": self._config.local_geometry is not None},
                "target_pairing": pairing,
                "downstream_limits": self._descriptor.get("limits") or {},
                "published": self._published,
                "dwa": {"decision": deepcopy(self._state.dwa_trace),
                        "totals": deepcopy(self._state.dwa_totals),
                        "publication": deepcopy(self._dwa_publication)},
                "gains": {
                    "forward": {"base": self._config.k_fwd,
                                "effective": getattr(decision, "k_fwd_effective", None)},
                    "yaw": {"base": (self._config.response_yaw_gain
                                      if self._config.response_yaw_gain is not None
                                      else self._config.k_yaw),
                            "effective": getattr(decision, "k_yaw_effective", None),
                            "source": ("driver_response"
                                       if self._config.response_yaw_gain is not None
                                       else "configured_default")}},
                "odom_timing": {"max_age_ms": self._odom_max_age_ms,
                                "interface": dict(self._odom_interface)},
                # (width, height) of the frame vop's boxes are in. (0, 0) means
                # no declaration arrived and boxes cannot be used — see
                # `_degradations`.
                "objects_frame": list(self._objects_frame),
                "image_age_ms": (int(time.time() * 1000) - self._image_ms
                                 if self._image_ms else None),
                # Why the overlay has a box or has not, without guessing: how
                # many detections arrived, how many carry a usable box, and how
                # many of those are the thing being chased.
                "boxes": self._box_stats(),
                "inputs": dict(self._binding),
                # Which precision the card is actually operating at. A card
                # falling back to the summary and a card working properly look
                # identical from downstream, and the difference is metres.
                "degraded": self._degradations(),
                "last": ({"status": decision.status, "reason": decision.reason,
                          "distance_m": decision.distance_m,
                          "bearing": decision.bearing,
                          "k_fwd_effective": getattr(decision, "k_fwd_effective", None),
                          "k_yaw_effective": getattr(decision, "k_yaw_effective", None)}
                         if decision else None),
                # **Coasting has to be visible here.** A robot walking towards a
                # prediction and a robot walking towards something it can see
                # produce identical commands, and only this says which is which.
                "track": self._state.tracker.describe(),
                "error": self._last_error,
            }

    def _degradations(self) -> list:
        # No degradations while not running. A degradation means "running, but
        # missing something"; a card that has not started has nothing bound
        # because it has not started, and reporting "only the depth summary is
        # wired" there is inventing a fact — which it did on r1_sz, with
        # `inputs` empty.
        if not self._running:
            return []
        out = []
        if self._config.obstacle_stop_m >= self._config.arrival_distance_m:
            out.append(
                f"障碍停车距离 obstacle_stop_m={self._config.obstacle_stop_m:g} m "
                f"达到或超过到达阈值 arrival_distance_m={self._config.arrival_distance_m:g} m；"
                "目标可能先触发避障停车而无法到达。请结合实际底盘外廓核对距离设置；"
                "自适应P不会降低避障停车距离")
        if not self._binding.get("depth_map"):
            out.append("只接了深度摘要，没有深度图 —— 距离按目标所在的三分之一"
                       "画面估计，精度明显变差；避障也退回按画面三等分判断，"
                       "那是一个**角度**扇区，近处比机器人还窄（0.8 m 处只覆盖"
                       "±0.16 m），肩膀会擦到判据之外的东西。摘要还无法表达"
                       "「这一段有多少像素是有效的」，所以满是空洞的一段会被"
                       "当成空旷。到达需要有效的目标测距")
        if not self._binding.get("odom"):
            out.append("没接 state/odom —— 无卡死保护，撞上东西不会自己停；"
                       "目标被遮挡时只能按**指令**（而非实测）推算它去了哪；"
                       "搜索的「转满一圈」也按指令算，机器人没真转也会报 target lost。"
                       "dry_run、姿态被拒、死区归零都会让两者对不上")
        # The chassis is wired but swallowing everything. Without this the card
        # reports a healthy stream of commands, the driver reports APPLIED, and
        # the robot stands still — which is exactly how it presented on r1_sz
        # right after a deploy reset the driver's config to its image defaults.
        if self._descriptor.get("dry_run"):
            out.append("下游底盘是 dry_run —— 指令会被完整接收、检查、计数，"
                       "然后**丢掉**，机器人不会动")
        if self._descriptor.get("rotate_only"):
            out.append("下游底盘是 rotate_only —— vx/vy 会被清零，只执行转向")
        if self._running and not self._descriptor:
            out.append("没有接驱动的底盘命令卡片 —— 指令只发到话题上，"
                       "不会驱动任何硬件（想看它算什么的话，这是对的）")
        out.extend(self._limit_notes)
        out.extend(self._response_notes)
        out.extend(self._odom_notes)
        out.extend(self._camera_notes)
        if not all(self._objects_frame):
            # **Not a cosmetic loss.** Without the frame size vop's pixel boxes
            # cannot be normalised, and `target_distance` silently drops from
            # "percentile over the whole target" to "one small patch at its
            # centre" — the degradation this card documents as the cost of vop
            # running without `publish_bbox`, reached by a different route and
            # previously reported by nothing. The overlay's missing box is the
            # same fact, seen.
            out.append("vop 没有声明 camera_info 的分辨率 —— 它的像素框无法归一化，"
                       "目标距离退化成中心一小块取样（而不是整框取分位），叠加图上"
                       "也不会有目标框")
        for hint in (self._binding.get("unknown") or []):
            out.append(f"有一路输入没有被使用：{hint}")
        return out

    def _error(self, message: str):
        with self._lock:
            self._last_error = message
        log.warning("navi: %s", message)
        return {"state": "error", "message": message}

    # ── wiring ───────────────────────────────────────────────────────────────

    # The output-topic suffixes perception defines for itself
    # (plugins/vop.py::output_topic_for, plugins/visual_depth.py::
    # output_topics_for). Roles come from these, not from whether a topic
    # currently has a publisher — see _bind_inputs.
    #
    # The order matters: visual_depth_summary has to precede visual_depth, or
    # the summary topic is matched as a depth map by its shared prefix.
    _ROLE_SUFFIXES = (
        ("/visual_depth_summary", "depth_summary"),
        ("/visual_depth", "depth_map"),

        # Hardware drivers may publish metric depth directly. Support both
        # normal camera/depth paths and namespaced head cameras.
        ("/camera/head/depth", "depth_map"),
        ("/camera/depth", "depth_map"),
        ("/depth", "depth_map"),

        ("/objects", "objects"),
        ("/state/odom", "odom"),
    )

    @staticmethod
    def _declared_format(bindings, topic: str) -> str:
        """Return the explicit format for one bound topic, if one was sent.

        Agent Core may carry bindings as a topic-keyed mapping or as entries
        containing ``topic``, ``format`` and ``port_index``.  Port index is not
        used to infer a type: the resolved topic is the stable identity once
        the canvas is started.  Accepting both shapes keeps this reader
        compatible with existing callers while avoiding a positional guess.
        """
        if isinstance(bindings, dict):
            entry = bindings.get(topic)
            if isinstance(entry, str):
                return entry
            if isinstance(entry, dict):
                return str(entry.get("format") or "")
            entries = bindings.get("bindings") or bindings.get("inputs") or ()
        else:
            entries = bindings or ()
        for entry in entries:
            if isinstance(entry, dict) and entry.get("topic") == topic:
                return str(entry.get("format") or "")
        return ""

    def _cancel_pending_depth_bind(self, node=None):
        timer, self._depth_bind_timer = self._depth_bind_timer, None
        self._depth_bind_deadline = 0.0
        self._depth_bind_topic = ""
        if timer is not None and node is not None:
            try:
                node.destroy_timer(timer)
            except Exception:                                 # noqa: BLE001
                pass

    def _bind_inputs(self, node, topics, declarations=None, input_bindings=None):
        """把连上来的话题分派到角色。

        **上游此刻有没有在发布，不参与这个判断。** 这一条是真机上换来的：
        perception 的卡片启动时会先回一个 `loading`（TensorRT engine 在后台加
        载），agent-core 明确支持这种返回并会轮询到 `settled`，但在那之前 ROS
        图上是空的。早先这里靠查图里的消息类型定角色，于是 visual_depth 还在
        加载时，它的话题被判成「无发布者、认不出」，navi 启动失败，整个项目按
        严格模式回滚 —— 而日志的下一行正是 `visual_depth settled: running`。
        连线完全正确，报错却说没连上。

        所以角色按**话题名**判定：后缀由 perception 自己的 `output_topic_for` /
        `output_topics_for` 决定，是个确定的契约，不依赖时序。消息类型只在名字
        认不出来时作为兜底 —— 那时图里有没有发布者才真的有参考价值。

        还没有数据不是错误：`observation()` 会把未收到或过期的输入视为缺失，
        此时策略不会开始运动。
        """
        epoch = self._input_epoch
        bound = {"objects": "", "depth_map": "", "depth_summary": "", "odom": "",
                 "image": ""}
        unknown = []
        topics = tuple(topics)

        for topic in topics:
            role = self._role_of(topic)
            if not role:
                declared = self._declared_format(input_bindings, topic) or self._declared_format(declarations, topic)
                camera = declared == "image/jpeg" or (not declared and any(
                    topic + suffix in topics for suffix in ("/objects", "/visual_depth", "/visual_depth_summary")))
                role, hint = self._role_from_graph(node, topic, camera=camera)
                if not role:
                    unknown.append(hint)
                    continue
            # First topic of a role wins. Two depth maps wired to one card is
            # a slip on the canvas, and silently switching to whichever came
            # last only makes "why is the distance wrong" harder to answer.
            if not bound[role]:
                bound[role] = topic

        missing = []
        if not bound["objects"]:
            missing.append("vop 的检测结果")
        if not bound["depth_map"] and not bound["depth_summary"]:
            missing.append("深度（深度图或深度摘要，至少一路）")
        if missing:
            return bound, ("导航需要的观测没有连上：" + "、".join(missing)
                           + "。请在画布上把 vop 卡片和 visual_depth 卡片的输出"
                             "连到本卡片的输入端口。"
                           + (f"（无法识别的输入：{'、'.join(unknown)}）"
                              if unknown else ""))

        # Everything required is present, but something else is wired and not
        # recognised: do not block the start — the observations are all there —
        # and do not pretend not to have noticed either. The operator drew that
        # line on purpose, and an ignored input looks exactly like a working one
        # on the canvas. It goes into the degradations.
        bound["unknown"] = unknown

        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        qos = _sensor_qos()
        if bound["depth_map"]:
            # The map is authoritative for clearance. A summary must not
            # refresh the age or identity of a different, retained map.
            bound["depth_summary"] = ""
            topic = bound["depth_map"]
            # ``camera_info`` is optical metadata, not a wire-format registry.
            # Prefer the canvas binding when supplied; keep the declaration
            # fallback for callers that already attach format to it.
            fmt = self._declared_format(input_bindings, topic)
            if not fmt:
                fmt = self._declared_format(declarations, topic)
            declared = {"image/depth-zlib": CompressedImage}.get(fmt)
            if fmt and declared is None:
                # `image/depth-z16` used to be accepted here. It is retired:
                # every driver that published it was already producing exactly
                # 640x480 little-endian 16UC1 — the zlib form's contract — and
                # the raw form costs ~614 KB/frame, which saturates ARM64 CPU
                # on DDS serialization. The sources were converted in
                # phanthymotus-driver#419. Named explicitly rather than lumped
                # in with "incompatible", because a robot still running a
                # pre-#419 driver image hits exactly this and the fix is to
                # update that image, not to rewire the canvas.
                if fmt == "image/depth-z16":
                    return bound, (
                        f"深度输入是 image/depth-z16：{topic}。该格式已停用 —— "
                        f"请把这台机器的驱动镜像更新到含 phanthymotus-driver#419 "
                        f"的版本，它会改发 image/depth-zlib（同样是 640x480 "
                        f"uint16 毫米，只是压缩过）。")
                return bound, f"深度输入格式不兼容：{fmt}（JPEG预览不能作米制深度）"

            def bind_depth():
                types = set(dict(node.get_topic_names_and_types()).get(topic) or [])
                # Only CompressedImage now. A raw `sensor_msgs/msg/Image` on a
                # depth topic lands in the `types and not observed` branch
                # below and is refused by type rather than bound to a decoder
                # that no longer exists.
                supported = {"sensor_msgs/msg/CompressedImage": CompressedImage}
                observed = [supported[t] for t in types if t in supported]
                if len(types) > 1 or (types and not observed):
                    raise ValueError(f"深度话题类型冲突：{topic}: {sorted(types)}")
                if declared and observed and observed[0] is not declared:
                    raise ValueError(f"深度声明与ROS类型不一致：{topic}")
                selected = declared or (observed[0] if observed else None)
                if selected is None and topic.endswith("/visual_depth"):
                    selected = CompressedImage
                if selected is None:
                    return False
                callback = partial(self._on_depth_map, epoch=epoch)
                # The planner replaces its current depth map on every callback.
                # Decoding older maps ahead of the newest one spends its time budget.
                # Depth decoding and ground fitting must not serialize odom and detector callbacks.
                node.create_subscription(selected, topic, callback, _sensor_qos(depth=1),
                                         callback_group=MutuallyExclusiveCallbackGroup())
                self._cancel_pending_depth_bind(node)
                with self._lock:
                    if self._last_error.startswith(f"深度话题 {topic} 等待超过"):
                        self._last_error = ""
                return True

            try:
                ready = bind_depth()
            except ValueError as error:
                return bound, str(error)
            if not ready:
                def retry_depth():
                    # A stopped/restarted card must never let a timer from its
                    # previous node create a late duplicate subscription.
                    if not self._running or self._node is not node:
                        self._cancel_pending_depth_bind(node)
                        return
                    try:
                        if bind_depth():
                            return
                    except Exception as error:
                        with self._lock:
                            self._last_error = f"深度订阅失败：{error}"
                        self._cancel_pending_depth_bind(node)
                        return
                    if time.monotonic() >= self._depth_bind_deadline:
                        with self._lock:
                            self._last_error = (
                                f"深度话题 {topic} 等待超过 {_DEPTH_TYPE_WAIT_S:g}s，"
                                "尚未发现可识别的 ROS 消息类型；持续等待发布者"
                            )
                        # Keep retrying while Navi is running. A late driver
                        # must not leave depth permanently unsubscribed.
                        self._depth_bind_deadline = float("inf")

                self._depth_bind_topic = topic
                self._depth_bind_deadline = time.monotonic() + _DEPTH_TYPE_WAIT_S
                self._depth_bind_timer = node.create_timer(0.1, retry_depth)
            vendor = camera_mod.for_topic(declarations, topic).get("vendor")
            mount = camera_mod.mount_topic(vendor) if isinstance(vendor, dict) else None
            if mount:
                bound["body_mount"] = mount
                node.create_subscription(String, mount, lambda msg: self._on_string("body_mount", msg, epoch=epoch), qos)
        if bound["image"]:
            # Kept as bytes and decoded only when a frame is drawn: the camera
            # runs at 15 fps and the overlay at 5, so decoding on arrival would
            # spend two thirds of the work on frames nobody looks at.
            node.create_subscription(CompressedImage, bound["image"],
                                     self._on_image, qos)
        for role in ("objects", "depth_summary", "odom"):
            if bound[role]:
                node.create_subscription(
                    String, bound[role],
                    lambda message, r=role: self._on_string(r, message, epoch=epoch), qos)
        return bound, ""

    def _role_of(self, topic: str) -> str:
        """角色，纯按话题名。认不出返回 ''。"""
        for suffix, role in self._ROLE_SUFFIXES:
            if topic.endswith(suffix):
                return role
        return ""

    def _role_from_graph(self, node, topic: str, *, camera=False):
        """兜底：名字认不出时问 ROS 图。返回 (role, hint)。

        到这里才看发布者是合理的 —— 名字已经没能给出答案，图是仅剩的线索。
        """
        types = dict(node.get_topic_names_and_types()).get(topic) or []
        if not types and camera:
            # Use the explicit JPEG binding or the source of a connected
            # perception output while DDS discovery is still settling.
            return "image", ""

        # Hardware depth topics do not always follow perception's
        # `/visual_depth` naming convention. If ROS tells us this is an Image
        # stream and the topic itself is clearly depth, bind it as metric depth
        # instead of treating it as a camera preview.
        # Only accept real depth endpoints. Avoid turning topics such as
        # `/camera/depth_preview` (JPEG preview) into metric depth.
        topic_lower = topic.lower()
        if topic_lower.endswith("/depth"):
            if any(n.endswith("Image") for n in types):
                return "depth_map", "raw depth Image"
            if any(n.endswith("CompressedImage") for n in types):
                return "depth_map", "compressed depth"

        if any(n.endswith(("CompressedImage", "Image")) for n in types):
            # **The camera, not the depth map.** perception derives its depth
            # topic from the camera's (`<camera>/visual_depth`), so a
            # CompressedImage whose name does not end in that suffix cannot be
            # the depth map — `_role_of` would already have caught it. Guessing
            # `depth_map` here instead would bind the raw camera as depth and
            # produce distances from JPEG bytes; guessing wrong this way costs
            # only the loud "depth is not connected" refusal at start.
            return "image", ""
        if any(n.endswith("String") for n in types):
            # Three different payloads ride on String and the name says
            # nothing, so a wrong guess means reading a depth summary as
            # odometry or the reverse — and the robot then acts on entirely the
            # wrong numbers. Do not guess.
            return "", f"{topic}（String，但话题名不符合 perception 的命名约定，无法确定用途）"
        return "", f"{topic}（{'/'.join(types) or '暂无发布者，且话题名不符合命名约定'}）"

    def _normalise_boxes(self, payload: dict) -> dict:
        """Give every detection a `bbox_norm`, from the pixel box vop publishes.

        **These two sides never agreed on a key.** vop publishes `bbox` in *its
        camera's* pixels; `policy.target_distance` asks for `bbox_norm` in 0..1.
        Nobody publishes that name, so the box path has never once run: every
        target's distance has come from the centre-patch fallback, and
        `_degradations()` did not catch it because it checks the config switch
        rather than whether a box ever arrived.

        `sample_box`'s own docstring says why the normalised form is the one
        that crosses the boundary: vop's pixels are in its camera's resolution
        and the depth map has been resampled to 640x480, so passing pixels
        across "produces plausible numbers for the wrong part of the image".
        The contract was right; the key name was never wired.

        The frame size comes from the camera declaration on the objects topic
        (`motus.camera/1`). **No declaration, no conversion** — inferring the
        resolution from a box that happens to be large would be exactly the kind
        of plausible guess this card keeps being bitten by.
        """
        objects = (payload or {}).get("objects")
        if not isinstance(objects, list):
            return payload
        width, height = self._objects_frame
        for obj in objects:
            if not isinstance(obj, dict) or obj.get("bbox_norm"):
                continue
            box = obj.get("bbox")
            if not box or len(box) != 4 or not (width and height):
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            obj["bbox_norm"] = [x1 / width, y1 / height, x2 / width, y2 / height]
        return payload

    def _install_target_pair(self, pair):
        """Publish under the observation lock; outstanding proofs hold only the small revision token."""
        self._target_observation = pair
        if pair.capture_ms is not None:
            capture = _TargetCaptureDependency.from_sample(pair.depth, pair.detections.get("source_stamp_ns"),
                                                          pair.registrations)
            if self._target_capture_changed(capture):
                self._superseded_pair_revisions.add(pair.revision)
            else:
                self._target_capture_dependencies[pair.revision] = capture
        else:
            self._target_capture_dependencies[pair.revision] = None

    def _target_capture_changed(self, capture):
        for ns, original_pose, original_mount, original_valid in capture.registrations:
            mounted = self._projection_mount(ns)
            if (self._capture_pose_at(ns) != original_pose or mounted is None
                    or local_path.array_revision(mounted[0]) != original_mount or mounted[1] != original_valid):
                return True
        mount = self._mounts.get(capture.stamp_ns) if capture.mounted else None
        matrix, valid = mount if mount is not None else (None, None)
        pose = self._capture_pose_at(capture.stamp_ns)
        return (pose != capture.pose or valid != capture.validated
                or local_path.array_revision(matrix) != capture.mount_revision
                or (self._depth_source_ns == capture.stamp_ns
                    and local_path.array_revision(self._depth_ground) != capture.ground_revision))

    def _retire_changed_target_captures(self):
        """Called under the observation lock, including on the geometry writer's commit."""
        for revision, capture in tuple(self._target_capture_dependencies.items()):
            if capture is not None and self._target_capture_changed(capture):
                self._superseded_pair_revisions.add(revision)
                del self._target_capture_dependencies[revision]

    def _usable_target_pair(self):
        pair = self._target_observation
        return pair if pair is not None and pair.revision not in self._superseded_pair_revisions else None

    def _reset_detector_order(self):
        with self._detector_ready:
            self._detector_order = _DetectorOrder()
            self._detector_ready.notify_all()

    def _reset_pair_source(self, source):
        self._superseded_pair_revisions.update(self._target_capture_dependencies)
        self._target_capture_dependencies.clear()
        self._pair_generation += 1
        self._reset_detector_order()
        self._depth_inflight.clear()
        self._pair_source = (self._pair_generation, *source) if source else None
        self._paired_depth_high_ns = 0
        self._detector_high_ns = None
        self._target_observation = None
        self._projection_attempt = None
        self._pending_detections.clear()
        self._depth_history.clear()
        self._objects, self._objects_ms = None, 0
        self._recent.clear()
        self._depth_ms = 0
        self._depth_high_ns = self._depth_source_ns = self._depth_coordinate_frame = None
        self._depth_map = self._depth_ground = self._depth_projection = self._surface_previous = None
        self._depth_front_flank_ms = (None, None)
        self._depth_passing_flanks = ((None, False), (None, False))
        self._depth_bands = {}
        self._mounts.clear()
        self._registration_times.clear()
        self._obstacle_poses.clear()

    def _accept_source(self, role, ns, now):
        if self._pair_source is None or type(ns) is not int or ns <= 0:
            return True
        newest = self._depth_high_ns if role == "depth" else self._detector_high_ns
        if self._pair_clock_mapped:
            # Only the negotiated host-realtime mapping makes these clocks comparable.
            if ns // 10**6 > now:
                return False
            if (newest and now < max(self._depth_ms, self._objects_ms) and
                    newest // 10**6 > now and ns < newest):
                self._reset_pair_source(self._pair_source[1:])
        elif newest and ns + self._depth_history.retain_ns < newest:
            # Two derived outputs of one old source image are still a replay.
            # An unmapped clock needs an independent binding/epoch change.
            return False
        return True

    def _expire_target_inputs(self, now):
        self._depth_history.expire(now)
        retain_ms = self._depth_history.retain_ns // 10**6
        if not self._compensation_enabled():
            retain_ms = min(retain_ms, self._config.max_obs_age_ms)
        for stamp, (_, receipt) in tuple(self._pending_detections.items()):
            if now - receipt >= retain_ms:
                del self._pending_detections[stamp]

    def _projection_mount(self, ns):
        if self._target_mount_required:
            return self._mounts.get(ns)
        geometry = self._config.scan_geometry or self._config.local_geometry
        return (geometry.base_from_optical, None) if geometry is not None else None

    def _project_target_crops(self, objects, later, sample):
        """Use actual body/mount captures to carry detector crops into native depth."""
        geometry = self._config.scan_geometry or self._config.local_geometry
        depth_ns = sample["source_stamp_ns"]
        depth_pose, depth_mount = self._capture_pose_at(depth_ns), self._projection_mount(depth_ns)
        if (not self._pair_clock_mapped or geometry is None or geometry.horizontal is None
                or geometry.vertical is None or depth_pose is None or depth_mount is None):
            return (), (), ()
        if (self._pair_projection_distortion is None
                or any(value != 0. for value in self._pair_projection_distortion)):
            # The existing target sampler consumes pinhole pixels. An unknown
            # nonlinear ray warp cannot be treated as a rigid crop transfer.
            return (), (), ()
        depth_transform = depth_mod.capture_transform_for(geometry.mounted(depth_mount[0]), depth_pose, depth_ns)
        if depth_transform is None:
            return (), (), ()
        transforms, registrations = [], []
        frames = objects, *later
        for frame in frames:
            stamp = frame.get("source_stamp_ns")
            pose, mount = self._capture_pose_at(stamp), self._projection_mount(stamp)
            if pose is None or mount is None or pose.frame != depth_pose.frame:
                return (), (), ()
            transform = depth_mod.capture_transform_for(geometry.mounted(mount[0]), pose, stamp)
            if transform is None:
                return (), (), ()
            transforms.append(np.linalg.solve(transform, depth_transform))
            registrations.append((stamp, pose, local_path.array_revision(mount[0]), mount[1]))
        identity = (depth_ns, depth_pose, local_path.array_revision(depth_mount[0]),
                    local_path.array_revision(sample["map"]), tuple(registrations), tuple(map(id, frames)))
        if self._projection_attempt is not None and self._projection_attempt[0] == identity:
            return self._projection_attempt[1]
        indices, crops = reprojected_crops(objects, later, sample["map"],
            local_path.intrinsics_for(geometry, *sample["map"].shape), transforms,
            self._config.sustain_confidence, self._config.detector_size)
        result = indices, crops, tuple(registrations)
        # Retain the immutable detector owners so an id cannot be recycled
        # while this crop projection remains cached.
        self._projection_attempt = identity, result, frames
        return result

    def _join_target(self, ns, now, previous=None, *, rebuild=False):
        """Prefer exact acquisitions, then corroborate registered camera crops."""
        pending = self._pending_detections
        if self._pair_source is None or ns not in pending:
            return
        current, current_receipt = pending[ns]
        receipt = current_receipt
        if current is not self._objects:
            return
        sample = (None if rebuild else self._depth_history.match(self._pair_source, ns,
            max_delta_ns=self._pair_skew_ns, after_ns=self._paired_depth_high_ns))
        objects, indices, crops, registrations = current, (), (), ()
        if sample is None:
            if self._pair_source[1] == "registered" and "target_pair_max_delta_ns" in self._cfg:
                # Preserve an explicitly calibrated skew ceiling. Automatic
                # bracketing needs no additional declaration on the default path.
                return
            if len(pending) < 2:
                return
            # A shared JPEG or calibrated optical grid identifies the same rays.
            # Never extrapolate a crop past a missing detector.
            first = max(self._paired_depth_high_ns + 1, min(pending))
            sample = previous.depth if rebuild and previous is not None else (
                self._depth_history.newest_between(self._pair_source, first, ns))
            if sample is None:
                # A late range can complete between control ticks. Keep its
                # original revision and age while the same crop remains visible.
                if (previous is None
                        or previous.detections.get("source_stamp_ns") not in pending
                        or previous.revision in self._superseded_pair_revisions):
                    return
                sample = previous.depth
            depth_ns = sample["source_stamp_ns"]
            ns = max((stamp for stamp in pending if stamp <= depth_ns), default=None)
            if ns is None:
                # A late geometry correction cannot reconstruct an expired
                # detector bracket or give its metric pixels a younger age.
                return
            objects, receipt = pending[ns]
            skew_limit = self._depth_history.retain_ns
            compensate = self._compensation_enabled() and self._pair_compensation_mapped
            if not compensate:
                skew_limit = min(skew_limit, self._config.depth_age_limit_ms * 10**6)
            if self._detector_high_ns - ns >= skew_limit:
                return
            later = tuple(frame for stamp, (frame, _) in sorted(pending.items()) if stamp > ns)
            if self._target_mount_required or (self._compensation_enabled() and self._pair_compensation_mapped):
                indices, crops, registrations = self._project_target_crops(objects, later, sample)
            if not self._target_mount_required and not registrations:
                indices = corroborated_crops(objects, later, sample["map"].shape, self._config.sustain_confidence)
            if not any(index is not None for index in indices):
                return
        elif (ns != sample["source_stamp_ns"] and self._compensation_enabled() and self._pair_compensation_mapped):
            _, crops, registrations = self._project_target_crops(objects, (), sample)
        age_limit = min(self._config.max_obs_age_ms, self._config.depth_age_limit_ms)
        depth_ns = sample["source_stamp_ns"]
        capture_ms = min(ns, depth_ns) // 10**6 if self._pair_clock_mapped else None
        live_receipt = current_receipt if registrations and self._compensation_enabled() else receipt
        if (not 0 <= now-live_receipt < age_limit or not 0 <= now-sample["frame_id"] < age_limit
                or (capture_ms is not None and (capture_ms > now or
                    (not self._compensation_enabled() and now - capture_ms >= age_limit)))
                or (objects.get("source_frame_id") and sample.get("source_frame_id")
                    and objects["source_frame_id"] != sample["source_frame_id"])):
            return
        if previous is not None and sample is previous.depth and not rebuild:
            self._install_target_pair(previous.corroborated_by(current, indices, registrations))
            return
        self._paired_depth_high_ns = depth_ns
        self._install_target_pair(TargetObservation(objects, sample, capture_ms, self._pair_source, receipt,
                                                   current if current is not objects else None, indices,
                                                   crops, registrations))
        self._pair_diagnostics.append(dict(source_key=self._pair_source, source_stamp_ns=ns,
            capture_ms=capture_ms, depth_stamp_ns=depth_ns, depth_receipt_ms=sample["frame_id"],
            timing="capture" if capture_ms is not None else "receipt",
            confirmed_by_ns=self._detector_high_ns, detector_receipt_ms=receipt,
            detector_publication_s=objects.get("timestamp"), inference_latency_ms=objects.get("latency_ms")))

    def _historical_depth(self, ns, frame_id, received, projection):
        if self._pair_source is None or not ns:
            return
        depth = dict(map=projection.frame, source_key=self._pair_source, source_stamp_ns=ns,
                     source_frame_id=frame_id, frame_id=received, receipt_timed=not self._pair_clock_mapped)
        if projection.ground is not None:
            depth["ground"] = projection.ground
        if self._pair_clock_mapped:
            depth["capture_ms"] = ns // 10**6
            depth["obstacle_capture_pose"] = self._capture_pose_at(ns)
        if self._target_mount_required or self._binding.get("body_mount"):
            depth["body_mount_required"] = True
            mount = self._mounts.get(ns)
            if mount is not None:
                depth["body_from_optical"], depth["mount_accuracy_validated"] = mount
        self._depth_history.add(depth)
        self._join_target(self._detector_high_ns, int(time.time() * 1000))

    def _on_string(self, role, message, *, epoch=None):
        # The identity is inside the JSON. Assign arrival order before
        # parallel parsing so a fast duplicate cannot replace the original.
        received = int(time.time() * 1000)
        with self._detector_ready if role == "objects" else nullcontext():
            generation = self._pair_generation
            if epoch is None:
                epoch = self._input_epoch
            if role == "objects":
                if epoch != self._input_epoch:
                    return
                owner = self._detector_order
                ticket = owner.next_ticket
                owner.next_ticket += 1
        try:
            payload = json.loads(message.data)
        except Exception:                                     # noqa: BLE001
            payload = None
        if role != "objects":
            self._apply_string(role, payload, epoch, generation, received)
            return
        with self._detector_ready:
            self._detector_ready.wait_for(lambda: owner is not self._detector_order or ticket == owner.turn)
            if owner is not self._detector_order:
                return
        try:
            self._apply_string(role, payload, epoch, generation, received)
        finally:
            with self._detector_ready:
                if owner is self._detector_order:
                    owner.turn += 1
                    self._detector_ready.notify_all()

    def _apply_string(self, role, payload, epoch, generation, received):
        if not isinstance(payload, dict):
            return
        now = int(time.time() * 1000)
        with self._obs_lock:
            if (epoch is not None and epoch != self._input_epoch) or generation != self._pair_generation:
                return
            if role == "objects":
                ns = payload.get("source_stamp_ns")
                if not self._accept_source("objects", ns, now):
                    return
                self._pair_input_diagnostics.append(dict(role="objects", source_key=self._pair_source,
                    source_stamp_ns=ns, receipt_ms=received, detector_publication_s=payload.get("timestamp"),
                    inference_latency_ms=payload.get("latency_ms")))
                stamped = self._pair_source is not None and type(ns) is int and ns > 0
                if stamped and self._detector_high_ns is not None and ns <= self._detector_high_ns:
                    return
                objects = timing_mod.freeze(self._normalise_boxes(payload))
                self._objects, self._objects_ms = objects, received
                self._recent.append(objects)
                previous, self._target_observation = self._target_observation, None
                expected = self._depth_vendor.get("frame_id")
                if stamped and not (expected and objects.get("source_frame_id") and objects["source_frame_id"] != expected):
                    self._detector_high_ns = ns
                    pending = self._pending_detections
                    self._expire_target_inputs(now)
                    pending[ns] = objects, received
                    if len(pending) > (self._depth_history.max_frames or 1024):
                        del pending[min(pending)]
                    self._join_target(ns, now, previous)
                else:
                    self._pending_detections.clear()
            elif role == "depth_summary":
                if self._depth_map is not None:
                    return
                self._depth_bands = depth_mod.bands_from_summary(payload)
                self._depth_ms = now
            elif role == "body_mount":
                stamp = payload.get("stamp_ns")
                if type(stamp) is int and stamp > 0:
                    self._mounts[stamp] = camera_mod.capture_mount(self._depth_vendor, payload)
                    # Capture metadata must outlive each still-valid depth and
                    # detector frame, independently of the feedback sample rate.
                    retain_ms = max(self._config.max_obs_age_ms, self._config.depth_age_limit_ms)
                    if self._compensation_enabled():
                        retain_ms = max(retain_ms, self._depth_history.retain_ns // 10**6)
                    cutoff = (now - retain_ms) * 10**6
                    for old in tuple(self._mounts):
                        if old < cutoff:
                            del self._mounts[old]
                    # Tiny transforms have a separate hard bound for an input
                    # burst; normal high-rate cameras retain their full time window.
                    while len(self._mounts) > 1024:
                        del self._mounts[min(self._mounts)]
            elif role == "odom":
                self._ingest_odom(payload, now, received)
            if role in ("body_mount", "odom"):
                self._retire_changed_target_captures()

        if role in ("body_mount", "odom"):
            self._refresh_paired_surface()
        elif role == "objects":
            self._refresh_target_geometry()

    def _capture_pose_at(self, ns):
        return odom_mod.capture_pose_at(self._obstacle_poses, self._velocity_timeline, ns)

    def _record_absolute_pose(self, sample, now):
        history = self._obstacle_poses
        if sample is None or not 0 <= now - sample[1].stamp_ms <= self._odom_max_age_ms:
            return False
        ns, pose = sample
        if pose.frame in self._retired_pose_frames:
            return False
        if history and pose.frame != history[-1][1].frame:
            self._retired_pose_frames.append(history[-1][1].frame)
            self._pose_segment_start_ns = ns
            history.clear()
            self._motion_revision += 1
        if history and ns <= history[-1][0]:
            if ns < history[-1][0] and not (camera_mod.source_capture_clock(self._depth_vendor)
                                               or (self._odom_interface.get("timing") or {}).get("stamp_source") == "robot"):
                return False
            if ns < history[0][0]:
                return False
            for index, old in enumerate(history):
                if old[0] == ns:
                    if old != sample:
                        self._motion_revision += 1
                        self._pose_segment_start_ns = max(self._pose_segment_start_ns, ns + 1)
                        history.clear()
                    return False
                if old[0] > ns:
                    rows = list(history)
                    rows.insert(index, sample)
                    history.clear()
                    history.extend(rows)
                    self._motion_revision += 1
                    return False
        history.append(sample)
        cutoff = ns - (MAP_AGE_MS + self._config.depth_age_limit_ms) * 10**6
        while len(history) > 1 and history[1][0] < cutoff:
            history.popleft()
        return True

    def _ingest_odom(self, payload, now, received):
        # One input message may supply both an absolute anchor and the
        # velocity needed to reach it. Compare the two complete registrations
        # under the observation lock, including when the knot arrives later.
        old_history = tuple(self._obstacle_poses)
        old_timeline, revision = self._velocity_timeline, self._motion_revision
        self._apply_odom(payload, now, received)
        history, timeline = self._obstacle_poses, self._velocity_timeline
        if revision != self._motion_revision or not self._registration_times:
            return
        same_fixes = old_history == tuple(history)
        if same_fixes and old_timeline is timeline:
            return

        # A chronological velocity append leaves its retained overlap intact.
        # Absolute anchors in either newly covered or evicted time can still
        # change the frame of an exposure inside that overlap.
        stable_lo, stable_hi = 1, 0
        if same_fixes and old_timeline is not None and timeline is not None:
            old_lo, old_hi = old_timeline.rows[0][1] * 10**6, old_timeline.rows[-1][1] * 10**6
            new_lo, new_hi = timeline.rows[0][1] * 10**6, timeline.rows[-1][1] * 10**6
            if all((old_lo <= t <= old_hi) == (new_lo <= t <= new_hi) for t, _ in history):
                stable_lo, stable_hi = max(old_lo, new_lo), min(old_hi, new_hi)

        for seen, stamp, measured in reversed(self._registration_times):
            if now - seen > MAP_AGE_MS:
                continue
            if measured:
                if stable_lo <= stamp <= stable_hi:
                    continue
                before = odom_mod.capture_pose_at(old_history, old_timeline, stamp)
                after = odom_mod.capture_pose_at(history, timeline, stamp)
            elif not same_fixes:
                before = odom_mod.obstacle_pose_at(old_history, stamp)
                after = odom_mod.obstacle_pose_at(history, stamp)
            else:
                continue
            if before != after:
                self._motion_revision += 1
                break

    def _apply_odom(self, payload, now, received):
        timing = self._odom_interface.get("timing") or {}
        vendor = payload.get("vendor")
        vendor = vendor if isinstance(vendor, dict) else {}
        packet_basis = vendor.get("stamp_source", timing.get("stamp_source"))
        timeline = self._velocity_timeline
        epoch = (vendor.get("clock_epoch"), vendor.get("source_generation"))
        if epoch == (None, None) and timeline is not None:
            epoch = timeline.epoch
        if packet_basis == "robot":
            # The optional SLAM pose carries separate source/segment identifiers.
            if epoch in self._retired_speed_epochs:
                return
            if timeline is not None and epoch != timeline.epoch:
                self._pose_segment_start_ns = received * 10**6
                self._retired_speed_epochs.append(timeline.epoch)
                self._reset_velocity_timeline()
                self._obstacle_poses.clear()
                self._motion_pose = self._pose_feedback = None
                timeline = None
        sample = odom_mod.measured_obstacle_pose(payload, self._depth_vendor)
        if payload.get("valid") is False or (sample is None and payload.get("pose") is not None and self._obstacle_poses):
            self._pose_segment_start_ns = now * 10**6
            self._obstacle_poses.clear()
            self._motion_pose = self._pose_feedback = None
            self._motion_revision += 1
        self._record_absolute_pose(sample, now)
        if timing.get("stamp_source") == "robot":
            source = payload.get("stamp_ms")
            if "sample_timestamps_ms" in vendor:
                dates = vendor["sample_timestamps_ms"]
                source = dates.get("speed") if isinstance(dates, dict) else None
            axes = {axis: odom_mod.axis_of(payload, axis) if payload.get("valid") is not False else None
                    for axis in ("vx", "vy", "wz")}
            if sample and (self._motion_pose is None or
                           self._obstacle_poses and self._obstacle_poses[-1] == sample):
                previous = self._motion_pose
                if previous != sample[1]:
                    feedback = sample[1].feedback_since(previous, policy_mod.ODOM_GAP_MS) if previous else None
                    self._pose_feedback = (previous.stamp_ms, feedback) if feedback else None
                    self._motion_pose = sample[1]
            if packet_basis != "robot" or type(source) is not int or not 0 < source <= received:
                self._reset_velocity_timeline()
                self._odom = axes
                self._odom_ms = 0
                return
            if now - source > self._odom_max_age_ms:
                if self._odom is None:
                    self._odom_ms = source
                return
            # A pose-only source can supply a finite pose delta under its own
            # clock. It does not create an instantaneous speed knot.
            if timeline is None and not any(v is not None for v in axes.values()):
                self._odom, self._odom_source_ms, self._odom_ms = axes, source, source
                self._odom_received_ms, self._odom_stamp_verified = received, True
                return
            if timeline is None:
                timeline = odom_mod.VelocityTimeline(epoch=epoch)
            row = received, source, odom_mod.planar_feedback(axes)
            updated = timeline.insert(row, gap_ms=self._config.max_feedback_gap_ms, bias=self._lateral_pose_bias,
                                      retain_ms=MAP_AGE_MS + self._config.depth_age_limit_ms)
            if updated is timeline:
                if source == self._odom_source_ms and timeline.rows[-1][2] is None:
                    # A conflicting repeat cannot restore an unobserved component
                    # or renew the receipt of this speed sample.
                    self._odom = {axis: value if value == self._odom.get(axis) else None for axis, value in axes.items()}
                return
            if self._obstacle_poses:
                boundary = updated.rows[0][1] * 10**6
                anchor = next((stamp for stamp, _ in reversed(self._obstacle_poses) if stamp < boundary), None)
                if anchor is not None and (updated.anchor_reference is None or updated.anchor_reference.stamp_ns != anchor):
                    updated = replace(updated, anchor_reference=timeline.at_ns(anchor))
            self._velocity_timeline = updated
            self._motion_revision += updated.revision - timeline.revision
            self._velocity_history.clear()
            self._velocity_history.extend(updated.rows[-self._velocity_history.maxlen:])
            receipt, latest, twist = updated.rows[-1]
            if source == latest:
                self._odom = axes if updated.rows[-1] == row or twist is not None else dict.fromkeys(axes)
            self._odom_received_ms, self._odom_source_ms, self._odom_ms = receipt, latest, latest
            self._odom_stamp_verified = True
            return
        if self._velocity_timeline is not None:
            self._reset_velocity_timeline()
        self._ingest_receipt_odom(payload, sample, received, packet_basis)

    def _ingest_receipt_odom(self, payload, sample, now, packet_basis):
        vendor = payload.get("vendor")
        vendor = vendor if isinstance(vendor, dict) else {}
        stamp = payload.get("stamp_ms")
        source = stamp
        if packet_basis == "received" and "sample_timestamps_ms" in vendor:
            dates = vendor["sample_timestamps_ms"]
            source = dates.get("speed") if isinstance(dates, dict) else None
        source = (int(source) if type(source) in (int, float) and math.isfinite(source) and source > 0 else None)
        axes = {axis: odom_mod.axis_of(payload, axis) if payload.get("valid") is not False else None
                for axis in ("vx", "vy", "wz")}
        previous_source = self._odom_source_ms
        # A stamped body fix keeps its measurement time and coordinate frame
        # when DWA falls back from capture pairing to ordinary motion feedback.
        if sample is not None and source is not None:
            pose = sample[1]
        else:
            pose = odom_mod.planar_pose(payload, source)
        if (pose is not None or payload.get("valid") is False or (previous_source is not None
                and (source is None or source < previous_source))):
            self._lateral_depth_reference = None
            self._lateral_pose_bias = 0.
        previous = self._motion_pose
        if pose is None or pose != previous:
            feedback = (pose.feedback_since(previous, policy_mod.ODOM_GAP_MS)
                        if previous is not None and pose is not None else None)
            self._pose_feedback = (previous.stamp_ms, feedback) if feedback is not None else None
            if (pose is None or previous is None or pose.frame != previous.frame
                    or pose.stamp_ms > previous.stamp_ms):
                self._motion_pose = pose
        if source is not None and previous_source is not None:
            if source < previous_source:
                return
            if source == previous_source:
                if odom_mod.planar_axes(axes) == odom_mod.planar_axes(self._odom):
                    return
                # Conflicting component readings cannot certify stationary speed.
                axes = dict.fromkeys(axes)
                now = self._odom_received_ms
        self._odom, self._odom_source_ms, self._odom_received_ms = axes, source, now
        # Pose-only streams keep their absolute pose reference. Once
        # a stream supplies velocity, keep one continuous history and
        # fill individual missing axes from fresh pose deltas.
        if self._velocity_history or any(axis is not None for axis in odom_mod.planar_axes(self._odom)):
            feedback_odom = self._odom
            if self._fresh_motion_pose(now) is not None and self._pose_feedback is not None:
                feedback_odom = {**self._odom, "pose_feedback": self._pose_feedback[1]}
            self._velocity_history.append((now, self._odom_source_ms,
                                           odom_mod.planar_feedback(feedback_odom)))
        samples = self._received_speed_samples
        speed_ms = source if packet_basis == "received" else None
        twist = odom_mod.planar_feedback(axes)
        if packet_basis == "received":
            self._odom["speed_observation_ms"] = speed_ms if type(speed_ms) is int and 0 < speed_ms <= now else 0
            self._odom["component_speed_ms"] = speed_ms
            self._odom["received_speed_ms"] = speed_ms if type(speed_ms) is int and twist is not None else None
        if type(speed_ms) is not int or not 0 < speed_ms <= now or twist is None:
            samples.clear()
        elif not samples or speed_ms > samples[-1][1]:
            samples.append((now, speed_ms, twist))
        elif speed_ms != samples[-1][1] or twist != samples[-1][2]:
            samples.clear()
        if len(samples) == 2 and samples[0][0] < samples[1][1]:
            # The second update originated after Navi saw the first.
            self._odom["received_speed_pair"] = tuple(samples)
        self._odom_stamp_verified = False
        self._odom_ms = (source or 0) if self._odom_interface else now

    def _reset_velocity_timeline(self):
        if self._velocity_timeline is not None:
            self._motion_revision += 1
        self._velocity_timeline = None
        self._velocity_history.clear()
        self._odom_stamp_verified = False

    def _surface_pose(self, geometry, source, received_ms):
        """Called under the observation lock. Receipt-time poses cannot corroborate weak pixels."""
        if geometry is None or not source:
            return geometry, None
        mount = self._mounts.get(source)
        if mount is not None:
            geometry = replace(geometry.mounted(mount[0]), free_space_validated=mount[1])
            if not mount[1]:
                return geometry, None
        elif self._binding.get("body_mount") or geometry is not self._config.scan_geometry:
            return geometry, None
        if (not camera_mod.source_capture_clock(self._depth_vendor) or source // 10**6 > received_ms
                or self._depth_vendor.get("timestamp_source") == "driver_receive"
                or (not self._compensation_enabled() and received_ms - source // 10**6 > self._config.depth_age_limit_ms)):
            return geometry, None
        return geometry, self._capture_pose_at(source)

    def _refresh_target_geometry(self):
        # Revoke changed capture geometry even after a newer detector clears the live pair.
        with self._obs_lock:
            self._retire_changed_target_captures()
            pair = self._target_observation
            if pair is None:
                if not self._target_mount_required or not self._pair_clock_mapped or not self._pending_detections:
                    return
                sample = self._depth_history.newest_between(self._pair_source,
                    min(self._pending_detections), self._detector_high_ns)
                if sample is None:
                    return
            elif pair.capture_ms is None:
                return
            else:
                sample = pair.depth
            ns = sample["source_stamp_ns"]
            if self._depth_history.match(self._pair_source, ns, max_delta_ns=0) is not sample:
                if pair is not None and pair.revision in self._superseded_pair_revisions:
                    self._target_observation = None
                return
            pose = self._capture_pose_at(ns)
            mount = self._mounts.get(ns) if sample.get("body_mount_required") else None
            matrix, validated = mount if mount is not None else (None, None)
            latest = ns == self._depth_source_ns
            ground = self._depth_ground if latest else sample.get("ground")
            geometry_changed = (not np.array_equal(matrix, sample.get("body_from_optical"))
                                or validated != sample.get("mount_accuracy_validated"))
            if (not geometry_changed and sample.get("obstacle_capture_pose") == pose
                    and (not latest or local_path.array_revision(ground) == local_path.array_revision(sample.get("ground")))):
                if pair is None:
                    self._join_target(self._detector_high_ns, int(time.time() * 1000))
                elif pair.registrations and pair.revision in self._superseded_pair_revisions:
                    self._join_target(self._detector_high_ns, int(time.time() * 1000), pair, rebuild=True)
                return
            revision = self._motion_revision
            horizontal, vertical = self._config.depth_intrinsics, self._depth_vertical
            geometry, surface_pose = self._surface_pose(self._config.scan_geometry or self._config.local_geometry,
                                                       ns, sample["frame_id"])
        # A late historical mount changes which pixels were floor. Fit only this
        # exposure, outside the observation lock, without a future temporal vote.
        if not latest and geometry_changed and horizontal is not None and vertical is not None:
            evidence = depth_mod.classify_surface(sample["map"], horizontal, vertical, geometry=geometry,
                                                  pose=surface_pose, source_stamp_ns=ns)
            ground = evidence.ground if evidence.ground.any() else None
        updated = dict(sample, obstacle_capture_pose=pose, body_from_optical=matrix,
                       mount_accuracy_validated=validated, ground=ground)
        with self._obs_lock:
            if revision != self._motion_revision or self._target_observation is not pair or self._target_capture_changed(
                    _TargetCaptureDependency.from_sample(updated)):
                return
            replacement = self._depth_history.revise(sample, updated)
            if replacement is not None:
                # Keep revocation visible to outstanding proofs even after a
                # newer detector replaces the pair. Tokens own no image data.
                if pair is None:
                    self._join_target(self._detector_high_ns, int(time.time() * 1000))
                elif pair.registrations:
                    self._superseded_pair_revisions.add(pair.revision)
                    self._join_target(self._detector_high_ns, int(time.time() * 1000),
                                      replace(pair, depth=replacement), rebuild=True)
                else:
                    self._superseded_pair_revisions.add(pair.revision)
                    self._install_target_pair(replace(pair, depth=replacement))

    def _refresh_paired_surface(self):
        self._refresh_obstacle_surface()
        self._refresh_target_geometry()

    def _refresh_obstacle_surface(self):
        # A mount or the second bracketing odometry sample can arrive after Z.
        # Replace this exposure's projection atomically without advancing its age.
        with self._obs_lock:
            before = self._depth_projection
            if before is None or before.evidence is None or self._depth_source_ns is None:
                return
            stamp = self._depth_source_ns
            revision, mount = self._motion_revision, self._mounts.get(stamp)
            geometry, pose = self._surface_pose(self._config.scan_geometry or self._config.local_geometry,
                                                stamp, self._depth_ms)
            transform = depth_mod.capture_transform_for(geometry, pose, stamp)
            horizontal, vertical = self._config.depth_intrinsics, self._depth_vertical
            if (revision == self._surface_motion_revision and before.evidence.calibration == depth_mod.surface_calibration(horizontal, vertical, geometry)
                    and np.array_equal(transform, before.evidence.capture_transform)
                    and (pose is None or pose.frame == before.evidence.pose_frame)):
                self._classified_pose, self._surface_mount = pose, mount
                return
            if horizontal is None or vertical is None:
                return
            previous = self._surface_previous if revision == self._surface_motion_revision else None
        evidence = depth_mod.classify_surface(before.frame, horizontal, vertical,
                                              geometry=geometry, pose=pose, previous=previous,
                                              source_stamp_ns=stamp)
        ground = evidence.ground if evidence.ground.any() else None
        projection = local_path.DepthProjection.received(before.frame, ground, evidence)
        self._prepare_sweep_planes(projection, geometry)
        with self._obs_lock:
            _, current_pose = self._surface_pose(self._config.scan_geometry or self._config.local_geometry,
                                                 stamp, self._depth_ms)
            if (self._depth_projection is before and revision == self._motion_revision and current_pose == pose
                    and self._mounts.get(stamp) is mount):
                self._depth_projection, self._depth_ground = projection, projection.ground
                self._surface_previous, self._surface_motion_revision = previous, revision
                self._classified_pose, self._surface_mount = pose, mount
                self._retire_changed_target_captures()

    def _on_image(self, message):
        """The raw camera frame, kept compressed until something draws it."""
        with self._obs_lock:
            self._image_jpeg = bytes(message.data)
            self._image_ms = int(time.time() * 1000)

    def _observe_lateral_pose_bias(self, frame, source, received_ms):
        config = self._config
        geometry = config.local_geometry
        if (self._state.target or self._wire_moving or self._motion_pose is not None or not source
                or config.local_controller != "dwa" or not config.use_lateral or config.scan_geometry is not None
                or geometry is None or geometry.horizontal is None or geometry.vertical is None):
            self._lateral_depth_reference = None
            return
        reference = self._lateral_depth_reference
        if reference is None or not 0 < received_ms - reference[0] <= 900 or source <= reference[1]:
            self._lateral_depth_reference = received_ms, source, frame
            return
        before_ms, _, before = reference
        elapsed = (received_ms - before_ms) / 1000
        if elapsed < .5:
            return
        self._lateral_depth_reference = received_ms, source, frame
        samples = [(stamp, identity, motion) for stamp, identity, motion in self._velocity_history
                   if before_ms <= stamp <= received_ms]
        gap = config.max_feedback_gap_ms
        if (len(samples) < 3 or samples[0][0] - before_ms > gap or received_ms - samples[-1][0] > gap
                or any(identity is None or motion is None for _, identity, motion in samples)
                or any(not (0 < b[1] - a[1] <= gap and 0 < b[0] - a[0] <= gap)
                       for a, b in zip(samples, samples[1:]))):
            return
        if any(abs(vx) > .01 or abs(wz) > .01 or abs(vy) > policy_mod.STILL_LINEAR
               for _, _, (vx, vy, wz) in samples):
            return
        speeds = [motion[1] for _, _, motion in samples]
        reported = median(speeds)
        if abs(reported) < .015 or max(speeds) - min(speeds) > .01:
            return
        fx, cx, _, cy = local_path.intrinsics_for(geometry, *frame.shape)
        displacement = depth_mod.opening_lateral_shift(before, frame, fx, cx, cy)
        if displacement is not None:
            bias = reported - displacement / elapsed
            self._lateral_pose_bias = bias if .015 <= abs(bias) <= policy_mod.STILL_LINEAR else 0.

    def _set_depth_map(self, depth, *, capture_ms=None, source_stamp_ns=None, source_frame=None,
                       received_ms=None, epoch=None, generation=None, encoded=False):
        source = source_stamp_ns if type(source_stamp_ns) is int and source_stamp_ns > 0 else (
            capture_ms * 10**6 if type(capture_ms) is int and capture_ms > 0 else None)
        with self._obs_lock:
            received_ms = int(time.time() * 1000) if received_ms is None else received_ms
            if epoch is None:
                epoch = self._input_epoch
            if (epoch != self._input_epoch or (generation is not None and generation != self._pair_generation)
                    or not self._accept_source("depth", source, received_ms)):
                return
            source_generation = self._pair_generation
            owner = (epoch, source_generation, source)
            if source:
                if (owner in self._depth_inflight or source == self._depth_source_ns or
                        self._depth_history.match(self._pair_source, source, max_delta_ns=0) is not None):
                    return
                self._depth_inflight.add(owner)
            before = self._depth_projection
            self._pair_input_diagnostics.append(dict(role="depth", source_key=self._pair_source,
                                                      source_stamp_ns=source, receipt_ms=received_ms))
        try:
            if encoded:
                try:
                    depth = depth_mod.decode(bytes(depth))
                except depth_mod.DepthError as error:
                    with self._lock:
                        self._last_error = f"深度图解码失败：{error}"
                    return
            self._install_depth_map(depth, before, source, source_frame, received_ms, epoch, source_generation)
        finally:
            if source:
                with self._obs_lock:
                    self._depth_inflight.discard(owner)

    def _install_depth_map(self, depth, before, source, source_frame, received_ms, epoch, source_generation):
        config = self._config
        horizontal, vertical = config.depth_intrinsics, self._depth_vertical
        depth = timing_mod.freeze(depth)
        while True:
            with self._obs_lock:
                revision, mount = self._motion_revision, self._mounts.get(source)
                old = source and self._depth_high_ns and source <= self._depth_high_ns
                previous = (before.evidence if before is not None and not old
                            and self._surface_motion_revision == revision else None)
                if source and (source == self._depth_source_ns or self._depth_history.match(
                        self._pair_source, source, max_delta_ns=0) is not None):
                    return
                geometry, pose = self._surface_pose(config.scan_geometry or config.local_geometry, source, received_ms)
            evidence = None
            if horizontal is not None and vertical is not None:
                evidence = depth_mod.classify_surface(depth, horizontal, vertical, geometry=geometry,
                                                      previous=previous, pose=pose, source_stamp_ns=source)
            ground = evidence.ground if evidence is not None and evidence.ground.any() else None
            bands = depth_mod.nearest_by_band(depth)
            projection = local_path.DepthProjection.received(depth, ground, evidence)
            self._prepare_sweep_planes(projection, geometry)
            flanks = passing = visible = (False, False)
            if (config.local_controller == "dwa" and not config.use_obstacle_history
                    and geometry is not None and geometry.camera_approx and not self._binding.get("body_mount")):
                flanks, passing, visible = local_path.front_flank_observations(
                    projection, geometry, policy_mod._keepout_m(config))
            with self._obs_lock:
                expected_frame = self._depth_vendor.get("frame_id")
                if expected_frame and source_frame and source_frame != expected_frame:
                    return
                if (epoch != self._input_epoch or source_generation != self._pair_generation
                        or (source and source == self._depth_source_ns)):
                    return
                _, current_pose = self._surface_pose(config.scan_geometry or config.local_geometry, source, received_ms)
                if (current_pose != pose or revision != self._motion_revision or self._mounts.get(source) is not mount):
                    continue
                self._expire_target_inputs(int(time.time() * 1000))
                self._historical_depth(source, source_frame, received_ms, projection)
                if source and self._depth_high_ns and source <= self._depth_high_ns:
                    return
                if (not source or not self._depth_source_ns) and self._depth_projection is not before and received_ms < self._depth_ms:
                    return  # With no comparable exposure identifiers, order concurrent callbacks by ingress.
                self._observe_lateral_pose_bias(projection.frame, source, received_ms)
                self._depth_map = projection.frame
                self._depth_ground = projection.ground
                self._surface_previous, self._surface_motion_revision = previous, revision
                self._classified_pose, self._surface_mount = pose, mount
                self._depth_projection = projection
                observed = source // 10**6 if source and camera_mod.source_capture_clock(self._depth_vendor) else received_ms
                self._depth_front_flank_ms = tuple(observed if hit else stamp
                                                   for hit, stamp in zip(flanks, self._depth_front_flank_ms))
                self._depth_passing_flanks = tuple((observed if near else stamp, seen)
                                                   for near, seen, (stamp, _) in
                                                   zip(passing, visible, self._depth_passing_flanks))
                self._depth_bands = bands
                self._depth_ms = received_ms
                while self._registration_times and received_ms - self._registration_times[0][0] > MAP_AGE_MS:
                    self._registration_times.popleft()
                mapped = bool(source and camera_mod.source_capture_clock(self._depth_vendor))
                self._registration_times.append((received_ms, source if mapped else received_ms * 10**6, mapped))
                if not mapped and source and self._depth_vendor.get("timestamp_source") == "driver_receive":
                    self._registration_times.append((received_ms, source, True))
                self._depth_coordinate_frame = source_frame or None
                self._depth_source_ns = source or None
                if source:
                    self._depth_high_ns = source
            break
        if evidence is not None and source:
            self._refresh_paired_surface()

    def _on_depth_map(self, message, *, epoch=None):
        data = getattr(message, "data", None)
        if data is None or not len(data):
            return
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        sec, nano = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
        ns = sec * 10**9 + nano if type(sec) is int and sec >= 0 and type(nano) is int and 0 <= nano < 10**9 else None
        self._set_depth_map(data, source_stamp_ns=ns, source_frame=getattr(header, "frame_id", None),
                            epoch=epoch, encoded=True)

    def _open_publisher(self):
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        node = Node(f"navi_{abs(hash(self._topic)) % 100000}")
        self._publisher = node.create_publisher(String, self._topic, 10)
        if self._view_hz > 0:
            self._view_publisher = node.create_publisher(
                CompressedImage, self._view_topic, 2)
            self._view_queue = queue.Queue(maxsize=1)
            self._view_stop = threading.Event()
            self._view_thread = threading.Thread(
                target=self._view_worker, daemon=True, name="navi_view")
            self._view_thread.start()
        # Sensor callbacks can refresh snapshots while the planner runs.
        self._timer = node.create_timer(1.0 / max(self._rate_hz, 0.1), self._tick,
                                        callback_group=MutuallyExclusiveCallbackGroup())
        self._executor.add_node(node)
        with self._lock:
            self._node = node

    # ── the loop ─────────────────────────────────────────────────────────────

    def _fresh_motion_pose(self, now):
        pose = self._motion_pose
        max_age = min(self._config.max_obs_age_ms, self._odom_max_age_ms)
        if pose is not None and 0 <= now - pose.stamp_ms <= max_age:
            return pose
        return None

    def observation(self, *, with_capture_timing=False):
        """The three inputs, with anything stale replaced by None.

        Staleness is checked here rather than in the policy so that "too old"
        and "never arrived" are the same thing to the decision — both mean the
        card cannot see, and both must stop the robot.
        """
        return self._observation_snapshot(with_capture_timing=with_capture_timing)[:3]

    def _obstacle_observation_ms(self):
        if self._depth_source_ns and camera_mod.source_capture_clock(self._depth_vendor):
            return self._depth_source_ns // 10**6
        return self._depth_ms

    def _compensation_enabled(self):
        return self._config.state_evidence_schema == STATE_EVIDENCE_SCHEMA

    def _compensated_capture(self, ns, receipt, now, *, ground=None):
        """Build a bounded registration candidate under the observation lock."""
        vendor = self._depth_vendor
        if (not self._compensation_enabled() or not ns or not receipt
                or not camera_mod.source_capture_clock(vendor) or vendor.get("timestamp_source") == "driver_receive"
                or ns < self._pose_segment_start_ns or ns // 10**6 > receipt
                or not 0 <= now - receipt < self._config.depth_age_limit_ms):
            return None
        if self._pair_source is not None and self._depth_history.match(self._pair_source, ns, max_delta_ns=0) is None:
            return None
        mount = self._mounts.get(ns)
        if ((self._binding.get("body_mount") or self._target_mount_required)
                and (mount is None or not mount[1])):
            return None
        odom_receipt = self._odom_received_ms
        feedback_age = min(self._config.max_feedback_gap_ms, self._odom_max_age_ms)
        if not odom_receipt or not 0 <= now - odom_receipt < feedback_age:
            return None
        history, timeline = self._obstacle_poses, self._velocity_timeline
        reference_ns = max(history[-1][0] if history else 0,
                           timeline.rows[-1][1] * 10**6 if timeline and timeline.rows else 0)
        reference_ms = reference_ns // 10**6
        deadline = min(receipt + self._config.depth_age_limit_ms, odom_receipt + feedback_age,
                       reference_ms + feedback_age)
        if ns > reference_ns or not reference_ms <= now < deadline:
            return None
        poses = odom_mod.capture_registration(history, timeline, ns, reference_ns)
        if poses is None:
            return None
        capture, reference, shift_error, turn_error = poses
        source = self._pair_source or (self._input_epoch, self._binding.get("depth_map"),
                                       vendor.get("frame_id"))
        calibration = depth_mod.surface_calibration(self._config.depth_intrinsics, self._depth_vertical,
                                                    self._config.scan_geometry or self._config.local_geometry)
        key = (self._pair_generation, source, ns, receipt, self._motion_revision, capture, calibration, shift_error, turn_error,
               local_path.array_revision(mount[0]) if mount else None,
               mount[1] if mount else None, local_path.array_revision(ground))
        saved = self._compensation_revisions.get(ns)
        if saved is None or saved[0] != key:
            self._next_compensation_revision += 1
            saved = key, self._next_compensation_revision
            self._compensation_revisions[ns] = saved
            if len(self._compensation_revisions) > 1024:
                del self._compensation_revisions[min(self._compensation_revisions)]
        return timing_mod.CompensatedObservation(ns // 10**6, reference_ms, int(deadline),
                                                  source, saved[1], capture, reference, shift_error, turn_error)

    def _compensated_pair(self, pair, now):
        if (not self._pair_compensation_mapped or pair.capture_ms is None
                or pair.detector_receipt_ms is None or pair.depth.get("capture_invalid")):
            return None
        depth = pair.depth
        ns = depth["source_stamp_ns"]
        detector_ns = pair.detections.get("source_stamp_ns")
        # A different optical exposure needs a registered detector-to-depth crop.
        if detector_ns != ns and (not pair.registrations or not any(pair.sample_crops)):
            return None
        candidate = self._compensated_capture(ns, depth["frame_id"], now, ground=depth.get("ground"))
        if candidate is None or candidate.capture_pose != depth.get("obstacle_capture_pose"):
            return None
        detector_shift = detector_turn = 0.
        for stamp, _, _, validated in pair.registrations:
            if validated is False or stamp < self._pose_segment_start_ns:
                return None
            registered = odom_mod.capture_registration(self._obstacle_poses, self._velocity_timeline,
                                                        stamp, candidate.reference_pose.stamp_ns)
            if registered is None:
                return None
            if stamp != ns:
                detector_shift = max(detector_shift, registered[2])
                detector_turn = max(detector_turn, registered[3])
        detector_receipt = pair.detector_receipt_ms
        if pair.confirmed_by is not None and pair.registrations:
            confirmed_ns = pair.confirmed_by.get("source_stamp_ns")
            live = self._pending_detections.get(confirmed_ns)
            if live is None or live[0] is not pair.confirmed_by or pair.registrations[-1][0] != confirmed_ns:
                return None
            # A newly acquired, geometrically corroborating detector can
            # establish current target visibility. The native range retains
            # its original first receipt and its independent expiry.
            detector_receipt = live[1]
        deadline = min(candidate.deadline_ms, detector_receipt + self._config.max_obs_age_ms)
        if not detector_receipt <= now < deadline:
            return None
        if detector_shift or detector_turn:
            # Native pixels and the independently registered detector crop
            # each contribute to the point's spatial uncertainty.
            key = (pair.revision, candidate.revision, detector_shift, detector_turn)
            saved = self._pair_compensation_revision
            if saved is None or saved[0] != key:
                self._next_compensation_revision += 1
                saved = self._pair_compensation_revision = key, self._next_compensation_revision
            candidate = replace(candidate, revision=saved[1], shift_error=candidate.shift_error + detector_shift,
                                turn_error=candidate.turn_error + detector_turn)
        return pair.with_compensation(replace(candidate, capture_ms=pair.capture_ms, deadline_ms=deadline))

    def _observation_snapshot(self, *, with_capture_timing):
        max_age = self._config.max_obs_age_ms
        depth_age = self._config.depth_age_limit_ms
        with self._obs_lock:
            now = int(time.time() * 1000)
            self._expire_target_inputs(now)
            objects_ms = self._objects_ms
            objects = self._objects if now - objects_ms <= max_age else None
            observation = self._obstacle_observation_ms()
            candidate = (self._compensated_capture(self._depth_source_ns, self._depth_ms, now,
                                                   ground=self._depth_ground)
                         if with_capture_timing and self._depth_map is not None else None)
            fresh_depth = candidate is not None or 0 <= now - observation <= depth_age
            depth = ({"map": self._depth_map, "bands": dict(self._depth_bands),
                      "frame_id": self._depth_ms} if fresh_depth else None)
            if (depth is not None and self._depth_projection is not None
                    and self._depth_projection.evidence is not None and self._depth_source_ns is not None):
                _, pose = self._surface_pose(self._config.scan_geometry or self._config.local_geometry,
                                             self._depth_source_ns, self._depth_ms)
                if (self._motion_revision != self._surface_motion_revision or self._classified_pose != pose
                        or self._surface_mount is not self._mounts.get(self._depth_source_ns)):
                    # Classification runs without this lock. The old floor,
                    # projection and target crop cannot accompany a new pose.
                    depth = None
            if depth is not None and candidate is not None:
                depth["compensation"] = candidate
            if depth is not None and self._depth_map is not None:
                depth["receipt_timed"] = True
                if self._depth_source_ns and camera_mod.source_capture_clock(self._depth_vendor):
                    depth["capture_ms"] = self._depth_source_ns // 10**6
                    depth["receipt_timed"] = False
                if self._motion_revision:
                    depth["motion_revision"] = self._motion_revision
            if depth is not None and self._depth_ground is not None:
                depth["ground"] = self._depth_ground
            if depth is not None:
                if self._depth_projection is not None and self._depth_projection.frame is depth["map"]:
                    depth["grid_projection"] = self._depth_projection
                    if self._depth_projection.evidence is not None:
                        depth["surface_evidence"] = self._depth_projection.evidence
                if any(stamp is not None for stamp in self._depth_front_flank_ms):
                    depth["front_flank_ms"] = self._depth_front_flank_ms
                blind_flanks = tuple(None if seen else stamp for stamp, seen in self._depth_passing_flanks)
                if any(stamp is not None for stamp in blind_flanks):
                    depth["blind_passing_flank_ms"] = blind_flanks
                if with_capture_timing:
                    depth["control_ms"] = now
                    ns = self._depth_source_ns
                    if self._binding.get("body_mount"):
                        depth["body_mount_required"] = True
                    if ns is not None:
                        # The header identifies the paired extrinsics. Timing
                        # and pose registration use the same receipt clock.
                        depth["source_stamp_ns"] = ns
                        mount = self._mounts.get(ns)
                        if mount is not None:
                            depth["body_from_optical"], depth["mount_accuracy_validated"] = mount
                    # This host-clock stamp is the entrance to depth production.
                    # Keep receipt freshness and target tracking on their existing clocks.
                    if (ns is not None and 0 < ns // 10**6 < self._depth_ms
                            and self._depth_vendor.get("timestamp_source") == "driver_receive"):
                        depth["obstacle_driver_ms"] = ns // 10**6
                        depth["obstacle_driver_pose"] = self._capture_pose_at(ns)
                    if ns is not None and camera_mod.source_capture_clock(self._depth_vendor):
                        depth["capture_ms"] = ns // 10**6
                        depth["receipt_timed"] = False
                        pose = self._capture_pose_at(ns)
                    else:
                        pose = odom_mod.obstacle_pose_at(self._obstacle_poses, self._depth_ms * 10**6)
                    if pose is not None:
                        depth["obstacle_capture_pose"] = pose
                if self._superseded_pair_revisions:
                    depth["superseded_target_revisions"] = frozenset(self._superseded_pair_revisions)
                if self._pair_source:
                    depth["source_key"] = self._pair_source
                if self._depth_source_ns is not None:
                    depth["source_stamp_ns"] = self._depth_source_ns
                if self._depth_coordinate_frame:
                    depth["source_frame_id"] = self._depth_coordinate_frame
                pair = self._usable_target_pair()
                if pair is not None and pair.matches(objects):
                    qualified = self._compensated_pair(pair, now) if with_capture_timing else None
                    if qualified is not None:
                        depth["target_observation"] = qualified
                    elif (0 <= now-pair.depth["frame_id"] < min(max_age, depth_age)
                          and pair.observation_ms is not None and 0 <= now-pair.observation_ms < min(max_age, depth_age)):
                        depth["target_observation"] = pair
            odom_age = now - self._odom_ms
            odom = (self._odom
                    if 0 <= odom_age <= self._odom_max_age_ms else None)
            if with_capture_timing and odom is not None:
                pose = self._fresh_motion_pose(now)
                if self._obstacle_poses:
                    odom = {**odom, "absolute_pose_history": tuple(self._obstacle_poses)}
                    measured = self._obstacle_poses[-1][1]
                    if 0 <= now - measured.stamp_ms <= policy_mod.ODOM_GAP_MS:
                        odom = {**odom, "obstacle_pose": measured}
                if pose is not None:
                    since_ms, rates = self._pose_feedback or (pose.stamp_ms, None)
                    if self._velocity_timeline and pose.stamp_ms != self._odom_source_ms:
                        rates = None
                    odom = {**odom, "motion_pose": pose, "pose_feedback": rates,
                            "pose_feedback_since_ms": since_ms, "control_ms": now}
                received_ms = self._odom_received_ms or self._odom_ms
                if 0 <= now - received_ms <= self._config.max_feedback_gap_ms:
                    odom = {**odom, "received_ms": received_ms}
                    if self._odom_source_ms is not None:
                        odom["source_sample_id"] = self._odom_source_ms
                    timeline = self._velocity_timeline
                    if timeline is not None:
                        odom["speed_observation_ms"] = self._odom_source_ms
                        odom["motion_revision"] = self._motion_revision
                        if timeline.rows[-1][2] is not None:
                            odom["velocity_timeline"] = timeline
                    if self._velocity_history and (timeline is None or timeline.rows[-1][2] is not None):
                        odom["velocity_history"] = tuple(self._velocity_history)
                    if self._lateral_pose_bias and pose is None:
                        odom["lateral_pose_bias"] = self._lateral_pose_bias
                if self._odom_stamp_verified and (self._velocity_timeline is not None or odom_age <= policy_mod.ODOM_GAP_MS):
                    odom = {**odom, "stamp_ms": self._odom_ms}
        depth, odom = policy_mod.camera_odometry_inputs(self._config, self._state, depth, odom)
        return objects, depth, odom, objects_ms

    def _forward_check(self, decision, previous_twist, depth, odom, objects_ms, *, renewable=True,
                       target_source=None, input_revision=None):
        """Copy the inputs needed to recheck a command without running the planner."""
        config, state = self._config, self._state
        scan, route = state.active_scan, state.view_detour
        straight_distance = state.dwa_trace.get("straight_handoff")
        straight_handoff = (state.committed_route or state.published_straight_handoff) if straight_distance else None
        angle_controlled = decision.dwa_acceptance is not None and decision.dwa_acceptance.angle_controlled
        guard = decision.dwa_acceptance.motion_guard if decision.dwa_acceptance else None
        probe = guard is not None and guard.probe_region
        retained_detour = (decision.dwa_acceptance is not None and decision.dwa_acceptance.locks_detour
                           and decision.dwa_acceptance.followed_route)
        corner_only = (guard is not None and guard.corner_only
                       or state.camera_arc_selected and state.dwa_trace.get("corner_only"))
        if (not config.local_planning or depth is None or depth.get("map") is None
                or depth.get("capture_invalid") or not decision.values or not any(decision.values)
                or (decision.values[0] <= 0 and decision.dwa_acceptance is None)
                or (decision.distance_m is None and not (probe or angle_controlled or corner_only or retained_detour))
                or (not objects_ms and renewable) or (scan.active and not angle_controlled)
                or (scan.result_frame and not (scan.receipt_only and state.checked_prefix))
                or (not angle_controlled and decision.status != policy_mod.APPROACHING
                    and not (decision.status == policy_mod.AVOIDING and state.avoidance_yaw_override
                             and route is not None))):
            return None
        geometry = (route.geometry if route is not None else config.scan_geometry or config.local_geometry)
        if geometry is None:
            return None
        mount_frame = None
        if state.use_body_mount:
            capture_pose = depth.get("obstacle_capture_pose")
            if capture_pose is None or depth.get("body_from_optical") is None:
                return None
            mount_frame = capture_pose.frame
        elif depth.get("body_mount_required") and state.use_body_mount is not False:
            return None
        acceptance = decision.dwa_acceptance
        motion_guard = acceptance.motion_guard if acceptance is not None else None
        squares = scan.near_squares
        remembered = scan.historical_hits if squares is not None else scan.remembered_hits
        if (not straight_distance and remembered is None and squares is None
                and (scan.obstacles.has_occupied or scan.near_obstacles.has_occupied)):
            if motion_guard is None or scan.obstacles.has_occupied:
                return None
            # Retained near cells can be outside the current finite grid.
            # Distinguish a registered empty projection from missing pose
            # registration; only the former preserves the selected proof.
            pose, reference = motion_guard.pose, scan.pose_registration
            if (reference is not None
                    and reference[0].frame == scan.near_obstacles.frame == ("navi_relative", scan.motion_frame)):
                # An absolute fix registers the selected pose while retained
                # near cells keep their continuous relative frame.
                pose = policy_mod._registered_dwa_pose(pose, (reference[1], reference[0]))
            remembered = scan.near_obstacles.project(pose)
            if remembered is None or remembered.any():
                return None
        memory_ms = scan.control_ms or depth.get("control_ms") or depth["frame_id"]
        if scan.near_hits is not None and scan.near_revision:
            memory_ms = min(memory_ms, scan.near_revision)
        occupied = None
        if (mount_frame is None and scan.receipt_only and scan.views and
                geometry is config.local_geometry and scan.views[-1][0] == depth["frame_id"]
                and scan.matches_route_view(depth)):
            occupied = scan.views[-1][3]
        if straight_distance or probe or (motion_guard is not None and target_source is None):
            renewable = False
        depth_ms = depth_mod.observation_ms(depth)
        if motion_guard is not None and scan.current_frame:
            depth_ms = min(depth_ms, scan.current_frame)
        track = state.tracker.track
        fix = track.measured_point if track is not None else None
        # The first detour creates its anchor just after selecting the route.
        # Bind it only when it describes the very same measured planning goal.
        anchor = state.goal_anchor
        if (motion_guard is not None and motion_guard.goal is not None and motion_guard.target_revision[0] is None
                and motion_guard.association is None and motion_guard.measured_target is not None
                and anchor is not None and anchor.frame is not None and not anchor.target_missing
                and anchor.reference_ms == motion_guard.checked_ms and track is not None
                and track.state == CONFIRMED and track.observed and track.front_fix is not None
                and fix is not None and fix.observation_ms is not None and target_source is not None
                and track.source == target_source and anchor.generation == track.generation == motion_guard.generation
                and anchor.frame == track.frame and tuple(track.front_fix) == (anchor.x, anchor.y)
                and math.dist(anchor.frame.grid_point((anchor.x, anchor.y), geometry), motion_guard.goal) < 1e-9):
            revision = policy_mod.dwa_target_revision(state)
            if revision[1] == motion_guard.target_revision[1]:
                motion_guard = replace(motion_guard, target_revision=revision, deadline_ms=min(
                    motion_guard.deadline_ms, self._visual_deadline(depth, fix.observation_ms, config.depth_age_limit_ms)))
        direct_association = None
        if (motion_guard is None and config.local_controller == "dwa"
                and (target_source is not None or state.camera_arc_selected)
                and (anchor is None or state.camera_arc_selected)
                and track is not None and track.observed and track.navigation_range_known
                and track.source == target_source):
            stamp = depth.get("control_ms") or depth["frame_id"]
            pose = policy_mod.target_body_pose(stamp, odom, odom_mod.planar_feedback(odom),
                                               depth.get("obstacle_capture_pose"))
            direct_association = track.snapshot(stamp), pose
        passage = None
        if state.camera_arc_selected and state.view_detour is not None and occupied is not None:
            capture = depth.get("capture_ms") or depth_ms
            previous_passage = state.published_camera_passage
            if (previous_passage is not None and previous_passage.corridor_corner
                    and state.dwa_trace.get("retained_route")):
                passage = previous_passage.advance(config, state.view_detour, occupied, capture,
                                                   corner_only=bool(state.dwa_trace.get("corner_only")))
            else:
                passage = policy_mod.CameraPassage(state.view_detour, occupied, capture,
                                                    track.generation if track else None, state.view_detour.corridor_corner)
        evidence = None
        if motion_guard is not None and motion_guard.check.accepted:
            stamp, capture = policy_mod.dwa_depth_origin(depth, depth_ms)
            capture_pose = policy_mod.dwa_grid_pose(scan, geometry, stamp, odom, capture=capture)
            try:
                view = policy_mod.dwa_registration(capture_pose, motion_guard.pose, stamp, motion_guard.checked_ms,
                           geometry, (motion_guard.measured, motion_guard.previous, motion_guard.trace.command),
                           reference=policy_mod.dwa_pose_reference(scan, odom))
                boundary = None
                points = motion_guard.finite_points or motion_guard.recovery_points
                if points:
                    available = dwa.remaining_route_length(points) - motion_guard.route_error
                    boundary = motion.TravelBudget(available)
                evidence = self._sweep_evidence(motion_guard, decision.values, depth, geometry, view, boundary)
            except policy_mod.DwaFrameMismatch:
                pass
        metric_ms = fix.observation_ms if objects_ms and fix and not probe else objects_ms
        max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or config.max_obs_age_ms
        range_end = self._visual_deadline(depth, metric_ms, min(max_age, config.max_obs_age_ms)) if metric_ms and direct_association else None
        check = _ForwardCheck(geometry, depth["frame_id"], depth.get("source_stamp_ns"),
                             metric_ms, straight_distance or decision.distance_m,
                             previous_twist, mount_frame,
                             (odom or {}).get("source_sample_id"), (odom or {}).get("speed_observation_ms", (odom or {}).get("received_ms")),
                             remembered, memory_ms, occupied, squares,
                             decision.dwa_acceptance.guard_horizon_s if decision.dwa_acceptance else 0.,
                             renewable, scan.control_ms or depth.get("control_ms") or depth["frame_id"],
                             motion_guard, state.target, target_source,
                             motion_guard.front_required if motion_guard else False, objects_ms,
                             input_revision, (motion_guard.memory_revision if motion_guard else
                                              policy_mod.dwa_memory_revision(scan, scan.control_ms or depth["frame_id"])),
                             motion_guard.target_revision if motion_guard else None,
                             depth_ms, motion_guard, fix.observation_ms if fix and fix.capture_ms is not None else None,
                             (objects_ms, input_revision[2]) if (
                                 fix is not None and input_revision and motion_guard is not None
                                 and motion_guard.association is not None and target_source is not None
                                 and target_source == motion_guard.association.source) else None,
                             direct_association, camera_passage=passage, target_source_ms=fix.capture_ms if fix else None,
                             straight_handoff=straight_handoff, straight_forward=straight_distance is not None, source_key=depth.get("source_key"),
                             range_revision=fix.revision if fix is not None else None, sweep_evidence=evidence,
                             range_pair=depth.get("target_observation"),
                             prior_range_deadline_ms=range_end)
        if (motion_guard is None or motion_guard.corner_only or motion_guard.probe_region
                or depth.get("compensation") is None or track is None or track.state != COASTING
                or decision.dwa_acceptance.target_observed):
            return check
        # A missed detection can still supply obstacle pixels. Bind a coasting
        # route to the last measured range actually admitted for this track.
        prior = self._wire_forward_check
        if (prior is None or prior.motion_guard is None or prior.motion_guard.generation != track.generation
                or prior.target != state.target or prior.source_key != check.source_key or fix is None
                or prior.range_revision is not fix.revision or prior.range_pair is None
                or prior.range_pair.revision is not fix.revision or not prior.target_receipt_ms
                or prior.target_ms != fix.observation_ms or prior.range_pair.depth.get("compensation") is None):
            return replace(check, coast_deadline_ms=0)
        end = min(prior.range_pair.state_deadline_ms(max_age),
                  prior.target_receipt_ms + round(config.max_coast_s * 1000))
        return replace(check, target_ms=prior.target_ms, target_receipt_ms=prior.target_receipt_ms,
                       range_pair=prior.range_pair, range_revision=prior.range_revision,
                       range_grid_point=prior.range_grid_point, coast_deadline_ms=end)


    def _publication_owner(self):
        return (id(self._state), self._output_epoch, self._acp_action_id, id(self._scheduled_command),
                self._last_wire_seq, self._paused, self._output_blocked, self._running)

    def _recent_feedback_window(self, now_ms):
        """A recent check duration is a hint for a fresh sweep, never a lease."""
        saved = self._feedback_check_window
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        if (saved is None or saved[0] != self._publication_owner()[:3]
                or not 0 <= now_ms - saved[1] < gap):
            return 0
        return min(saved[2], gap)

    def _remember_feedback_window(self, window_ms, now_ms, scope):
        if scope != self._publication_owner()[:3] or type(window_ms) is not int or window_ms <= 0:
            return
        saved = self._feedback_check_window
        if saved is not None and saved[0] == scope and now_ms < saved[1]:
            return
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        if window_ms < self._recent_feedback_window(now_ms):
            # A shorter check must not redate the older, longer observation.
            return
        self._feedback_check_window = (scope, now_ms, min(gap, window_ms))

    def _prepare_for_owner(self, check, *args, **kwargs):
        owner = self._publication_owner()
        try:
            with self._output_lock.preparing():
                result = check(*args, **kwargs)
        except Exception:
            if owner != self._publication_owner():
                return False, None
            raise
        return owner == self._publication_owner(), result

    def _prepare_sweep_planes(self, projection, geometry):
        if (self._config.local_controller == "dwa" and geometry is not None
                and geometry.horizontal is not None and geometry.vertical is not None):
            return projection.sweep_planes(geometry, policy_mod._keepout_m(self._config),
                                           not self._config.use_obstacle_history)
        return None

    @staticmethod
    def _visual_deadline(depth, stamp, age, check=None):
        """Budget a selected visual acquisition. Keep its raw identity and timestamp."""
        pair = (depth or {}).get("target_observation")
        deadlines = []
        if depth and depth_mod.observation_ms(depth) == stamp:
            deadlines.append(depth_mod.state_deadline_ms(depth, age))
        if pair is not None and pair.observation_ms == stamp:
            deadlines.append(pair.state_deadline_ms(age))
        if check is not None and check.coast_deadline_ms is not None and check.target_ms == stamp:
            deadlines.append(check.coast_deadline_ms)
        return min(deadlines, default=stamp + age)

    def _wire_state_evidence(self, message, proof, snapshot, deadline, *, coasting=False):
        """Authorize the exact stopped trace in the current acquisition's demonstrated space."""
        objects, depth, odom, _ = snapshot
        candidate = (depth or {}).get("compensation")
        guard = proof.motion_guard if proof is not None else None
        if (candidate is None or guard is None or self._config.state_evidence_schema != STATE_EVIDENCE_SCHEMA
                or not guard.check.accepted or not guard.trace.stopped or guard.pose is None
                or proof.input_revision != _motion_inputs(objects, depth, odom)
                or any(message["values"][2:5])
                or guard.trace.command != tuple(message["values"][i] for i in (0, 1, 5))
                or proof.source_id != depth.get("source_stamp_ns") or proof.depth_ms != candidate.capture_ms
                or candidate.capture_pose is None or candidate.reference_pose is None):
            return None
        geometry = proof.geometry
        source = policy_mod.ActiveScan._footprint_origin(candidate.capture_pose, geometry)
        reference = policy_mod.ActiveScan._footprint_origin(candidate.reference_pose, geometry)
        if (guard.pose.frame != source.frame or reference.frame != source.frame
                or candidate.capture_ms > candidate.reference_ms or candidate.reference_ms > guard.checked_ms
                or guard.pose.stamp_ms < candidate.reference_ms or guard.pose.stamp_ms > guard.checked_ms):
            return None
        trace = guard.trace
        maximum = (self._config.vx_max, self._config.vy_max if self._config.use_lateral else 0., self._config.wz_max)
        rates = (guard.measured, guard.previous, trace.command, maximum, *(trace.initial_body_bounds or ()))
        try:
            view = policy_mod.dwa_compensated_view(depth, geometry, guard.pose, guard.checked_ms, rates)
        except policy_mod.DwaFrameMismatch:
            return None
        grid = local_path.DepthProjection.for_observation(depth).grid_for(
            geometry, require_valid_depth=True, check_free_space=True)
        if grid is None or not policy_mod.dwa_stopped_in_view(
                trace, guard.footprint, local_path.confirmed_free(grid) & ~grid[1], view):
            return None
        occupied = view.squares(grid[1])
        if occupied is not None and not motion.evaluate_motion(trace, footprint=guard.footprint,
                occupied=(occupied,), remembered=(), supported_region=local_path.SUPPORTED_REGION,
                original_goal=None, stop_distance_m=0., cull_obstacles=True).accepted:
            return None
        capture = candidate.capture_ms
        end = min(deadline, guard.deadline_ms, candidate.deadline_ms)
        # Guard selection and feedback may use different snapshots. Only the
        # original measured target that contributed to this trace can qualify.
        if proof.coast_deadline_ms is not None:
            coasting = True
            end = min(end, proof.coast_deadline_ms)
        if not guard.corner_only and guard.measured_target is not None and not proof.target_ms:
            return None
        if proof.target_ms and not guard.corner_only:
            pair = depth.get("target_observation")
            if coasting:
                prior = proof.range_pair
                if (prior is None or prior.revision is not proof.range_revision
                        or prior.depth.get("compensation") is None):
                    return None
                end = min(end, prior.state_deadline_ms(self._config.max_obs_age_ms))
                with self._obs_lock:
                    if prior.revision in self._superseded_pair_revisions:
                        return None
                    pair = self._compensated_pair(prior, guard.checked_ms)
            if (pair is None or pair.observation_ms != proof.target_ms
                    or proof.range_revision is not pair.revision or pair.depth.get("compensation") is None):
                return None
            capture = min(capture, pair.observation_ms)
            end = min(end, pair.state_deadline_ms(self._config.max_obs_age_ms))
            try:
                if proof.range_grid_point is None:
                    envelope = policy_mod.dwa_target_envelope(self._state.tracker.track, pair, geometry,
                                                             guard.pose, guard.checked_ms, rates)
                else:
                    target_view = policy_mod.dwa_compensated_view(pair.depth, geometry, guard.pose, guard.checked_ms, rates)
                    point = proof.range_grid_point
                    envelope = tuple(target_view.points(point)), target_view.error(math.hypot(*point))
            except policy_mod.DwaFrameMismatch:
                return None
            age = (guard.checked_ms - pair.observation_ms) / 1000
            if envelope is None or not policy_mod.dwa_moving_target_clear(trace, envelope, age, self._config):
                return None
        stamp = message["stamp_ms"]
        if (capture != message["obs_stamp_ms"] or not candidate.reference_ms <= stamp < end
                or not trace.moving_count or
                guard.checked_ms + round(trace.times[trace.moving_count - 1] * 1000) < end + self._config.watchdog_ms):
            return None
        return validate_state_evidence(dict(schema=STATE_EVIDENCE_SCHEMA, capture_stamp_ms=capture,
            estimate_stamp_ms=candidate.reference_ms, valid_until_ms=int(end), source="navi/registered-depth",
            revision=candidate.revision), stamp_ms=stamp, obs_stamp_ms=capture)

    def _sweep_evidence(self, guard, values, depth, geometry, view, boundary):
        projection = local_path.DepthProjection.for_observation(depth)
        planes = self._prepare_sweep_planes(projection, geometry)
        if planes is None:
            return None
        lo, hi = guard.check.swept_bounds
        corners = view.source_points(((lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])))
        reach = max(math.hypot(*p) for p in corners)
        supported_lo, supported_hi = local_path.SUPPORTED_REGION
        room = min(guard.check.min_clearance_m, *(lo[i] - supported_lo[i] for i in (0, 1)),
                   *(supported_hi[i] - hi[i] for i in (0, 1)))
        if isinstance(boundary, motion.TravelBudget):
            room = min(room, boundary.limit_m - boundary.consumed_m - guard.trace.travel_bound_m)
        for constraint, threshold in ((guard.measured_target, self._config.stop_distance_m),
                                      ((guard.goal, guard.goal_error), guard.cached_goal_standoff_m)):
            if threshold and constraint and constraint[0] is not None:
                room = min(room, motion.minimum_target_distance(guard.trace, constraint[0]) - constraint[1] - threshold)
        speed = math.hypot(self._config.vx_max, self._config.vy_max if self._config.use_lateral else 0.)
        speed += self._config.wz_max * (reach + math.hypot(*guard.trace.camera_offset))
        room = min(room, max(local_path.RESOLUTION, 2 * speed * self._config.max_feedback_gap_ms / 1000))
        # A source square can intersect following any transform in this envelope.
        pad = local_path.RESOLUTION * math.sqrt(.5) + room + view.error(reach + room)
        low, high = corners.min(axis=0) - pad, corners.max(axis=0) + pad
        region = local_path.mask_bits((low[0] <= local_path.FORWARD) & (local_path.FORWARD <= high[0])
                                     & (low[1] <= local_path.RIGHT) & (local_path.RIGHT <= high[1]))
        return _SweepEvidence(tuple(values), planes, region, max(0., room),
                              depth.get("obstacle_capture_pose"), view,
                              projection.approach_rays(geometry, low, high))

    def _recovery_update(self, proof, pairs, current, odom, now_ms):
        """Re-register the same finite path against its complete stopped interval."""
        guard, planned, geometry = proof.motion_guard, proof.planning_guard, proof.geometry
        rates = (guard.measured, guard.previous, guard.trace.command, *(guard.trace.initial_body_bounds or ()))
        if planned is None or planned.pose is None or current is None or not guard.trace.stopped:
            return False
        if not any(guard.trace.command[:2]) and (not pairs or any(geometry.rotation_center or ())
                or any(a is None or b is None or a.frame != b.frame
                       or math.hypot(a.x-b.x, a.y-b.y) > 1e-10 for a, b in pairs)):
            # Measured readout noise is covered by the interval. A real body
            # translation or displaced physical pivot is not a stationary turn.
            return False
        try:
            registration = policy_mod.dwa_registration(
                planned.pose, current, planned.checked_ms, now_ms, geometry, rates,
                reference=policy_mod.dwa_pose_reference(self._state.active_scan, odom))
        except policy_mod.DwaFrameMismatch:
            return False
        route_transform = registration.at_pivot(geometry.pivot) if planned.straight_entry else registration
        for reference in (planned.finite_points, planned.recovery_points):
            if not reference:
                continue
            points = route_transform.points(reference)
            error = planned.route_error + route_transform.error(max(math.hypot(*point) for point in reference))
            room = dwa.remaining_route_length(points) - error
            if guard.trace.travel_bound_m + (proof.forward_feedback_room_m or 0.) > room + 1e-10:
                return False
        if planned.repair_constraint is not None:
            f, r, df, dr, sign = planned.repair_constraint
            pivot_transform = registration.at_pivot(geometry.pivot)
            start, end = pivot_transform.points(((f, r), (f+df, r+dr)))
            if not dwa.poses_on_route_side(guard.trace.body_poses, guard.trace.body_offset,
                    (*start, *(end-start), sign), errors=dwa.route_side_position_errors(
                        guard.trace, pivot_transform, planned.route_error)):
                return False
        # Prove progress of the whole position/heading interval on the same
        # finite reference, including its registered side and stopping room.
        points = route_transform.points(planned.recovery_points)
        error = planned.route_error + route_transform.error(max(math.hypot(*point) for point in planned.recovery_points))
        return dwa.recovery_progress(points, guard.trace, guard.footprint.half_width,
            straight_entry=planned.straight_entry, route_error=error, bounded=True,
            origin_error=proof.forward_feedback_room_m or 0.,
            origin_translation_error=(_sweep_translation_room(guard.trace, guard.footprint, rates,
                proof.forward_feedback_room_m or 0.) if guard.pose is not None and guard.pose.frame[0] == "navi_relative"
                and proof.input_revision[1][3:5] == (None, None) else 0.),
            heading_error=guard.trace.delay_yaw_error + 2 * registration.turn_error) is not None

    def _sweep_update(self, proof, snapshot, values, now_ms, *, prepared_only, verified_feedback_interval=None):
        """Compare immutable measurement facts to the original complete stopped sweep."""
        witness, guard = proof.sweep_evidence, proof.motion_guard
        objects, depth, odom, receipt = snapshot
        if not depth or not odom or guard is None or proof.input_revision is None:
            return None, "stale_observation"
        retired = depth.get("superseded_target_revisions", ())
        if proof.range_revision in retired or any(token in retired for token in proof.prior_range_revisions):
            return None, "stale_observation"
        before = proof.input_revision
        current = _motion_inputs(objects, depth, odom)
        if (not proof.matches_target_receipt(receipt) or before[2] != current[2]
                or policy_mod.dwa_target_revision(self._state) != proof.target_revision):
            return None, "stale_observation"
        memory = policy_mod.dwa_memory_revision(self._state.active_scan, now_ms)
        memory_changed = not _same_sweep_memory(proof.memory_revision, memory, now_ms)
        if (guard.trace.command != tuple(values[i] for i in (0, 1, 5)) or any(values[2:5])
                or witness is not None and tuple(values) != witness.values):
            return None, "postcheck_veto"
        if current == before or witness is not None and current == witness.checked_revision:
            return (None, "sweep_changed") if memory_changed else (current, None)
        same_space = before[0] == current[0] and not memory_changed
        feedback_rejection = "no_feedback" if same_space else "feedback_and_scene_changed"
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        if same_space and (
                _slower_forward_within_sweep(proof, current, gap)
                or _speed_only_feedback_within_sweep(proof, current, values, gap, now_ms)):
            return current, None
        if witness is None:
            return None, "stale_observation"
        if (before[0] == current[0] and before[1] != current[1] and proof.forward_feedback_room_m is not None
                and before[1][3:5] == (None, None)):
            return None, feedback_rejection
        old, new = before[0], current[0]
        if (new[2] != old[2] or new[5] != old[5] or new[7:13] != old[7:13]
                or new[14:] != old[14:] or depth.get("capture_invalid")
                or old[4] is None or new[4] is None or new[4] < old[4]
                or depth_mod.observation_ms(depth) < proof.depth_ms):
            return None, "geometry_mismatch"
        # Coast prediction can certify a wider interval than a measured command.
        # Its caller checked every rate between these exact two feedback revisions.
        if current[1] != before[1] and verified_feedback_interval != (before[1], current[1]):
            comparable = (before[0], current[1], before[2])
            no_pose = before[1][3:5] == current[1][3:5] == (None, None)
            if _continuous_feedback_update(before, comparable, gap, stationary=False, speed_only=no_pose):
                tail = current[1][-1]
                start = tail.index(before[1][-1][-1]) + 1
                # A slower start between zero and the measured forward speed
                # traverses a subset of the same straight stopped path when
                # both actuator requests are already at least that fast.
                straight = (guard.trace.straight_axis is not None and guard.measured[1:] == (0., 0.)
                            and guard.previous[1:] == (0., 0.) and guard.trace.command[1:] == (0., 0.)
                            and 0 < guard.measured[0] <= min(guard.previous[0], guard.trace.command[0]))
                bounds = guard.trace.initial_body_bounds
                covered = bounds is not None and _rates_in_bounds(tail[start:], bounds)
                if not covered and any(rate != guard.measured and not (straight and rate and rate[1:] == (0., 0.)
                       and 0 <= rate[0] <= guard.measured[0]) for _, _, rate in tail[start:]):
                    return None, feedback_rejection
            else:
                return None, feedback_rejection
        body_before, body_now = before[1][3:5], current[1][3:5]
        reach = max(math.hypot(f, r) for f in (guard.check.swept_bounds[0][0], guard.check.swept_bounds[1][0])
                    for r in (guard.check.swept_bounds[0][1], guard.check.swept_bounds[1][1])) + local_path.RESOLUTION
        max_speed = math.hypot(self._config.vx_max, self._config.vy_max if self._config.use_lateral else 0.) + self._config.wz_max * (
            reach + math.hypot(*guard.trace.camera_offset))
        def displacement(a, b, elapsed_ms):
            if a is None and b is None:
                return abs(elapsed_ms) / 1000 * max_speed
            if a is None or b is None or a.frame != b.frame:
                return math.inf
            return math.hypot(a.x-b.x, a.y-b.y) + reach * abs(math.remainder(a.yaw-b.yaw, math.tau))
        body_pairs = [(a, b) for a, b in zip(body_before, body_now) if a is not None or b is not None]
        body_shift = max(displacement(a, b, now_ms - guard.checked_ms) for a, b in (body_pairs or [(None, None)]))
        capture_shift = displacement(witness.capture, depth.get("obstacle_capture_pose"),
                                     depth_mod.observation_ms(depth) - proof.depth_ms)
        speed_ms = odom.get("speed_observation_ms", odom.get("received_speed_ms", odom.get("received_ms")))
        source_ms, capture = policy_mod.dwa_depth_origin(depth, depth_mod.observation_ms(depth))
        control = odom.get("obstacle_pose") or odom.get("motion_pose")
        try:
            # Position equality alone cannot certify a pose sampled at the
            # wrong time. Use the same registration error as the original grid.
            if control is not None:
                control = ActiveScan._footprint_origin(control, proof.geometry)
            if capture is not None:
                capture = ActiveScan._footprint_origin(capture, proof.geometry)
            view = policy_mod.dwa_registration(capture, control, source_ms, now_ms, proof.geometry,
                                               (guard.measured, guard.previous, guard.trace.command, *(guard.trace.initial_body_bounds or ())))
        except policy_mod.DwaFrameMismatch:
            return None, "geometry_mismatch"
        uncertainty = max(0., view.error(reach) - witness.view.error(reach))
        if (body_shift + capture_shift + uncertainty > witness.room + 1e-10
                or type(speed_ms) is not int or not 0 <= now_ms - speed_ms < gap):
            return None, "geometry_mismatch"
        if (guard.recovery_points and body_shift > 1e-10
                and not self._recovery_update(proof, body_pairs, control, odom, now_ms)):
            # The shifted interval must still fit and progress on the finite
            # reference; physical collision clearance alone cannot prove that.
            return None, "geometry_mismatch"
        if same_space:
            # The transform and clearance checks above charged the new pose.
            # The projection of the identical immutable capture is already in the proof.
            return current, None
        projection = local_path.DepthProjection.for_observation(depth)
        planes = projection.sweep_planes(proof.geometry, policy_mod._keepout_m(self._config),
                                         not self._config.use_obstacle_history, prepared_only=prepared_only)
        if planes is None:
            return None, "stale_observation" if prepared_only else "coverage_lost"
        prior, region = witness.planes, witness.region
        occupied_change = bool(region & (planes.occupied & ~prior.occupied))
        coverage_loss = self._sweep_coverage_lost(witness, planes)
        if occupied_change or memory_changed:
            return None, "sweep_and_coverage_changed" if coverage_loss else "sweep_changed"
        if coverage_loss:
            return None, "coverage_lost"
        return current, None

    @staticmethod
    def _sweep_coverage_lost(witness, planes):
        prior, region = witness.planes, witness.region
        return (planes.shape != prior.shape or witness.required_rays & prior.valid_rays & ~planes.valid_rays
                         or region & ((prior.free & ~planes.free) | (prior.confirmed & ~planes.confirmed)
                                      | (planes.ambiguous & ~prior.ambiguous) | (planes.shadow & ~prior.shadow)))

    def _target_capture_follows(self, pair, previous_ms, previous_revision):
        if pair.capture_ms is None or previous_ms is None:
            return False
        if pair.capture_ms != previous_ms:
            return pair.capture_ms > previous_ms
        # Integer milliseconds bound age. Only independently timed, registered
        # exposures can establish a strict acquisition order within one bin.
        if type(previous_revision) is not type(pair.revision):
            return False
        with self._obs_lock:
            old = self._target_capture_dependencies.get(previous_revision)
            new = self._target_capture_dependencies.get(pair.revision)
        return (old is not None and new is not None and type(old.detector_ns) is int and type(new.detector_ns) is int
                and 0 < old.detector_ns < new.detector_ns and 0 < old.stamp_ns < new.stamp_ns
                and old.pose is not None and new.pose is not None and old.pose.frame == new.pose.frame
                and old.pose.stamp_ns == old.stamp_ns and new.pose.stamp_ns == new.stamp_ns)

    def _reconcile_target(self, proof, snapshot, now_ms, *, authority=None):
        """Corroborate this exact stopped sweep with a distinct registered acquisition."""
        started_at = time.monotonic()
        authority = authority or proof
        guard, witness = proof.motion_guard, proof.sweep_evidence
        objects, depth, odom, receipt = snapshot
        pair = (depth or {}).get("target_observation")
        sample, config = paired_inputs(pair, replace(self._config, scan_geometry=proof.geometry), now_ms)
        source = observation_source(objects)
        track = self._state.tracker.track
        revoked = (depth or {}).get("superseded_target_revisions", ())
        before = proof.input_revision
        if (sample is None or before is None or not before[2] or witness is None or guard is None
                or not pair.matches(objects) or not authority.range_revision or authority.range_revision in revoked
                or pair.revision in revoked or any(t in revoked for t in authority.prior_range_revisions)
                or proof.source_key != depth.get("source_key") or source is None or authority.target_source is None
                or source <= max(authority.target_source, before[2][0] or authority.target_source)
                or not authority.target_receipt_ms <= receipt <= now_ms
                or not self._target_capture_follows(pair, authority.target_capture_ms or authority.target_ms,
                                                    authority.range_revision)
                or self._state.reacquire_generation is not None or track is None or track.generation != guard.generation
                or policy_mod.dwa_target_revision(self._state) != (authority.target_revision or proof.target_revision)):
            return None, "stale_observation"
        direct = authority.direct_association
        if not (authority.planning_guard and authority.planning_guard.association) and direct is None:
            return None, "stale_observation"
        match = self._dwa_target_match(authority, objects, depth, odom, receipt, proof.geometry,
                                       authority.front_required, follow_route=direct is None, direct=direct)
        if match is None or match.point is None or match.generation != guard.generation:
            return None, "target_missing"
        if authority.front_required and match.standoff_point is None:
            return None, "target_range_unavailable"
        if direct is not None:
            bearing = math.atan2(-match.point[1], match.point[0]) / config.half_fov_rad
            if witness.values[0] > config.vx_max * policy_mod._alignment_scale(bearing, config) + 1e-9:
                return None, "direct_target_cap_unreachable"
        capture_ms = sample.get("capture_ms")
        if capture_ms is None:
            return None, "geometry_mismatch"
        scan = self._state.active_scan
        capture = policy_mod.dwa_grid_pose(scan, config.scan_geometry, capture_ms, odom,
                                           capture=sample.get("obstacle_capture_pose"))
        try:
            view = policy_mod.dwa_registration(capture, guard.pose, capture_ms, guard.checked_ms, config.scan_geometry,
                        (guard.measured, guard.previous, guard.trace.command), reference=policy_mod.dwa_pose_reference(scan, odom))
        except policy_mod.DwaFrameMismatch:
            return None, "geometry_mismatch"
        point = match.standoff_point if match.standoff_point is not None else match.point
        point = local_path.horizontal_target_in_grid(config.scan_geometry, point[0], -point[1])
        front = tuple(view.points(point)), view.error(math.hypot(*point))
        room = motion.minimum_target_distance(guard.trace, front[0]) - front[1] - config.stop_distance_m
        fronts = self._new_person_fronts(authority, objects, depth, receipt, now_ms, config.scan_geometry,
                                        paired_successor=True)
        if room < 0 or self._person_front_too_close(guard.trace, fronts, config.scan_geometry, view, config.stop_distance_m):
            return None, "target_standoff"
        if any(item is None for item in fronts):
            return None, "target_range_unavailable"
        revision = _motion_inputs(objects, depth, odom)[2]
        deps = tuple(dict.fromkeys((*proof.prior_range_revisions, *authority.prior_range_revisions,
                                    authority.range_revision, pair.revision)))
        age = min(config.depth_age_limit_ms, config.max_obs_age_ms)
        deadline = min(proof.prior_range_deadline_ms or math.inf, authority.prior_range_deadline_ms or math.inf,
                       (authority.target_capture_ms or authority.target_ms) + age, pair.capture_ms + age)
        if now_ms >= deadline:
            return None, "publish_expired"
        measured = guard.measured_target
        if (measured is None or motion.minimum_target_distance(guard.trace, measured[0])-measured[1]
                > room + config.stop_distance_m):
            measured = front
        original_end_at = min(witness.deadline_at, started_at + (deadline-now_ms)/1000)
        return replace(proof, sweep_evidence=replace(witness, room=min(witness.room, room), deadline_at=original_end_at),
                       input_revision=(*before[:2], revision), prior_range_revisions=deps,
                       range_revision=pair.revision, range_pair=pair, range_grid_point=tuple(point), prior_range_deadline_ms=deadline, target_detection=(receipt, revision),
                       target_source=source, target_receipt_ms=receipt, target_capture_ms=pair.capture_ms,
                       target_source_ms=capture_ms, motion_guard=replace(guard, measured_target=measured,
                                                                        deadline_ms=min(guard.deadline_ms, deadline))), None

    def _pair_at_write(self, physical, authority, original, latest, values, now_ms, prediction):
        """Compare the serialized tuple without predicting or rechecking another trajectory."""
        pair = latest[1].get("target_observation") if latest[1] else None
        if (physical is None or authority is None or original is None or pair is None or pair is original
                or physical.motion_guard is None or physical.sweep_evidence is None or physical.input_revision is None
                or not physical.motion_guard.trace.stopped or pair.source_key != original.source_key
                or not self._target_capture_follows(pair, original.capture_ms, original.revision)
                or original.revision in latest[1].get("superseded_target_revisions", ())
                or isinstance(pair.detections.get("source_stamp_ns"), int) != isinstance(original.detections.get("source_stamp_ns"), int)
                or observation_source(pair.detections) is None or observation_source(original.detections) is None
                or observation_source(pair.detections) <= observation_source(original.detections)):
            return None, "stale_observation"
        current = _motion_inputs(*latest[:3])
        if physical.input_revision[2] != current[2]:
            physical, reason = self._reconcile_target(physical, latest, now_ms, authority=authority)
            if reason is not None:
                return None, reason
        elif pair.revision not in (*physical.prior_range_revisions, physical.range_revision):
            return None, "stale_observation"
        interval = None
        if prediction is not None:
            if not self._prediction_feedback_current(prediction, latest[2], current[1], now_ms):
                return None, "no_feedback"
            interval = prediction.revision[1], current[1]
        revision, reason = self._sweep_update(physical, latest, values, now_ms, prepared_only=False,
                                              verified_feedback_interval=interval)
        if reason is not None:
            return None, reason
        dependencies = tuple(dict.fromkeys((*physical.prior_range_revisions, original.revision, pair.revision)))
        return replace(physical, prior_range_revisions=dependencies,
                       sweep_evidence=replace(physical.sweep_evidence, checked_revision=revision)), None

    def _reconcile_motion_proof(self, proof: _ForwardCheck, snapshot: tuple, values: tuple, *,
                                now_ms: int, deadline_at: float,
                                verified_feedback_interval: tuple | None = None) -> tuple[_ForwardCheck | None, str | None]:
        guard = proof.motion_guard
        if guard is None or now_ms >= guard.deadline_ms or time.monotonic() >= deadline_at:
            return None, "publish_expired"
        before = proof.input_revision
        after = _motion_inputs(*snapshot[:3])
        if before and before[2] != after[2]:
            proof, reason = self._reconcile_target(proof, snapshot, now_ms)
            if reason is not None:
                return None, reason
            guard = proof.motion_guard
        revision, reason = self._sweep_update(proof, snapshot, values, now_ms, prepared_only=False,
                                             verified_feedback_interval=verified_feedback_interval)
        if reason == "sweep_changed" and proof.sweep_evidence is not None:
            # A newly registered near layer can change memory without touching
            # either stopped path. Restrict the broad phase to that changed layer.
            _, depth, odom, _ = snapshot
            scan = self._freeze_motion_scan()
            sources = policy_mod.dwa_scene_sources(scan, now_ms, odom)
            old, new = proof.memory_revision, sources.revision
            if (old and old != new and old[:8] == new[:8] and old[11:] == new[11:]):
                near = sources.near
                stamp = near.origin.stamp_ms if near.origin else near.stamp_ms or sources.stamp
                pose = near.origin or policy_mod.dwa_grid_pose(sources, proof.geometry, stamp, odom)
                try:
                    view = policy_mod.dwa_registration(pose, guard.pose, stamp, guard.checked_ms, proof.geometry,
                        (guard.measured, guard.previous, guard.trace.command), reference=policy_mod.dwa_pose_reference(sources, odom))
                    cells = view.squares(near.squares if near.squares is not None else near.hits)
                    # The proof may move anywhere within its original transfer allowance.
                    # Include that room in addition to each registered cell's extent/error.
                    lo, hi = guard.check.swept_bounds
                    room = proof.sweep_evidence.room
                    transfer_bounds = (tuple(v - room for v in lo), tuple(v + room for v in hi))
                    if not motion._layers_in_sweep(cells, transfer_bounds):
                        proof = replace(proof, memory_revision=new)
                        revision, reason = self._sweep_update(
                            proof, snapshot, values, now_ms, prepared_only=False,
                            verified_feedback_interval=verified_feedback_interval)
                except policy_mod.DwaFrameMismatch:
                    return None, "geometry_mismatch"
        if reason in ("sweep_changed", "sweep_and_coverage_changed"):
            if self._wire_moving and self._wire_forward_check is not None:
                # Only one changed-scene pass is available. When two different
                # packets are involved, spend it on the one actually executing.
                # The candidate stays unadmitted until a future full check.
                return None, "check_wire_region"
            _, depth, odom, _ = snapshot
            sources = policy_mod.dwa_scene_sources(self._state.active_scan, now_ms, odom)
            try:
                scene = self._registered_dwa_scene(proof, depth, odom, now_ms, depth_mod.observation_ms(depth),
                    proof.geometry, (guard.measured, guard.previous, guard.trace.command),
                    scan=self._state.active_scan, sources=sources, anchor_changed=False)
            except policy_mod.DwaFrameMismatch:
                return None, "geometry_mismatch"
            if scene is None:
                return None, "coverage_lost"
            _, _, occupied, remembered, _, _, _, _ = scene
            result = motion.evaluate_motion(guard.trace, footprint=guard.footprint, occupied=occupied,
                        remembered=remembered, supported_region=local_path.SUPPORTED_REGION,
                        original_goal=None, stop_distance_m=0., cull_obstacles=True)
            if not result.accepted:
                return None, result.reason
            if reason == "sweep_and_coverage_changed":
                return None, "coverage_lost"
            revision, reason = _motion_inputs(*snapshot[:3]), None
            proof = replace(proof, memory_revision=sources.revision)
        if reason is not None:
            return None, reason
        if time.monotonic() >= deadline_at or int(time.time() * 1000) >= guard.deadline_ms:
            return None, "publish_expired"
        if proof.sweep_evidence is not None:
            deadline_at = min(deadline_at, proof.sweep_evidence.deadline_at)
            proof = replace(proof, sweep_evidence=replace(proof.sweep_evidence, checked_revision=revision,
                                                         deadline_at=deadline_at))
        return proof, None

    def _registered_dwa_scene(self, check, depth, odom, now_ms, depth_ms, geometry, twists, *, scan, sources,
                              anchor_changed, at_wire_origin=False):
        """Express current and retained measurements at the specified stopped sweep's origin."""
        guard = check.motion_guard
        control_ms = guard.checked_ms if at_wire_origin else now_ms
        current = guard.pose if at_wire_origin else policy_mod.dwa_grid_pose(sources, geometry, now_ms, odom)
        reference = policy_mod.dwa_pose_reference(sources, odom)
        old = policy_mod.dwa_registration(guard.pose, current, guard.checked_ms, control_ms, geometry, twists,
                                          reference=reference)

        def registration(stamp, capture=None, *, grid_pose=None, receipt_only=False):
            pose = None if receipt_only else grid_pose or policy_mod.dwa_grid_pose(sources, geometry, stamp, odom, capture=capture)
            if not receipt_only and capture is None and grid_pose is None:
                # Memory can predate planning by a few milliseconds. Register it
                # from the nearest retained measurement in the same frame.
                for saved in (check.planning_guard.pose, guard.pose):
                    if saved is not None and (pose is None or (saved.frame == pose.frame
                            and abs(stamp - saved.stamp_ms) < abs(stamp - pose.stamp_ms))):
                        pose = saved
            return policy_mod.dwa_registration(pose, current, stamp, control_ms, geometry, twists,
                                               reference=reference)

        view = policy_mod.dwa_compensated_view(depth, geometry, current, control_ms, twists,
                    registration(*policy_mod.dwa_depth_origin(depth, depth_ms)))
        projection = local_path.DepthProjection.for_observation(depth)
        grid = projection.grid_for(geometry, require_valid_depth=True, check_free_space=guard.visibility_required)
        if grid is None:
            return None
        shadow = local_path.occluded_cells(*grid, geometry) if guard.visibility_required else None
        cells = local_path.front_corner_sweep_grid(
            projection.frame, geometry, policy_mod._keepout_m(self._config), grid[1],
            guard_blind_sides=not self._config.use_obstacle_history)
        occupied = policy_mod.dwa_depth_layers(depth, cells, depth_ms, view, registration, self._config)
        occupied += policy_mod.dwa_front_flank_guard(depth, self._config, geometry, now_ms)
        if not self._config.use_obstacle_history:
            remembered = policy_mod.dwa_remembered(sources, registration)
        elif sources.views and sources.current_frame:
            rolling, remembered = policy_mod.dwa_obstacles(scan, sources, geometry, registration)
            occupied += rolling
        else:
            original = check.planning_guard
            source = registration(original.checked_ms, grid_pose=original.pose)
            occupied += tuple(source.squares(cells) for cells in original.observed)
            remembered = (tuple(source.squares(cells) for cells in original.remembered)
                          + policy_mod.dwa_remembered(sources, registration))

        goal, goal_error = guard.goal, guard.goal_error
        if guard.goal is not None:
            goal = tuple(old.points(guard.goal))
            goal_error += old.error(math.hypot(*guard.goal))
        anchor = self._state.goal_anchor
        if guard.goal is not None and anchor is not None and anchor_changed:
            anchor_ms = scan.control_ms or guard.checked_ms
            anchor_tf = registration(anchor_ms)
            point = (anchor.frame.grid_point((anchor.x, anchor.y), geometry) if anchor.frame is not None else
                     local_path.horizontal_target_in_grid(geometry, anchor.x, -anchor.y))
            goal, goal_error = tuple(anchor_tf.points(point)), anchor_tf.error(math.hypot(*point))
        measured_target = None
        if guard.measured_target is not None:
            point, error = guard.measured_target
            measured_target = tuple(old.points(point)), error + old.error(math.hypot(*point))
        track = self._state.tracker.track
        if not guard.corner_only and guard.association is None and track is not None and track.generation == guard.generation:
            measured_target = policy_mod.dwa_measured_target(
                track, geometry, now_ms, self._config.depth_age_limit_ms, registration,
                track_ms=scan.control_ms or guard.checked_ms)
        return current, view, occupied, remembered, goal, goal_error, measured_target, shadow

    @staticmethod
    def _target_grid_pose(sample, scan, geometry, odom):
        stamp = sample.get("capture_ms")
        if stamp is not None:
            return policy_mod.dwa_grid_pose(scan, geometry, stamp, odom, capture=sample.get("obstacle_capture_pose"))
        return None

    def _dwa_target_match(self, check, objects, depth, odom, objects_ms, geometry, front_required, *,
                          follow_route=False, direct=None):
        """Compare a confirmed association to the detector frame without consuming it."""
        guard = check.planning_guard
        association, reference = direct if direct is not None else (guard.association, guard.association_pose)
        source = observation_source(objects)
        pair = depth.get("target_observation")
        sample, _ = paired_inputs(pair, self._config, depth.get("control_ms"))
        if association is None or not objects_ms or sample is None:
            return None
        original_receipt = None
        if check.target_source is None:
            # Host receipts order this otherwise unstamped stream inside its
            # fixed window. A first producer stamp may establish a new floor.
            if check.renewable or association.latest_source is not None:
                return None
            original_receipt = source is None and objects_ms == check.target_ms
            stamp = association.reference_ms if original_receipt else objects_ms
        else:
            if source is None or source < check.target_source:
                return None
            if source != check.target_source and objects_ms < check.target_receipt_ms:
                return None
            if source == association.source:
                # A newer depth or feedback sample does not move a reused detector box.
                stamp = association.reference_ms
            else:
                stamp = pair.depth_observation_ms
        elapsed = max(0., (stamp - association.reference_ms) / 1000)
        # The route can outlive its planner's association snapshot. Match
        # against the tracker's newer confirmed association. The matcher
        # still needs a measured range for the new detection.
        if (follow_route and source is not None
                and elapsed > self._config.max_coast_s - association.since_obs_s):
            track = self._state.tracker.track
            recent = self._state.dwa_association
            if recent is not None and track is not None and track.observed:
                fix, pose = recent
                if (fix.generation == association.generation == track.generation
                        and association.source is not None and association.source < fix.source == track.source <= source
                        and (fix.source == source or fix.reference_ms <= stamp)
                        and (reference is None or reference.frame == pose.frame)):
                    association, reference = fix, pose
                    if source == fix.source:
                        stamp = fix.reference_ms
                    elapsed = (stamp - fix.reference_ms) / 1000
        axes = odom_mod.planar_feedback(odom)
        delta = (0., 0., 0.)
        if stamp != association.reference_ms:
            pose = (policy_mod.target_body_pose(stamp, odom, axes, sample.get("obstacle_capture_pose"))
                    if sample.get("capture_ms") is not None else None)
            if stamp < association.reference_ms and (pose is None or reference is None):
                return None
            if pose and reference and pose.frame != reference.frame:
                return None
            start = association.reference_ms
            # A snapshot at the control tick may be expressed in the last
            # odometry-covered pose. A newer exposure can fall in that tail.
            timeline = (odom or {}).get("velocity_timeline")
            if (timeline is not None and reference is not None and reference.stamp_ms <= stamp < start
                    and start-reference.stamp_ms < self._config.max_feedback_gap_ms):
                first, last = timeline.at_ns(reference.stamp_ns), timeline.at(stamp)
                if first is not None and last is not None and first.frame == last.frame:
                    start = reference.stamp_ms
            delta = policy_mod.target_body_delta(reference, start, stamp, odom, axes, pose)
            if delta is None:
                return None
        if front_required and not association.front_required:
            association = replace(association, front_required=True)
        config = replace(self._config, scan_geometry=geometry)
        return match_observation(association, objects, depth, target_observation=pair,
                                 ego_motion=delta, elapsed_s=elapsed,
                                 target=check.target, config=config, original_receipt=original_receipt,
                                 allow_missing_surface=follow_route)

    def _new_person_fronts(self, check, objects, depth, objects_ms, now_ms, geometry, *, paired_successor=False,
                           awaiting_range=False):
        """Measure new person boxes for spacing, without changing target association or its clock."""
        config = self._config
        if ((check.target != "person" and not paired_successor) or not check.target_receipt_ms <= objects_ms <= now_ms
                or now_ms - objects_ms >= config.max_obs_age_ms):
            return ()
        source = observation_source(objects)
        pair = depth.get("target_observation")
        # Depth or capture registration may complete after this detector receipt
        # has already been seen. Its front still constrains the outgoing packet.
        revision = check.input_revision[2] if check.input_revision is not None else None
        corrected = (pair is not None and source == check.target_source and objects_ms == check.target_receipt_ms
                     and revision is not None and revision[1] is not pair.revision)
        track = self._state.tracker.track
        floor = track.latest_source if track is not None else None
        if (not corrected and ((not paired_successor and objects_ms == check.target_receipt_ms)
                or (check.target_source is not None and (source is None or source <= check.target_source)))):
            return ()
        if floor is not None and (source is None or source < floor):
            return ()
        fronts = []
        config = replace(config, scan_geometry=geometry)
        sample, config = paired_inputs(pair, config, now_ms)
        if sample is None or not pair.matches(objects):
            return ()
        for person in target_objects(objects, "person", config):
            if paired_successor and not person.get("bbox_norm") and not check.front_required:
                continue
            crop = pair.crop_for(person)
            if crop is None:
                # While waiting on an acquisition, this box has no pixels in
                # the retained range. The incumbent keeps its checked deadline.
                if not awaiting_range:
                    fronts.append(None)
                continue
            measurement = policy_mod._target_measurement(crop, sample, config, person=True)
            front = measurement.surface
            if not paired_successor and front is not None and measurement.optical_z > measurement.surface_z:
                # Compare depths on the optical axis before scaling the physical ray.
                front = front * (measurement.optical_z / measurement.surface_z)
            fronts.append(front)
        return tuple(fronts)

    def _person_front_too_close(self, prediction, fronts, geometry, view, stop_distance):
        for front in fronts:
            if front is None:
                continue
            point = local_path.horizontal_target_in_grid(geometry, front[0], -front[1])
            if dwa.minimum_target_distance(prediction, view.points(point)) < (
                    stop_distance + view.error(math.hypot(*point)) - 1e-10):
                return True
        return False

    def _same_person_front(self, fix, front, geometry, source, depth_ms, now_ms, odom, rates):
        """Compare measured standoffs at their capture poses in the new exposure's grid."""
        if (fix is None or fix.standoff_point is None or fix.frame is None or fix.capture_ms is None
                or fix.capture_pose is None or fix.capture_pose.stamp_ms != fix.capture_ms
                or fix.capture_ms > depth_ms or not fix.observation_ms <= now_ms < (fix.state_deadline_ms or
                    fix.observation_ms + self._config.depth_age_limit_ms)
                or source is None or source.stamp_ms != depth_ms):
            return False
        prior = policy_mod.dwa_grid_pose(self._state.active_scan, geometry, fix.capture_ms, odom,
                                         capture=fix.capture_pose)
        if (prior is None or prior.stamp_ms != fix.capture_ms or prior.frame != source.frame
                or prior.stamp_ns > source.stamp_ns):
            return False
        registration = policy_mod.dwa_registration(prior, source, fix.capture_ms, depth_ms, geometry, rates)
        point = fix.frame.grid_point(fix.standoff_point, geometry)
        measured = local_path.horizontal_target_in_grid(geometry, front[0], -front[1])
        return math.dist(registration.points(point), measured) <= policy_mod.FORWARD_CLEARANCE_MARGIN_M

    def _outgoing_person_standoff(self, check, values, now_ms, deadline_ms, snapshot):
        """Check newly seen people against the packet's remaining motion and braking."""
        objects, depth, odom, objects_ms = snapshot
        depth_ms = depth_mod.observation_ms(depth)
        config = self._config
        if (check is None or not any(values[:2]) or depth_ms is None or depth.get("capture_invalid")
                or depth.get("map") is None or not depth_ms <= now_ms < self._visual_deadline(depth, depth_ms, config.depth_age_limit_ms)):
            return False
        geometry = check.geometry
        if check.mount_frame is not None and depth.get("body_from_optical") is not None:
            geometry = replace(geometry, base_from_optical=depth["body_from_optical"])
        fronts = self._new_person_fronts(check, objects, depth, objects_ms, now_ms, geometry)
        if not any(front is not None for front in fronts):
            return False
        pair = depth["target_observation"]
        sample, target_config = paired_inputs(pair, replace(config, scan_geometry=geometry), now_ms)
        geometry = target_config.scan_geometry or geometry
        command = tuple(values[i] for i in (0, 1, 5))
        previous = self._wire_twist or check.previous_twist
        measured = odom_mod.planar_feedback(odom) or previous
        rates = measured, previous, command
        depth_ms = pair.depth_observation_ms
        scan = self._state.active_scan
        odom = odom or {}
        source = self._target_grid_pose(sample, scan, geometry, odom)
        current = policy_mod.dwa_grid_pose(scan, geometry, now_ms, odom)
        try:
            view = policy_mod.dwa_registration(source, current, depth_ms, now_ms, geometry, rates,
                                               reference=policy_mod.dwa_pose_reference(scan, odom))
            view = policy_mod.dwa_compensated_view(sample, geometry, current, now_ms, rates, view)
        except policy_mod.DwaFrameMismatch:
            if sample.get("compensation") is not None:
                return True
            source = None
            view = policy_mod.dwa_registration(None, None, depth_ms, now_ms, geometry, rates)
        admission = max(0., (deadline_ms - now_ms) / 1000)
        hold = admission + (config.watchdog_ms + 50) / 1000
        stop_distance = config.stop_distance_m
        track = self._state.tracker.track
        association = check.direct_association
        if (association is not None and current is not None and track is not None and track.observed
                and association[0].generation == track.generation and track.front_reference is not None
                and len(fronts) == 1 and fronts[0] is not None and sample.get("obstacle_capture_pose") is not None
                and self._same_person_front(track.measured_point, fronts[0], geometry, source,
                                            depth_ms, now_ms, odom, rates)):
            # A consistent front leaves the range controller in charge.
            # Other fronts constrain the entire outgoing packet.
            command = (0., 0., 0.)
            admission = hold = 0.
            stop_distance = config.arrival_min_distance_m
        mode = "camera_approx" if geometry.camera_approx else "body"
        prediction = motion.predict_motion(measured, previous, command, hold_s=hold,
                                           latency_s=admission, geometry=geometry, mode=mode,
                                           acceleration=config.motion_acceleration, braking=config.motion_braking)
        return self._person_front_too_close(prediction, fronts, geometry, view, stop_distance)

    def _recheck_dwa_motion(self, check, values, max_age, now_ms, snapshot, *, renew, diagnostics,
                            handoff_deadline_ms=None, scan=None, route_room=None,
                            packet_deadline_ms=None, check_outgoing=False, cover_slower_feedback=False,
                            target_refresh=False, corner_route=None, keep_detour=False, feedback_window_ms=0):
        """Reuse the selected physical proof within its window or rebuild a complete stop."""
        config, state = self._config, self._state
        scan = state.active_scan if scan is None else scan
        guard = check.motion_guard
        objects, depth, odom, objects_ms = snapshot

        def reject(reason):
            diagnostics["reason"] = reason
            return None

        if check is not None and check.source_key != (depth or {}).get("source_key"):
            return reject("geometry_mismatch")
        if depth is None or depth.get("capture_invalid") or depth.get("map") is None:
            return reject("stale_observation")
        measured = odom_mod.planar_feedback(odom)
        if measured is None or odom.get("received_ms") is None:
            return reject("no_feedback")
        source, feedback = depth.get("source_stamp_ns"), odom.get("source_sample_id")
        depth_id = depth["frame_id"] if source is None else source
        prior_depth_id = check.frame_id if check.source_id is None else check.source_id
        feedback_id = odom["received_ms"] if feedback is None else feedback
        prior_feedback_id = check.feedback_ms if check.feedback_source is None else check.feedback_source
        if ((source is None) != (check.source_id is None) or (feedback is None) != (check.feedback_source is None)
                or depth_id < prior_depth_id or feedback_id < prior_feedback_id):
            return reject("stale_observation")
        depth_ms = depth_mod.observation_ms(depth)
        odom_ms = min(odom["received_ms"], odom.get("speed_observation_ms", odom.get("stamp_ms", odom["received_ms"])))
        if route_room is not None and "received_speed_ms" in odom:
            speed_ms = odom.get("component_speed_ms")
            if type(speed_ms) is not int or speed_ms != odom["received_speed_ms"] or speed_ms > now_ms:
                return reject("no_feedback")
            odom_ms = min(odom_ms, speed_ms)
        if depth_id == prior_depth_id:
            depth_ms = min(depth_ms, check.depth_ms)
        if feedback_id == prior_feedback_id:
            odom_ms = min(odom_ms, check.feedback_ms)
        fresh = depth_id > prior_depth_id or feedback_id > prior_feedback_id
        target_source = observation_source(objects)
        newer_target = (check.target_source is not None and target_source is not None
                        and target_source > check.target_source and check.target_receipt_ms < objects_ms)
        if route_room is not None and target_source is not None and target_source == check.target_source:
            # A fixed-window sweep matched this frame without taking its receipt
            # time. On a tracked route it still supplies its one clock.
            newer_target = check.target_ms < check.target_receipt_ms == objects_ms
        fresh = fresh or (target_refresh and newer_target)
        refresh_target = (renew and check.renewable and fresh and handoff_deadline_ms is None
                          and guard.association is not None and newer_target and objects_ms <= now_ms)
        pair = depth.get("target_observation")
        sample, target_config = paired_inputs(pair, config, now_ms)
        refresh_target = refresh_target and sample is not None
        # Visual receipt orders arrivals. Only a matched acquisition dates a measured range.
        target_ms = (depth_ms if guard.corner_only else
                     check.target_ms if check.coast_deadline_ms is not None else
                     pair.observation_ms if sample is not None and (refresh_target or check_outgoing) else (check.target_ms or check.checked_ms))
        obs_ms = min(target_ms, depth_ms, odom_ms)
        deadline = int(min(now_ms + self._ttl_ms, self._visual_deadline(depth, target_ms, min(max_age, config.max_obs_age_ms), check),
                           self._visual_deadline(depth, depth_ms, config.depth_age_limit_ms), odom_ms + min(
                               self._odom_max_age_ms, config.max_feedback_gap_ms), self._visual_deadline(depth, obs_ms, max_age, check)))
        if not check_outgoing and not (renew and check.renewable and fresh):
            deadline = min(deadline, guard.deadline_ms)
        planned = check.planning_guard
        if not check_outgoing and planned and planned.finite_points and not any(planned.trace.command[:2]):
            # An alignment packet may be re-registered within its original window.
            deadline = min(deadline, planned.deadline_ms)
        if route_room is not None:
            deadline = min(deadline, packet_deadline_ms)
        if not max(target_ms, depth_ms, odom_ms) <= now_ms < deadline:
            return reject("publish_expired")
        command = tuple(values[i] for i in (0, 1, 5))
        previous = self._wire_twist if self._wire_twist is not None else check.previous_twist
        revision = _motion_inputs(objects, depth, odom)
        if _feedback_pose_jump(check.input_revision, revision, config.max_feedback_gap_ms, config):
            return reject("geometry_mismatch")
        sources = policy_mod.dwa_scene_sources(scan, now_ms, odom)
        memory_revision = sources.revision
        target_revision = policy_mod.dwa_target_revision(state)
        track = state.tracker.track
        if guard.probe_region:
            if track is None or not track.observed or track.generation != guard.generation:
                return reject("target_missing")
            if track.image_region != guard.probe_region:
                return reject("stale_observation")
            if not check.target_receipt_ms <= objects_ms <= now_ms or (
                    check.target_source is not None and (target_source is None or target_source < check.target_source)):
                return reject("stale_observation")
            if revision[2] != check.input_revision[2]:
                people = list(target_objects(objects, check.target, config))
                if not people:
                    return reject("target_missing")
                # A moved detection needs a new heading from the planner.
                if not any((tuple(obj.get("position") or ()), tuple(obj.get("bbox_norm") or ())) == guard.probe_region
                           for obj in people):
                    return reject("stale_observation")
        if (guard.association is not None and check.target_source is None
                and not check.target_receipt_ms <= objects_ms <= now_ms):
            return reject("target_missing")
        if (guard.association is not None and check.target_source is not None
                and (target_source is None or target_source < check.target_source
                     or (target_source != check.target_source and objects_ms < check.target_receipt_ms))):
            return reject("target_missing")
        if (guard.association is not None and track is not None and track.generation == guard.generation
                and track.latest_source is not None and (target_source is None or target_source < track.latest_source)):
            # The live tracker can consume an intervening source without
            # changing identity. Its ordering floor also applies at first send.
            return reject("target_missing")
        if (packet_deadline_ms is None and not refresh_target and check.input_revision == revision and check.memory_revision == memory_revision
                and check.matches_target_receipt(objects_ms) and check.target_revision == target_revision
                and deadline <= guard.deadline_ms and guard.measured == measured
                and guard.trace.command == command and previous in (guard.previous, command)):
            return obs_ms, deadline, guard.check.accepted, check

        geometry = check.geometry
        mount = depth.get("body_from_optical")
        capture_pose = depth.get("obstacle_capture_pose")
        if mount is not None and mount[0, 2] < .75:
            return reject("geometry_mismatch")
        if check.mount_frame is not None:
            pose = odom.get("obstacle_pose") or odom.get("motion_pose")
            if (mount is None or capture_pose is None or pose is None
                    or capture_pose.frame != check.mount_frame or pose.frame != check.mount_frame):
                return reject("geometry_mismatch")
            calibrated = depth.get("mount_accuracy_validated") is True
            geometry = replace(geometry, base_from_optical=mount, free_space_validated=calibrated)
        front_required = bool(not guard.corner_only and track is not None and track.front_required)
        live_point = None
        target_pending = False
        range_pending = False
        # A later depth exposure can measure a different surface at the old
        # pixels. Keep an associated range tied to its detector frame.
        same_target = ((route_room is not None or check_outgoing)
                              and not check.bearing_only and check.input_revision is not None
                              and guard.association is not None and guard.measured_target is not None
                              and track is not None and track.observed and track.generation == guard.generation
                              and front_required == check.front_required
                              and target_source is not None and target_source == check.target_source
                              and objects_ms == check.target_receipt_ms
                              and revision[2] == check.input_revision[2])
        same_target_sample = same_target and revision[0] == check.input_revision[0]
        retained_detection = (same_target and guard.pose is not None and check.target_capture_ms is not None
                              and check.target_detection == (objects_ms, revision[2])
                              and depth_ms > check.target_capture_ms)
        if retained_detection:
            obs_ms = min(obs_ms, check.target_capture_ms)
            deadline = min(deadline, self._visual_deadline(depth, check.target_capture_ms, config.depth_age_limit_ms), self._visual_deadline(depth, obs_ms, max_age))
            if not check.target_capture_ms <= now_ms < deadline:
                return reject("publish_expired")
        elif not same_target_sample and (guard.association is not None
                or (front_required and not check.front_required and not guard.probe_region)):
            match = self._dwa_target_match(check, objects, depth, odom, objects_ms, geometry, front_required,
                                           follow_route=packet_deadline_ms is not None)
            if match is None:
                if refresh_target:
                    return reject("target_missing")
                target_pending = True
            elif match.point is None:
                anchor = state.goal_anchor
                if (keep_detour and match.image_region and anchor is not None
                        and anchor.generation == guard.generation == match.generation):
                    # Keep the checked route and its original target deadline.
                    # A bearing without a range cannot redirect this detour.
                    refresh_target = False
                    obs_ms = min(obs_ms, check.target_ms or guard.checked_ms)
                    deadline = min(deadline, guard.deadline_ms, self._visual_deadline(depth, obs_ms, max_age))
                    if now_ms >= deadline:
                        return reject("publish_expired")
                elif route_room is not None and match.image_region and match.image_region[0]:
                    visual_config = replace(config, scan_geometry=geometry)
                    angle = policy_mod._target_measurement(dict(position=match.image_region[0]), None, visual_config).bearing
                    bearing = angle / config.half_fov_rad
                    dx, dy, _ = command
                    yaw_limit = policy_mod._scan_yaw_rate(config, math.copysign(1., bearing))
                    yaw = -policy_mod._clamp(angle, yaw_limit)
                    vx = min(math.hypot(dx, dy), config.vx_max * policy_mod._alignment_scale(bearing, config))
                    visual = [vx, 0., 0., 0., 0., yaw]
                    visual = self._shape_command(visual, previous)
                    if not visual[0]:
                        return reject("target_range_unavailable")
                    command = visual[0], 0., visual[5]
                    route_room = min(route_room, config.approach_check_distance_m)
                    diagnostics["visual_command"] = visual
                elif not check_outgoing or guard.measured_target is None:
                    return reject("target_range_unavailable")
                range_pending = True
            else:
                surface = match.standoff_point or match.point
                live_point = surface[0], -surface[1]
        elif (front_required and not guard.probe_region and revision[2] != check.input_revision[2] and isinstance(objects, Mapping)
              and any(target_objects(objects, check.target, config))):
            target_pending = True
        memory_first_send = (target_pending and handoff_deadline_ms is None and guard.association is None
                             and check.target == "person" and track is not None and track.state in (CONFIRMED, COASTING)
                             and track.front_fix is not None and check.target_receipt_ms <= objects_ms <= now_ms
                             and (track.latest_source is None or
                                  (target_source is not None and target_source >= track.latest_source))
                             and any(target_objects(objects, "person", config)))
        if target_pending:
            anchor = state.goal_anchor
            generation = track.generation if track is not None else None
            planned_anchor = check.planning_guard.target_revision[0]
            if ((handoff_deadline_ms is None and not memory_first_send)
                    or guard.generation != generation):
                return reject("target_missing")
            if anchor is None or planned_anchor is None:
                # A checked route can use the same track's measured front
                # without ever freezing a goal. Neither anchor may change.
                if not (anchor is None and planned_anchor is None
                        and memory_first_send and guard.measured_target is not None):
                    return reject("target_missing")
            else:
                # A frozen detour can still belong to an earlier track.
                planned_generation = planned_anchor[4]
                if anchor.generation != planned_generation or (memory_first_send and generation != planned_generation):
                    return reject("target_missing")
            # Retain the original window and validate the full stop against the new scene.
            deadline = min(deadline, guard.deadline_ms)
            if handoff_deadline_ms is not None:
                deadline = min(deadline, handoff_deadline_ms)
            if now_ms >= deadline:
                return reject("publish_expired")

        # Sweep a bounded interval of possible new feedback on the active
        # axes. The response model propagates these extrema through the old
        # command, the new packet, the watchdog hold and the complete stop.
        bounds = None
        standing = not any(command[:2])
        straight = (guard.straight_entry and all(rate[0] >= 0. and rate[1:] == (0., 0.)
                                                 for rate in (measured, previous, command)))
        if feedback_window_ms:
            window = min(feedback_window_ms, deadline - now_ms)
            measurements = self._renewal_measurements(odom.get("velocity_history", ()), window)
            if measurements is None:
                return reject("no_feedback")
            observed, uncertainty, crossing = measurements
            bounds = self._renewal_rate_bounds(measured, previous, command, window,
                                              samples=observed, uncertainty=uncertainty, crossing=crossing)
        twists = (measured, previous, command, *(bounds or ()), *(row[2] for row in odom.get("velocity_history", ())
                                                if row[2] is not None))
        anchor_changed = target_revision[0] != check.target_revision[0]
        try:
            scene = self._registered_dwa_scene(
                check, depth, odom, now_ms, depth_ms, geometry, twists, scan=scan, sources=sources,
                anchor_changed=anchor_changed)
        except policy_mod.DwaFrameMismatch:
            return reject("geometry_mismatch")
        if scene is None:
            return reject("stale_observation")
        current, view, occupied, remembered, goal, goal_error, front_constraint, shadow = scene
        target_geometry = target_config.scan_geometry or geometry
        target_view = view
        if sample is not None:
            target_pose = self._target_grid_pose(sample, scan, target_geometry, odom)
            try:
                target_view = policy_mod.dwa_registration(target_pose, current, pair.depth_observation_ms, now_ms,
                    target_geometry, twists, reference=policy_mod.dwa_pose_reference(scan, odom))
                target_view = policy_mod.dwa_compensated_view(sample, target_geometry, current, now_ms, twists, target_view)
            except policy_mod.DwaFrameMismatch:
                return reject("geometry_mismatch")
        if (sample is not None and guard.probe_region and guard.probe_region[1] and any(
                (tuple(obj.get("position") or ()), tuple(obj.get("bbox_norm") or ())) == guard.probe_region
                for obj in target_objects(objects, check.target, config) if pair.crop_for(obj) is obj)):
            probe = dict(position=guard.probe_region[0], bbox_norm=guard.probe_region[1])
            front = policy_mod._target_measurement(
                probe, sample, replace(config, scan_geometry=target_geometry), person=True).surface
            if front is not None:
                point = local_path.horizontal_target_in_grid(target_geometry, front[0], -front[1])
                front_constraint = tuple(target_view.points(point)), target_view.error(math.hypot(*point))
        if retained_detection:
            if (current is None or current.stamp_ms < guard.pose.stamp_ms
                    or not 0 <= now_ms - current.stamp_ms < min(self._odom_max_age_ms, config.max_feedback_gap_ms)):
                return reject("geometry_mismatch")
        admission = (deadline - now_ms) / 1000
        boundary = None
        if route_room is not None:
            hold = admission + (config.watchdog_ms + 50) / 1000
            boundary = motion.TravelBudget(route_room)
        elif packet_deadline_ms is not None:
            # A new scene can veto the outstanding packet without sending another.
            # Include a receipt at the end of its original TTL and the resulting watchdog.
            hold = max(0., (packet_deadline_ms + config.watchdog_ms + 50 - now_ms) / 1000)
            admission = min(admission, hold)
        else:
            hold = policy_mod.dwa_hold(config, admission, registered=depth.get("compensation") is not None)
        recovery_points = planned.recovery_points if planned is not None else ()
        finite_points = planned.finite_points if planned is not None else ()
        if corner_route is not None or finite_points or recovery_points:
            if planned.pose is None or current is None or current.stamp_ms < planned.pose.stamp_ms:
                return reject("no_feedback")
            try:
                transform = policy_mod.dwa_registration(
                    planned.pose, current, planned.checked_ms, now_ms, geometry, twists,
                    reference=policy_mod.dwa_pose_reference(sources, odom))
            except policy_mod.DwaFrameMismatch:
                return reject("geometry_mismatch")
            # A later corner may shorten the planner's finite path. Apply
            # every independently applicable bound to the same stopped trace.
            room = route_room if route_room is not None else math.inf
            references = (corner_route, finite_points, recovery_points)
            route_transform = transform.at_pivot(geometry.pivot) if planned.straight_entry else transform
            for index, ref in enumerate(references):
                if ref is None or not len(ref) or any(ref is other for other in references[:index]):
                    continue
                registration = route_transform if ref is finite_points or ref is recovery_points else transform
                registered = registration.points(ref)
                error = planned.route_error + registration.error(max(math.hypot(*point) for point in ref))
                room = min(room, dwa.remaining_route_length(registered) - error)
                if ref is recovery_points:
                    registered_points, progress_error = registered, error
            if room <= 0.:
                return reject("insufficient_room")
            boundary = motion.TravelBudget(room)
        prediction = motion.predict_motion(measured, previous, command, hold_s=hold,
                                           latency_s=admission, geometry=geometry, mode=guard.footprint.mode,
                                           acceleration=config.motion_acceleration, braking=config.motion_braking,
                                           initial_bounds=bounds)
        feedback_room = None
        speed_only = (route_room is not None and current is not None and current.frame[0] == "navi_relative"
                      and revision[1][3:5] == (None, None))
        if not guard.straight_entry and (speed_only or (cover_slower_feedback and measured[1:] == (0., 0.)
                and 0. < measured[0] <= min(previous[0], command[0]))):
            # Reserve half a cell for movement during a speed-only check.
            # For slower straight feedback, initial speeds converge under
            # the same commands. Reserve part of the cell for that difference.
            padding = local_path.RESOLUTION / 2
            if speed_only and bounds is not None:
                # Reserve the finite check-to-wire displacement, using the
                # very same rate bound that the final elapsed-time gate uses.
                # Charging a full half-cell to an arbitrarily slow recovery
                # can consume all of its real finite-path progress/side room.
                shift = sum(_sweep_shift_rates(prediction, guard.footprint, (measured, previous, command, *bounds)))
                padding = min(padding, shift * window / 1000 + 1e-12)
            speed_error = 0. if speed_only else measured[0] * prediction.duration
            poses = prediction.camera_poses if guard.footprint.mode == "camera_approx" else prediction.body_poses
            if speed_error < padding and (shadow is None or policy_mod.dwa_trace_visible(
                    poses, shadow, view, pad_cell=True)):
                feedback_room = padding - speed_error
                prediction = replace(prediction, position_error=prediction.position_error + padding,
                                     straight_axis=None, interval_errors=tuple(
                                         (linear + padding, angular) for linear, angular in prediction.interval_errors))
                if boundary is not None:
                    boundary = replace(boundary, consumed_m=feedback_room)
        if live_point is not None:
            point = local_path.horizontal_target_in_grid(target_geometry, *live_point)
            front_constraint = tuple(target_view.points(point)), target_view.error(math.hypot(*point))
        checking_route = route_room is not None or corner_route is not None
        result = motion.evaluate_motion(
            prediction, terminal_boundary=boundary, footprint=guard.footprint,
            occupied=occupied, remembered=remembered,
            supported_region=local_path.SUPPORTED_REGION,
            original_goal=goal if guard.cached_goal_standoff_m else None,
            stop_distance_m=(guard.cached_goal_standoff_m + goal_error) if guard.cached_goal_standoff_m else 0.)
        # A newly measured front can veto a translating packet even when
        # this check only confirms the original admission window.
        new_front = live_point is not None or (
            guard.association is None and target_revision[1] != check.target_revision[1])
        translating = any(command[:2]) or any(measured[:2]) or any(previous[:2])
        if guard.approach_standoff_m and translating:
            if front_constraint is None:
                return reject("target_range_unavailable")
            result = dwa.check_measured_standoff(prediction, result, front_constraint, guard.approach_standoff_m)
        if checking_route or recovery_points or (translating and (memory_first_send or new_front)):
            result = dwa.check_measured_standoff(prediction, result, front_constraint, config.stop_distance_m)
        if translating and anchor_changed and goal is not None:
            old_anchor, new_anchor = check.target_revision[0], target_revision[0]
            if old_anchor is not None and new_anchor is not None and old_anchor[:2] != new_anchor[:2]:
                result = dwa.check_measured_standoff(prediction, result, (goal, goal_error), config.stop_distance_m)
        if result.accepted and translating:
            fronts = self._new_person_fronts(check, objects, depth, objects_ms, now_ms, geometry)
            if self._person_front_too_close(prediction, fronts, target_geometry, target_view, config.stop_distance_m):
                result = replace(result, accepted=False, reason="target_standoff")
            elif memory_first_send and (not fronts or any(front is None for front in fronts)):
                return reject("target_missing")
        if result.accepted and bounds is not None and shadow is not None:
            poses = prediction.camera_poses if guard.footprint.mode == "camera_approx" else prediction.body_poses
            offset = prediction.camera_offset if guard.footprint.mode == "camera_approx" else prediction.body_offset
            _, _, allowances = motion._sample_allowance(prediction, math.hypot(*offset))
            spread = max(allowances, default=0.)
            room = local_path.RESOLUTION / 2
            reach = max(math.hypot(*point) for point in view.source_points(np.asarray(poses)[:, :2])) + spread + room
            # Check the actual delivery/integration tube and reserve separate
            # room for final pose reconciliation. A tube wider than half a
            # cell can still be entirely inside measured, unobstructed space.
            padding = spread + room + view.error(reach)
            if not policy_mod.dwa_trace_visible(poses, shadow, view, padding_m=padding):
                result = replace(result, accepted=False, reason="occluded_prefix")
        if not result.accepted:
            diagnostics["reason"] = result.reason
            return obs_ms, deadline, False, check
        constraint = check.planning_guard.repair_constraint if recovery_points else None
        if constraint is not None:
            f, r, df, dr, sign = constraint
            pivot_transform = transform.at_pivot(geometry.pivot, source_pivot=check.geometry.pivot)
            start, end = pivot_transform.points(((f, r), (f+df, r+dr)))
            side = (*start, *(end-start), sign)
            side_errors = (dwa.route_side_position_errors(prediction, pivot_transform, planned.route_error)
                           if bounds is not None else None)
            if (not dwa.poses_on_route_side(prediction.body_poses, prediction.body_offset, side, errors=side_errors)
                    or (bounds is not None and straight and not local_path.on_route_side(
                        ((0., 0.), (prediction.travel_bound_m, 0.)), side, require_entry=False))):
                return reject("off_route")
        if recovery_points and dwa.recovery_progress(registered_points, prediction, guard.footprint.half_width,
                straight_entry=planned.straight_entry, route_error=progress_error, bounded=bounds is not None,
                origin_error=feedback_room or 0.,
                origin_translation_error=(_sweep_translation_room(prediction, guard.footprint,
                    (measured, previous, command, *(bounds or ())), feedback_room or 0.) if speed_only else 0.),
                heading_error=(prediction.delay_yaw_error + 2 * admission * max(abs(rate[2]) for rate in twists)
                               if bounds is not None and standing else 0.)) is None:
            return reject("insufficient_progress")
        if shadow is not None:
            poses = prediction.camera_poses if guard.footprint.mode == "camera_approx" else prediction.body_poses
            if not policy_mod.dwa_trace_visible(poses, shadow, view):
                diagnostics["reason"] = "occluded_prefix"
                return obs_ms, deadline, False, check
        if check_outgoing:
            return obs_ms, deadline, True, check
        newer_guard = replace(guard, checked_ms=now_ms, deadline_ms=deadline, prediction_horizon_s=hold,
                              pose=current, goal=goal, goal_error=goal_error, measured=measured,
                              previous=previous, observed=occupied, remembered=remembered,
                              measured_target=front_constraint, trace=prediction, check=result)
        evidence = self._sweep_evidence(newer_guard, diagnostics.get("visual_command", values), depth, geometry, view, boundary)
        if evidence is not None and prediction.initial_body_bounds is not None and shadow is not None:
            evidence = replace(evidence, room=min(evidence.room, local_path.RESOLUTION / 2))
        newer = replace(check, sweep_evidence=evidence,
                        range_revision=pair.revision if live_point is not None and pair is not None else check.range_revision,
                        range_pair=pair if live_point is not None and pair is not None else check.range_pair,
                        range_grid_point=tuple(point) if live_point is not None else check.range_grid_point,
                        target_ms=(pair.observation_ms if live_point is not None and depth.get("compensation") is not None
                                   else target_ms if refresh_target else check.target_ms),
                        geometry=geometry, motion_guard=newer_guard, frame_id=depth["frame_id"],
                        source_id=source, feedback_source=feedback, feedback_ms=odom_ms, depth_ms=depth_ms,
                        input_revision=revision, target_revision=target_revision, memory_revision=memory_revision,
                        target_source=target_source if live_point is not None or range_pending or guard.probe_region else check.target_source,
                        target_receipt_ms=(objects_ms if guard.probe_region or (live_point is not None or range_pending) and
                                           (target_source is None or target_source != check.target_source)
                                            else check.target_receipt_ms),
                        target_capture_ms=pair.capture_ms if live_point is not None else check.target_capture_ms,
                        target_source_ms=sample.get("capture_ms") if live_point is not None else check.target_source_ms,
                        target_detection=(objects_ms, revision[2]) if live_point is not None else check.target_detection,
                        front_required=check.front_required if target_pending else front_required,
                        guard_horizon_s=prediction.duration, forward_feedback_room_m=feedback_room,
                        bearing_only=range_pending)
        return obs_ms, deadline, True, newer

    def _new_observation_after_duplicate(self, check, depth, odom, objects_ms, latest, now_ms):
        """Recover a slow first plan only with a newly measured, associated detection."""
        guard = check.planning_guard
        track, anchor = self._state.tracker.track, self._state.goal_anchor
        source = observation_source(latest[0])
        if (guard is None or guard.probe_region or guard.association is not None or track is None
                or not track.observed or track.accepted_detection or not track.navigation_range_known
                or track.generation != guard.generation or track.source is None or check.target_source != track.source
                or (anchor is not None and (anchor.generation != track.generation or anchor.target_missing))
                or source is None or source <= track.source or not objects_ms < latest[3] <= now_ms):
            return None
        measured = policy_mod.target_body_pose(guard.checked_ms, odom, guard.measured, depth.get("obstacle_capture_pose"))
        guard = replace(guard, association=track.snapshot(guard.checked_ms), association_pose=measured)
        sample, _ = paired_inputs((latest[1] or {}).get("target_observation"), self._config, now_ms)
        fix = track.measured_point
        if sample is None or fix is None or fix.observation_ms is None:
            return None
        return replace(check, planning_guard=guard, motion_guard=guard, target_receipt_ms=objects_ms,
                       target_ms=fix.observation_ms, renewable=True)

    def _recheck_forward_with_feedback(self, check, values, max_age, now_ms, **options):
        """Give an overtaken direct sweep the same bounded retry as route motion."""
        owner = self._publication_owner()
        window = self._recent_feedback_window(now_ms) if check.motion_guard is None else 0
        checked = self._recheck_forward(check, values, max_age, now_ms,
                                        feedback_window_ms=window, **options)
        if owner != self._publication_owner():
            return None
        if checked is None or not checked[2]:
            return checked
        authority = checked[3]
        physical = authority.direct_sweep
        if physical is None:
            return checked
        latest = self._observation_snapshot(with_capture_timing=True)
        now_ms = int(time.time() * 1000)
        outgoing = tuple(authority.direct_values or values)
        proof, reason = self._reconcile_motion_proof(
            physical, latest, outgoing, now_ms=now_ms, deadline_at=authority.admission_deadline_at)
        if proof is not None:
            return (*checked[:3], replace(authority, direct_sweep=proof))
        if reason not in ("no_feedback", "feedback_and_scene_changed"):
            return checked
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        observed = self._renewal_feedback_window(physical, latest, now_ms, gap)
        if not observed or owner != self._publication_owner():
            return checked
        self._remember_feedback_window(observed, now_ms, owner[:3])
        retry = dict(options, snapshot=latest, allow_same_depth=True, recheck_feedback=True,
                     changed_command=True, renew=False, refresh_direct=False,
                     admission_deadline_ms=checked[1])
        retried = self._recheck_forward(authority, outgoing, max_age, now_ms,
            feedback_window_ms=max(window, observed), **retry)
        if (owner == self._publication_owner() and retried is not None and retried[2]
                and retried[3].direct_sweep is not None):
            # The retry may itself be slower. Retain only its observed duration;
            # the final writer still validates this exact stopped interval.
            latest = self._observation_snapshot(with_capture_timing=True)
            now_ms = int(time.time() * 1000)
            observed = self._renewal_feedback_window(retried[3].direct_sweep, latest, now_ms, gap)
            self._remember_feedback_window(observed, now_ms, owner[:3])
        return retried

    def _recheck_forward(self, check, values, max_age, now_ms, *, allow_same_depth=False,
                         snapshot=None, diagnostics=None, renew=True, handoff_deadline_ms=None,
                         refresh_direct=False, recheck_feedback=False, command_only=False, changed_command=False,
                         planned_end_ms=None, feedback_window_ms=0, admission_deadline_ms=None):
        """Try the short motion against current depth and feedback without retiming either."""
        started = time.monotonic()
        config = self._config
        if check.motion_guard is not None:
            if snapshot is None:
                snapshot = self._observation_snapshot(with_capture_timing=True)
            return self._recheck_dwa_motion(check, values, max_age, now_ms, snapshot,
                                            renew=renew, diagnostics=diagnostics if diagnostics is not None else {},
                                            handoff_deadline_ms=handoff_deadline_ms,
                                            feedback_window_ms=feedback_window_ms)
        if (check.range_revision in self._superseded_pair_revisions
                or any(token in self._superseded_pair_revisions for token in check.prior_range_revisions)):
            return None
        if check.direct_values is not None and check.direct_values != tuple(values):
            check = replace(check, direct_values=None, direct_sweep=None)
        distance_ms = check.target_ms or check.checked_ms
        target_age = min(max_age, config.max_obs_age_ms)
        objects, depth, odom, receipt = (self._observation_snapshot(with_capture_timing=True)
                                        if snapshot is None else snapshot)
        if not refresh_direct and not distance_ms <= now_ms < self._visual_deadline(depth, distance_ms, target_age):
            return None
        if check is not None and check.source_key != (depth or {}).get("source_key"):
            return None
        if depth is None or depth.get("capture_invalid") or depth.get("map") is None:
            return None
        revision = _motion_inputs(objects, depth, odom)
        if check.direct_association is not None and check.input_revision is not None:
            previous, latest = check.input_revision[2], revision[2]
            if (previous and latest and previous[0] == latest[0] and previous[1] is not latest[1]):
                # The original detector's geometry changed. A new obstacle
                # sweep cannot repair the distance used to select this tuple.
                return None
        source = depth.get("source_stamp_ns")
        feedback = (odom or {}).get("source_sample_id")
        same_depth = (allow_same_depth and depth["frame_id"] == check.frame_id
                      and source is not None and source == check.source_id
                      and feedback is not None and check.feedback_source is not None
                      and (feedback > check.feedback_source or (
                          recheck_feedback and feedback == check.feedback_source)))
        if changed_command and depth["frame_id"] == check.frame_id and source == check.source_id:
            # This is a new full check of the same exposure at its original age,
            # including receipt-only devices. It buys no new sensor lifetime.
            same_depth = True
        if (not same_depth and (depth["frame_id"] <= check.frame_id
                                or (check.source_id is not None and (source or 0) <= check.source_id))):
            return None
        geometry = check.geometry
        mount = depth.get("body_from_optical")
        if mount is not None and mount[0, 2] < .75:
            return None
        if check.mount_frame is not None:
            capture_pose = depth.get("obstacle_capture_pose")
            pose = (odom or {}).get("obstacle_pose") or (odom or {}).get("motion_pose")
            if mount is None or capture_pose is None or pose is None or capture_pose.frame != check.mount_frame or (
                    pose.frame != check.mount_frame):
                return None
            geometry = replace(geometry, base_from_optical=mount)
        depth_ms = depth_mod.observation_ms(depth)
        measured = odom_mod.planar_feedback(odom)
        received_ms = (odom or {}).get("received_ms")
        odom_ms, feedback_source = None, None
        if command_only:
            if check.memory_revision is not None and not _same_sweep_memory(
                    check.memory_revision, policy_mod.dwa_memory_revision(self._state.active_scan, now_ms), now_ms):
                if diagnostics is not None:
                    diagnostics["reason"] = "coverage_lost"
                return None
            measured = self._wire_twist
            if measured is None or check.mount_frame is not None:
                return None
        else:
            if measured is None or received_ms is None:
                return None
            odom_ms = min(received_ms, odom.get("speed_observation_ms", odom.get("stamp_ms", received_ms)))
            feedback_source = odom.get("source_sample_id")
            if check.feedback_source is not None and feedback_source is not None:
                if feedback_source < check.feedback_source:
                    return None
                if feedback_source == check.feedback_source and check.feedback_ms is not None:
                    odom_ms = min(odom_ms, check.feedback_ms)
        if refresh_direct and check.direct_association is not None:
            association, pose = check.direct_association
            pair = depth.get("target_observation")
            sample, _ = paired_inputs(pair, config, now_ms)
            source = observation_source(objects)
            if (source is not None and source > check.target_source and distance_ms < receipt <= now_ms
                    and now_ms - receipt < target_age
                    and not any(target_objects(objects, check.target, config))):
                if diagnostics is not None:
                    diagnostics["reason"] = "target_missing"
                return None
            track = self._state.tracker.track
            if (source is not None and source > check.target_source and distance_ms < receipt <= now_ms
                    and now_ms - receipt < target_age
                    and sample is not None and pair.observation_ms > distance_ms
                    and track is not None and track.observed and track.generation == association.generation
                    and (track.latest_source is None or source >= track.latest_source)
                    and self._state.reacquire_generation is None and not _feedback_pose_jump(
                        check.input_revision, _motion_inputs(objects, depth, odom), config.max_feedback_gap_ms, config)):
                capture = pair.depth_observation_ms
                current = (policy_mod.target_body_pose(capture, odom, measured, sample.get("obstacle_capture_pose"))
                           if sample.get("capture_ms") is not None else None)
                if pose is not None and current is not None and pose.frame != current.frame:
                    return None
                elapsed = max(0., (capture - association.reference_ms) / 1000)
                delta = policy_mod.target_body_delta(pose, association.reference_ms, capture, odom, measured, current)
                if delta is None:
                    return None
                match = match_observation(association, objects, depth, target_observation=depth.get("target_observation"),
                                          ego_motion=delta, elapsed_s=elapsed,
                                          target=check.target, config=replace(config, scan_geometry=geometry))
                if match is not None:
                    bearing = math.atan2(-match.point[1], match.point[0]) / config.half_fov_rad
                    cap = config.vx_max * policy_mod._alignment_scale(bearing, config)
                    if values[0] > cap + 1e-9:
                        (moving_floor, _), _ = policy_mod._local_velocity_limits(config, 1.)
                        deadband = self._deadband_for(values)
                        floor = max(moving_floor, deadband[0] if deadband is not None else 0.)
                        if any(values[1:5]) or cap <= 0. or cap < floor:
                            return None
                        requested = [cap, *values[1:]]
                        shaped = self._shape_command(requested, self._wire_twist or check.previous_twist)
                        if not 0. < shaped[0] <= cap or any(shaped[1:5]):
                            if diagnostics is not None:
                                diagnostics["reason"] = "direct_target_cap_unreachable"
                            return None
                        check = replace(check, direct_values=tuple(shaped))
                    prior_tokens, prior_deadline = (), None
                    if check.distance_m < match.range_m:
                        prior_deadline = check.prior_range_deadline_ms or self._visual_deadline(depth, distance_ms, target_age)
                    if prior_deadline is not None and check.range_revision is not None:
                        prior_tokens = tuple(dict.fromkeys((*check.prior_range_revisions, check.range_revision)))
                    distance_ms = pair.observation_ms
                    target_point = match.standoff_point or match.point
                    point = local_path.horizontal_target_in_grid(geometry, target_point[0], -target_point[1])
                    check = replace(check, input_revision=revision, range_revision=pair.revision, range_pair=pair,
                                    range_grid_point=tuple(point),
                                    prior_range_revisions=prior_tokens,
                                    prior_range_deadline_ms=min(prior_deadline or math.inf, self._visual_deadline(depth, distance_ms, target_age)),
                                    target_ms=distance_ms, target_receipt_ms=receipt, target_source=source,
                                    target_capture_ms=pair.capture_ms, target_source_ms=sample.get("capture_ms"),
                                    distance_m=min(check.distance_m, match.range_m))
        target_deadline = min(self._visual_deadline(depth, distance_ms, target_age), check.prior_range_deadline_ms or math.inf)
        stamps = (distance_ms, depth_ms) if command_only else (distance_ms, depth_ms, odom_ms)
        obs_ms = min(stamps)
        deadline = min(target_deadline, self._visual_deadline(depth, depth_ms, config.depth_age_limit_ms), self._visual_deadline(depth, obs_ms, max_age))
        if command_only and handoff_deadline_ms is not None:
            deadline = min(deadline, handoff_deadline_ms)
        elif not command_only:
            if planned_end_ms is not None and not any(k in odom for k in ("speed_observation_ms", "received_speed_ms", "stamp_ms")):
                # The initial policy packet already has its admission window.
                # Cover that exact window on this identical legacy-odometry
                # snapshot, including the watchdog and full braking tail.
                deadline = min(deadline, planned_end_ms)
            else:
                deadline = min(deadline, odom_ms + min(self._odom_max_age_ms, config.max_feedback_gap_ms))
        if admission_deadline_ms is not None:
            deadline = min(deadline, admission_deadline_ms)
        deadline = int(deadline)
        if not max(stamps) <= now_ms < deadline:
            return None
        occupied = check.occupied if same_depth and check.mount_frame is None else None
        if occupied is None:
            grid = local_path.project_observation(depth, geometry, require_valid_depth=True,
                                                  check_free_space=False)
            if grid is None:
                return None
            occupied = grid[1]
        clear = True
        proposed = check.direct_values or values
        command = tuple(proposed[i] for i in (0, 1, 5))
        if command_only:
            speeds = (measured, check.previous_twist, command)
            if self._wire_twist is not None:
                speeds += (self._wire_twist,)
            speed = max(math.hypot(vx, vy) for vx, vy, _ in speeds)
            range_ms = min(distance_ms, check.target_source_ms or check.target_capture_ms or distance_ms)
            travel = speed * ((deadline - range_ms + config.watchdog_ms + 50) / 1000)
            travel += speed ** 2 / (2 * config.motion_braking[0])
            if travel > check.distance_m - config.stop_distance_m:
                if diagnostics is not None:
                    diagnostics["reason"] = "target_standoff"
                return None
            ahead = policy_mod.projected_forward_clearance(occupied, geometry, config)
            delayed_travel = speed * (depth_ms - depth.get("obstacle_driver_ms", depth_ms)) / 1000
            clear = not (ahead is not None and ahead + policy_mod.FORWARD_CLEARANCE_MARGIN_M < check.distance_m
                         and ahead <= policy_mod.forward_stop_line(config, speed) + delayed_travel)
        elif changed_command or check.direct_association is not None or not same_depth:
            previous = self._wire_twist or check.previous_twist
            bounds = None
            if feedback_window_ms:
                window = min(feedback_window_ms, deadline - now_ms)
                measurements = self._renewal_measurements(odom.get("velocity_history", ()), window)
                if measurements is None:
                    if diagnostics is not None:
                        diagnostics["reason"] = "no_feedback"
                    return None
                observed, uncertainty, crossing = measurements
                bounds = self._renewal_rate_bounds(measured, previous, command, window,
                    samples=observed, uncertainty=uncertainty, crossing=crossing)
            rates = measured, previous, command, *(bounds or ())
            scan = self._freeze_motion_scan()
            memory = policy_mod.dwa_memory_revision(scan, now_ms)
            sources = policy_mod.dwa_scene_sources(scan, now_ms, odom)
            reference = policy_mod.dwa_pose_reference(sources, odom)
            current_pose = policy_mod.dwa_grid_pose(sources, geometry, now_ms, odom)

            def registration(stamp, capture=None, *, grid_pose=None):
                pose = grid_pose or policy_mod.dwa_grid_pose(scan, geometry, stamp, odom, capture=capture)
                return policy_mod.dwa_registration(pose, current_pose, stamp, now_ms,
                                                   geometry, rates, reference=reference)

            try:
                view = policy_mod.dwa_compensated_view(depth, geometry, current_pose, now_ms, rates,
                            registration(*policy_mod.dwa_depth_origin(depth, depth_ms)))
                layers = policy_mod.dwa_depth_layers(depth, occupied, depth_ms, view, registration, config)
                if config.use_obstacle_history and sources.views and sources.current_frame:
                    observed, remembered = policy_mod.dwa_obstacles(scan, sources, geometry, registration)
                    layers += observed
                else:
                    remembered = policy_mod.dwa_remembered(sources, registration)
            except policy_mod.DwaFrameMismatch:
                return None
            admission = min(self._ttl_ms, deadline - now_ms) / 1000
            trace, footprint, result = policy_mod.direct_stopping_sweep(
                config, geometry, measured, previous, command, admission, remembered=remembered,
                occupied=layers + policy_mod.dwa_front_flank_guard(depth, config, geometry, now_ms),
                initial_bounds=bounds)
            clear = result.accepted
            if clear:
                physical = self._physical_wire_check(check, (objects, depth, odom, receipt), now_ms, deadline,
                    trace, result, footprint, measured, previous, geometry, view, False, None, sources, memory)
                if physical.sweep_evidence is not None:
                    evidence = replace(physical.sweep_evidence, deadline_at=started + (deadline-now_ms)/1000)
                    physical = replace(physical, sweep_evidence=evidence)
                check = replace(check, direct_values=tuple(proposed), direct_sweep=physical,
                                memory_revision=physical.memory_revision)
            if diagnostics is not None and not clear:
                diagnostics["reason"] = result.reason
        newer = replace(check, admission_deadline_at=started + (deadline-now_ms)/1000,
                        input_revision=revision, geometry=geometry, frame_id=depth["frame_id"],
                        source_id=depth.get("source_stamp_ns"), feedback_source=feedback_source, feedback_ms=odom_ms, occupied=occupied)
        return obs_ms, deadline, clear, newer

    def _fit_compensated_direct(self, check, values, max_age, now_ms, snapshot, raw_ms):
        """Select a legal forward speed whose complete stop remains in the registered observations."""
        floor, _ = policy_mod._local_velocity_limits(self._config, 1.)[0]
        tried = set()
        for scale in dwa.ROUTE_SPEED_SCALES:
            command = list(values)
            command[0] = max(floor, command[0] * scale)
            command = self._shape_command(command, self._wire_twist or check.previous_twist)
            if tuple(command) in tried or not 0. < command[0] <= values[0]:
                continue
            tried.add(tuple(command))
            checked = self._recheck_forward(check, command, max_age, now_ms, snapshot=snapshot,
                allow_same_depth=True, recheck_feedback=True, changed_command=True,
                admission_deadline_ms=now_ms + self._ttl_ms)
            if checked is None or not checked[2]:
                continue
            obs_ms, deadline, _, proposed = checked
            packet = dict(values=command, stamp_ms=now_ms, ttl_ms=deadline-now_ms, obs_stamp_ms=min(raw_ms, obs_ms))
            if self._wire_state_evidence(packet, proposed.direct_sweep, snapshot, deadline) is not None:
                return command, proposed, deadline
        return None

    def _plan_camera_successor(self, check, values, max_age, now_ms, *, snapshot=None):
        """Plan a new camera arc when the earlier snapshot has already expired."""
        if check is None or check.mount_frame is not None:
            return None
        passage = check.camera_passage
        corner = passage is not None and passage.corridor_corner
        if check.direct_association is None and not corner:
            return None
        objects, depth, odom, receipt = (self._observation_snapshot(with_capture_timing=True)
                                        if snapshot is None else snapshot)
        source = observation_source(objects)
        if check is not None and check.source_key != (depth or {}).get("source_key"):
            return None
        if (depth is None or depth.get("capture_invalid") or odom is not None
                or (depth.get("body_mount_required") and self._state.use_body_mount is not False)
                or depth["frame_id"] <= check.frame_id):
            return None
        config = self._config
        capture = depth.get("capture_ms") or depth["frame_id"]
        geometry = check.geometry
        pair = depth.get("target_observation")
        sample, _ = paired_inputs(pair, config, now_ms)
        match = None
        if (sample is not None and check.direct_association is not None and check.target_receipt_ms < receipt <= now_ms
                and (check.target_source is None or (source is not None and source > check.target_source))):
            association, _ = check.direct_association
            match = match_observation(association, objects, depth, target_observation=depth.get("target_observation"),
                                          ego_motion=(0., 0., 0.),
                                      elapsed_s=(pair.depth_observation_ms - association.reference_ms) / 1000,
                                      target=check.target, config=replace(config, scan_geometry=geometry),
                                      original_receipt=False)
        corner_only = match is None and corner and not any(target_objects(objects, check.target, config))
        if match is None and not corner_only:
            return None
        depth_ms = depth_mod.observation_ms(depth)
        obs_ms = depth_ms if corner_only else min(depth_ms, pair.observation_ms)
        deadline = int(min(now_ms + self._ttl_ms, self._visual_deadline(depth, obs_ms, max_age), self._visual_deadline(depth, depth_ms, config.depth_age_limit_ms)))
        if sample is not None:
            deadline = min(deadline, pair.state_deadline_ms(min(config.max_obs_age_ms, config.depth_age_limit_ms)))
        if not depth_ms <= now_ms < deadline:
            return None
        grid = local_path.project_observation(depth, geometry, require_valid_depth=True, check_free_space=False)
        if grid is None:
            return None
        goal = None if corner_only else local_path.horizontal_target_in_grid(geometry, match.point[0], -match.point[1])
        previous = self._wire_twist or check.previous_twist
        occupied = policy_mod.camera_arc_obstacles(
            depth, config, geometry, now_ms, grid[1], previous, self._state.command_tail)
        proof = replace(check, previous_twist=previous, frame_id=depth["frame_id"], source_id=depth.get("source_stamp_ns"),
                        depth_ms=depth_ms, target_ms=0 if corner_only else pair.observation_ms, target_receipt_ms=receipt,
                        target_source=source, distance_m=None if corner_only else match.range_m,
                        input_revision=_motion_inputs(objects, depth, odom))
        if passage is not None:
            route = passage.register(config, geometry, grid[1], capture,
                                     previous=previous, residual=self._state.command_tail)
            if route is not None:
                command = policy_mod.camera_route_command(
                    route, config, goal, policy_mod.passing_speed_limit(depth, config, now_ms, config.vx_max),
                    previous, self._state.command_tail,
                    (deadline - now_ms) / 1000, occupied=occupied, require_turn=False)
                if command is not None:
                    vx, vy, wz = command
                    candidate = [vx, vy, 0., 0., 0., wz]
                    if policy_mod.apply_deadband(candidate, self._deadband_for(candidate)) == candidate:
                        proof = replace(proof,
                                        camera_passage=(passage.advance(config, route, grid[1], capture,
                                                                       corner_only=corner_only)
                                                        if passage.corridor_corner else
                                                        replace(passage, route=route, occupied=grid[1], capture_ms=capture)))
                        return obs_ms, deadline, proof, candidate
        if corner_only:
            return None
        for scale in (1., .75):
            candidate = [value * scale for value in values]
            if policy_mod.apply_deadband(candidate, self._deadband_for(candidate)) != candidate:
                continue
            command = tuple(candidate[i] for i in (0, 1, 5))
            if policy_mod.camera_arc_clear(geometry, config, command, previous,
                                           self._state.command_tail, (deadline - now_ms) / 1000, occupied=occupied):
                return obs_ms, deadline, proof, candidate
        return None

    def next_command(self):
        """One tick of the policy, as a message or None.

        Public and ROS-free so the whole decision path — including the sequence
        numbers and the two timestamps — is testable without a node.
        """
        self._staged_forward_check = None
        self._staged_diagnostic = None
        self._staged_dwa_command = None
        tick = time.monotonic()
        control_period_s = 1.0 / self._rate_hz
        previous_tick = self._last_tick
        dt = tick - previous_tick if previous_tick else control_period_s
        self._last_tick = tick
        with self._output_lock:
            started, deadline = self._command_window
            outgoing_arc = self._scheduled_command
            self._state.published_dwa_route = None
            self._state.published_camera_passage = None
            if (outgoing_arc is not None and outgoing_arc.sent and tick < outgoing_arc.expires_at
                    and outgoing_arc.forward_check is not None and self._wire_moving
                    and outgoing_arc.forward_check.straight_handoff is not None):
                # Remember the handoff for this target even through a brief stop.
                self._state.published_straight_handoff = outgoing_arc.forward_check.straight_handoff
            if (outgoing_arc is not None and outgoing_arc.sent and tick < outgoing_arc.expires_at
                    and outgoing_arc.camera_arc_end_ms is not None and outgoing_arc.forward_check is not None):
                self._state.published_camera_passage = outgoing_arc.forward_check.camera_passage
            if (outgoing_arc is not None and outgoing_arc.sent and tick < outgoing_arc.expires_at
                    and self._continuing_dwa_output(outgoing_arc.dwa_origin)):
                accepted = outgoing_arc.dwa_origin.acceptance
                if accepted.route_points and accepted.motion_guard.pose is not None:
                    self._state.published_dwa_route = accepted
            committed = self._state.committed_route
            track = self._state.tracker.track
            if (self._state.published_dwa_route is None and committed is not None
                    and (committed.locks_detour or self._state.dwa_trace.get("wait_for_committed_route")
                         or (self._state.target == "person" and track is not None
                             and (not track.observed or not track.navigation_range_known)
                             and committed.motion_guard is not None and track.generation == committed.motion_guard.generation))):
                self._state.published_dwa_route = committed
            if self._config.local_controller == "dwa" and self._wire_twist is not None:
                # A preview or an expired candidate did not change the chassis
                # request. Sweep handoff from what was actually published.
                self._state.commanded = self._wire_twist
                self._state.commanded_vx = self._wire_twist[0]
            self._state.dwa_handoff_yaw_step = (
                self._config.handoff_yaw_slew * control_period_s
                if self._wire_moving and tick < deadline else 0.)
        coverage = max(0., min(tick, deadline) - max(previous_tick or tick, started))

        objects, depth, odom, objects_ms = self._observation_snapshot(
            with_capture_timing=self._config.local_planning or self._config.local_controller == "dwa")
        max_age = ((self._descriptor or {}).get("rate") or {}).get("max_obs_age_ms")
        bounded_age = type(max_age) in (int, float) and 0 < max_age < math.inf
        frame_ms = depth_mod.observation_ms(depth)
        if bounded_age and frame_ms is not None and depth.get("control_ms", frame_ms) >= self._visual_deadline(depth, frame_ms, max_age):
            depth["capture_invalid"] = True
        input_revision, selection_constraints, admission_ms = None, None, 0
        dwa_time_left = None
        epoch, action_id = self._output_epoch, self._acp_action_id
        if self._config.local_controller == "dwa":
            input_revision = _motion_inputs(objects, depth, odom)
            selection_constraints = self._dwa_constraints()
            planning_ms = (depth or {}).get("control_ms") or int(time.time() * 1000)
            capture = frame_ms or planning_ms
            feedback = (odom or {}).get("received_ms") or planning_ms
            feedback = min(feedback, (odom or {}).get("speed_observation_ms", (odom or {}).get("stamp_ms", feedback)))
            admission_deadline = min(planning_ms + self._ttl_ms, self._visual_deadline(depth, capture, self._config.depth_age_limit_ms))
            if odom is not None or self._config.odom_expected:
                admission_deadline = min(admission_deadline,
                                         feedback + min(self._odom_max_age_ms, self._config.max_feedback_gap_ms))
            if bounded_age or (odom is None and not self._config.odom_expected):
                planning_age = max_age if bounded_age else self._config.max_obs_age_ms
                corner = (self._state.published_dwa_route is not None and self._state.published_dwa_route.corridor_corner
                          or self._state.published_camera_passage is not None
                          and self._state.published_camera_passage.corridor_corner)
                pair = (depth or {}).get("target_observation")
                target_stamp = pair.observation_ms if pair is not None and pair.observation_ms is not None else (objects_ms if objects and objects_ms else planning_ms)
                if corner and not any(target_objects(objects, self._state.target, self._config)):
                    target_stamp = planning_ms
                admission_deadline = min(admission_deadline, feedback + planning_age, self._visual_deadline(depth, target_stamp, planning_age),
                                         self._visual_deadline(depth, capture, planning_age))
                if (depth and (depth.get("receipt_timed") or depth.get("capture_ms")) and not depth.get("capture_invalid")
                        and admission_deadline > planning_ms):
                    # Leave part of a tick for first-write validation and publishing.
                    reserve_s = min(control_period_s / 4, (admission_deadline - planning_ms) / 4000)
                    cutoff = time.monotonic() + (admission_deadline / 1000 - time.time()) - reserve_s
                    dwa_time_left = lambda: cutoff - time.monotonic()
            admission_ms = max(0, int(admission_deadline - planning_ms))
        previous_twist = self._state.commanded
        was_moving = any(previous_twist)
        previous_scan = self._state.active_scan
        had_scan_motion = (previous_scan.active or previous_scan.advance_m is not None
                           or self._state.detour_leg is not None)
        issued_yaw = previous_scan.issued_yaw
        previous_turn_stop_ms = previous_scan.turn_stop_ms
        previous_turn_deadline = previous_scan.turn_until_ms
        idle_for_s = self._state.idle_for_s
        scan_guarded = previous_scan.active or bool(previous_scan.result_frame)
        was_searching = (self._config.local_planning and self._last_decision is not None
                         and self._last_decision.status == policy_mod.SEARCHING)
        wire_check = self._wire_forward_check
        if (wire_check is not None and wire_check.range_pair is not None and depth is not None
                and depth.get("compensation") is not None and wire_check.source_key == depth.get("source_key")
                and not any(target_objects(objects, self._state.target, self._config))):
            with self._obs_lock:
                retained = self._compensated_pair(wire_check.range_pair, planning_ms)
            if retained is not None:
                depth = dict(depth, coasting_pair=retained)
        decision = policy_mod.step(detections=objects, target_observation=(depth or {}).get("target_observation"), depth=depth, odom=odom,
                                   config=self._config, state=self._state,
                                   dt=dt, control_period_s=control_period_s, command_dt_s=coverage,
                                   command_interrupted=bool(deadline and tick > deadline), dwa_admission_ms=admission_ms,
                                   objects_ms=objects_ms, dwa_time_left=dwa_time_left)
        now = time.time()
        scan = self._state.active_scan
        self._last_decision = decision
        if decision.predicted_search:
            continuing_turn = (was_searching and outgoing_arc is not None and outgoing_arc.sent
                    and outgoing_arc.turn is None and outgoing_arc.dwa_origin is None
                    and outgoing_arc.expires_at > time.monotonic()
                    and outgoing_arc.message["values"] == decision.values)
            # Keep the existing lease for an isolated miss. A longer gap can
            # admit only the same yaw, swept again against the latest depth.
            if continuing_turn and decision.hold_search:
                return None
            if not continuing_turn:
                decision.hold_search = decision.predicted_search = False
                decision.values = [0.] * ACTION_DIM
                decision.status, decision.reason = policy_mod.AVOIDING, "原地搜索：上一条转向窗口已结束"
                self._state.search_feedback_ms = None
                self._state.commanded = (0., 0., 0.)
                return self._command_message(decision.values, now, int(now * 1000))
        if (self._command_timer is not None and self._config.local_planning
                and decision.status == policy_mod.BLIND
                and (depth is None or depth.get("capture_invalid"))):
            # A missing observation can't authorize a new packet. The
            # publisher still owns any previously admitted command window.
            decision.reason = policy_mod.DEPTH_CAPTURE_STALE
            if not decision.publishes:
                if deadline > tick:
                    self._state.commanded = previous_twist
                return None
        origin = (self._dwa_origin(decision.dwa_acceptance, selection_constraints, epoch, action_id, had_scan_motion)
                  if decision.dwa_acceptance is not None else None)
        if self._config.local_controller == "dwa":
            self._state.dwa_trace.update(target=self._state.target, action_id=self._acp_action_id)
        command_only = self._config.local_planning and self._state.motion_source == "command"
        if not decision.publishes:
            if origin is not None:
                self._veto_dwa(origin, "postcheck_veto")
            # An inconclusive planning tick leaves the already checked
            # command to the control timer and its existing watchdog.
            search_turn = was_searching and previous_twist[2] and not any(previous_twist[:2])
            quiet_dwa = (self._config.local_controller == "dwa"
                         and not search_turn
                         and decision.status not in (policy_mod.ARRIVED, policy_mod.FAILED))
            if quiet_dwa or (self._config.watchdog_ms <= 300
                    and not (scan_guarded or was_searching or command_only)) or not was_moving:
                if deadline > tick:
                    self._state.commanded = previous_twist
                return None
            self._command_window = (0., 0.)
            decision.values = [0.0] * ACTION_DIM
            message = self._command_message(decision.values, now, int(now * 1000))
            self._remember_decision(message, epoch, action_id)
            return message

        # Lift the command out of the robot's deadband, or drop it to zero. The
        # threshold comes from the downstream descriptor — it is a property of
        # the robot, and this policy should not know any robot's numbers.
        #
        # **Which threshold depends on what the command itself asks for.** Some
        # legged chassis declare a much smaller moving-yaw floor than their
        # standstill floor. Applying the standstill figure to a command that
        # also translates inflates a small correction and creates weaving.
        values = self._shape_command(decision.values, previous_twist)
        checked_search = self._config.local_planning and decision.status == policy_mod.SEARCHING
        if (values != decision.values and self._config.local_planning
                and (self._state.avoidance_yaw_override or scan_guarded or scan.active or checked_search)):
            values = decision.values = [0.] * ACTION_DIM
            decision.reason = "底盘速度死区会改变已检查的运动；保持停车"
        shaped_approach = bool(any(values) and self._config.local_planning and values != decision.values)
        now_ms = int(now * 1000)
        obs_ms = (now_ms if objects is None and self._state.goal_anchor is not None
                  else objects_ms or now_ms)
        pair = (depth or {}).get("target_observation")
        if pair is not None and pair.observation_ms is not None:
            obs_ms = min(obs_ms, pair.observation_ms)
        if (self._config.watchdog_ms > 300 or decision.status == policy_mod.BLIND or scan_guarded or scan.active
                or was_searching) and not any(values):
            # A hold applies now, even when the last input is about to expire.
            obs_ms = now_ms
        elif (self._config.local_planning and any(values)
                and depth is not None and depth.get("frame_id") is not None):
            obs_ms = min(obs_ms, depth_mod.observation_ms(depth, scan.single_depth_ms or depth["frame_id"]))
            motion_pose = (odom or {}).get("motion_pose")
            if motion_pose is not None and (scan.pose_origin is not None or not odom.get("velocity_history")):
                obs_ms = min(obs_ms, motion_pose.stamp_ms)
            if ((scan_guarded or checked_search or self._state.checked_prefix) and odom is not None
                    and not decision.predicted_search):
                stamp_key = "received_ms" if scan.receipt_only else "stamp_ms"
                obs_ms = min(obs_ms, odom.get(stamp_key, obs_ms))
                if scan.current_frame:
                    obs_ms = min(obs_ms, scan.current_frame)
        camera_arc = self._state.camera_arc_selected
        if camera_arc and not bounded_age:
            max_age, bounded_age = self._config.max_obs_age_ms, True
        stale = (self._config.local_planning and any(values)
                 and bounded_age and now_ms >= self._visual_deadline(depth, obs_ms, max_age))
        prefix_deadline = None
        if self._state.checked_prefix and any(values):
            stamp_key = "received_ms" if scan.receipt_only else "stamp_ms"
            feedback_ms = (odom or {}).get(stamp_key, (odom or {}).get("received_ms"))
            depth_ms = depth_mod.observation_ms(depth, scan.current_frame)
            if feedback_ms is not None and depth_ms:
                prefix_deadline = min(feedback_ms + self._config.max_feedback_gap_ms,
                                      self._visual_deadline(depth, depth_ms, self._config.depth_age_limit_ms))
        # Only the actions consuming these measured inputs inherit their
        # original deadlines. A fresh protocol message cannot renew either.
        measured_deadlines = []
        if any(values) and self._config.local_planning and depth and depth.get("capture_ms") and not depth.get("receipt_timed"):
            measured_deadlines.append(self._visual_deadline(depth, depth["capture_ms"], self._config.depth_age_limit_ms))
        if any(values) and odom is not None and "speed_observation_ms" in odom:
            measured_deadlines.append(odom["speed_observation_ms"] + min(self._odom_max_age_ms, self._config.max_feedback_gap_ms))
        evidence_deadline = min(measured_deadlines, default=None)
        recheck_deadline = None
        recheck_blocked = False
        guard = origin.acceptance.motion_guard if origin else None
        corner_only = bool((guard is not None and guard.corner_only)
                           or (camera_arc and self._state.dwa_trace.get("corner_only")))
        if corner_only and depth is not None:
            obs_ms = min(depth_mod.observation_ms(depth),
                         (odom or {}).get("received_ms", now_ms), now_ms)
            stale = bounded_age and now_ms >= self._visual_deadline(depth, obs_ms, max_age)
        target_observed = (origin.acceptance.target_observed if origin is not None else
                           objects is not None and not corner_only)
        visual_probe = guard is not None and guard.probe_region
        straight_handoff = self._state.dwa_trace.get("straight_handoff")
        forward_check = (self._forward_check(replace(decision, values=values) if shaped_approach else decision,
                                             previous_twist, depth, odom,
                                             objects_ms if target_observed or visual_probe else 0,
                                             renewable=target_observed and bounded_age, input_revision=input_revision,
                                             target_source=observation_source(objects))
                         if (shaped_approach or origin is not None or camera_arc or straight_handoff
                             or (bounded_age and (objects is not None or corner_only)))
                         and (shaped_approach or values == decision.values) else None)
        config_age = self._config.max_obs_age_ms
        fit_direct = (origin is None and forward_check is not None and not camera_arc and not straight_handoff
                      and values[0] > 0. and not any(values[1:]) and depth.get("compensation") is not None
                      and obs_ms + min(config_age, self._config.depth_age_limit_ms) < now_ms + self._ttl_ms)
        if fit_direct:
            fit = self._fit_compensated_direct(forward_check, values, max_age if bounded_age else config_age,
                                               now_ms, (objects, depth, odom, objects_ms), obs_ms)
            if fit is None:
                if obs_ms + min(config_age, self._config.depth_age_limit_ms) <= now_ms:
                    values = decision.values = [0.] * ACTION_DIM
                    decision.status = policy_mod.AVOIDING
                    decision.reason = "延迟观测中的可见空间或目标间距不足以完成停车"
                    forward_check = None
                    obs_ms = now_ms
            else:
                fitted, forward_check, recheck_deadline = fit
                if fitted != values:
                    decision.reason += "，按已观测的停车空间减速"
                values = decision.values = fitted
        elif shaped_approach:
            checked = (self._recheck_forward(
                forward_check, values, max_age if bounded_age else self._config.max_obs_age_ms, now_ms,
                snapshot=(objects, depth, odom, objects_ms), allow_same_depth=True, recheck_feedback=True,
                changed_command=True) if forward_check is not None and origin is None else None)
            if checked is None or not checked[2]:
                values = decision.values = [0.] * ACTION_DIM
                decision.reason = "整形后的速度未通过完整停车扫掠"
                forward_check = None
            else:
                obs_ms, recheck_deadline, _, forward_check = checked
                decision.values = values
        if straight_handoff and forward_check is None and any(values):
            values = decision.values = [0.] * ACTION_DIM
            decision.status, decision.reason = policy_mod.AVOIDING, "直行缺少有效观测，保留原路线"
            obs_ms = now_ms
        if camera_arc and forward_check is not None:
            forward_check = replace(forward_check, target_receipt_ms=objects_ms)
        selected_arc = camera_arc or (origin is not None and bool(origin.acceptance.route_points))
        if (camera_arc or straight_handoff) and any(values):
            prefix_deadline = planning_ms + admission_ms
            if forward_check is not None and forward_check.target_capture_ms is not None:
                prefix_deadline = min(prefix_deadline, self._visual_deadline(depth, forward_check.target_capture_ms, self._config.depth_age_limit_ms))
        # An expired candidate has no executable arc. The planner can try
        # to form a fresh proof before handing any result to the publisher.
        route_deadline = (forward_check.motion_guard.deadline_ms if origin is not None
                          and origin.acceptance.route_points and forward_check is not None
                          and forward_check.motion_guard is not None else None)
        expired_route_proof = route_deadline is not None and now_ms >= route_deadline
        needs_refresh = (not selected_arc or (not camera_arc and (
            stale or expired_route_proof or (prefix_deadline is not None and now_ms >= prefix_deadline))))
        short_prefix = (prefix_deadline is not None
                        and prefix_deadline - now_ms <= 2000 * control_period_s)
        latest = None
        recheck = forward_check
        if (needs_refresh and bounded_age and short_prefix and origin is not None and not origin.acceptance.angle_controlled
                and forward_check is not None and not forward_check.renewable):
            latest = self._observation_snapshot(with_capture_timing=True)
            recheck = self._new_observation_after_duplicate(forward_check, depth, odom, objects_ms, latest, now_ms)
        if (needs_refresh and recheck is not None and recheck.renewable and bounded_age
                and (short_prefix or expired_route_proof or self._visual_deadline(depth, obs_ms, max_age) - now_ms < 1000 * control_period_s)):
            original_deadline = min(self._visual_deadline(depth, obs_ms, max_age), now_ms + self._ttl_ms)
            if prefix_deadline is not None:
                original_deadline = min(original_deadline, prefix_deadline)
            if expired_route_proof:
                original_deadline = min(original_deadline, route_deadline)
            recheck_diagnostics = {}
            if recheck is forward_check:
                refreshed = self._recheck_forward(recheck, values, max_age, now_ms, allow_same_depth=short_prefix,
                                                  diagnostics=recheck_diagnostics)
            else:
                refreshed = self._recheck_dwa_motion(recheck, values, max_age, now_ms, latest, renew=True,
                                                     diagnostics=recheck_diagnostics)
            now = time.time()
            now_ms = int(now * 1000)
            stale = now_ms >= self._visual_deadline(depth, obs_ms, max_age)
            if refreshed is not None and not refreshed[2]:
                recheck_blocked = True
            elif refreshed is not None and refreshed[0] <= now_ms < refreshed[1]:
                checked_obs_ms, checked_deadline, clear, newer = refreshed
                if (clear and checked_deadline > original_deadline and (recheck is forward_check or (
                        newer.target_ms == latest[3] and newer.target_source == observation_source(latest[0])))):
                    if recheck is not forward_check:
                        origin = replace(origin, acceptance=replace(origin.acceptance, motion_guard=newer.motion_guard))
                    obs_ms, recheck_deadline, forward_check = checked_obs_ms, checked_deadline, newer
                    recheck_note = "已用新深度复检" if newer.frame_id != depth["frame_id"] else "已用新反馈复检"
                    decision.reason = f"{decision.reason}，{recheck_note}"
                    stale = False
        expired_camera = camera_arc and any(values) and now_ms >= prefix_deadline
        continue_camera = (decision.reason == policy_mod.NO_LOCAL_ROUTE and outgoing_arc is not None
                           and outgoing_arc.camera_arc_end_ms is not None and outgoing_arc.sent
                           and outgoing_arc.successor is None and now_ms < outgoing_arc.expires_ms
                           and time.monotonic() < outgoing_arc.expires_at)
        if expired_camera or continue_camera:
            if continue_camera:
                check, command = outgoing_arc.forward_check, outgoing_arc.message["values"]
            else:
                check, command = forward_check, values
            candidate = self._plan_camera_successor(
                check, command, max_age if bounded_age else self._config.max_obs_age_ms, now_ms)
            now = time.time()
            now_ms = int(now * 1000)
            if candidate is not None and candidate[0] <= now_ms < candidate[1]:
                obs_ms, recheck_deadline, forward_check, values = candidate
                stale = False
                decision.values = values
                if continue_camera:
                    camera_arc = self._state.camera_arc_selected = True
                    decision.reason = "局部规划：沿已执行的曲率接续下一段"
        if (self._state.checked_prefix or camera_arc or straight_handoff) and any(values) and not stale and recheck_deadline is None:
            recheck_deadline = prefix_deadline
            if recheck_deadline is None or now_ms >= recheck_deadline:
                values = decision.values = [0.] * ACTION_DIM
                decision.reason = "局部规划：弧段所用深度或运动反馈已到期，停车"
                obs_ms = now_ms
                recheck_deadline = None
        buffered_turn = values[5] and scan.turn_until_ms and scan.buffered_turn
        if buffered_turn and not stale and not previous_turn_deadline and depth is not None:
            checked_ms = depth.get("control_ms")
            if checked_ms is not None and checked_ms <= now_ms < scan.turn_until_ms:
                # The first burst has not reached the wire. Give the checked
                # duration to the controller, with the original freshness cap.
                scan.turn_until_ms += now_ms - checked_ms
        if buffered_turn and not stale and type(max_age) in (int, float) and 0 < max_age < math.inf:
            scan.turn_until_ms = min(scan.turn_until_ms, int(self._visual_deadline(depth, obs_ms, max_age)))
        expired_turn = values[5] and scan.turn_until_ms and now_ms >= scan.turn_until_ms
        if buffered_turn:
            # A renewed command may not bridge an expiry that happened while
            # the planner was running, even with a fresh feedback snapshot.
            expired_turn = expired_turn or (scan is previous_scan and previous_turn_deadline
                                            and now_ms >= previous_turn_deadline)
        if expired_turn or stale or recheck_blocked:
            if scan is not previous_scan or not issued_yaw:
                scan.issued_yaw = False
            if expired_turn:
                scan.turn_until_ms = 0
                scan.turn_stop_ms = now_ms
                status, reason = policy_mod.AVOIDING, "主动观察：转向指令窗口已到期，停车等待新反馈"
            elif recheck_blocked:
                status, reason = policy_mod.AVOIDING, "局部规划：新深度复检发现扫掠区有障碍，停车等候重规划"
            else:
                status = policy_mod.BLIND
                reason = f"规划完成时观测已到期（{now_ms - obs_ms} ms ≥ {max_age:g} ms）；停车"
                depth_timing = depth or {}
                log.info("navi expired observation: depth_stamp_ns=%s depth_received_ms=%s "
                         "planning_started_ms=%s planning_finished_ms=%d observation_ms=%d",
                         depth_timing.get("source_stamp_ns"), depth_timing.get("frame_id"),
                         depth_timing.get("control_ms"), now_ms, obs_ms)
                if scan.active and scan.receipt_only and not scan.command_only:
                    if scan.buffered_turn and obs_ms == depth_mod.observation_ms(depth_timing):
                        scan.pause_for_depth(now_ms)
                    else:
                        scan.hold_for_replan("主动观察：规划所用观测已到期，停车后重规划")
            self._state.adaptive_fwd_scale = 1.
            self._state.moving_for_s = 0.
            values = [0.] * ACTION_DIM
            hold = policy_mod.Decision(values, status, reason,
                                       distance_m=decision.distance_m, bearing=decision.bearing)
            if (self._config.local_controller == "dwa"
                    and self._state.dwa_progress.requires_feedback):
                self._last_decision = hold
            else:
                self._state.idle_for_s = idle_for_s
                self._last_decision = policy_mod._account_idle(hold, self._state, self._config, dt)
            obs_ms = now_ms
        publication_veto = None
        changed = origin is not None and values != self._dwa_values(origin)
        stopped = (self._config.local_controller == "dwa" and not any(values)
                   and any(self._state.dwa_trace.get("final_twist") or ()))
        if changed or stopped:
            expired = stale or expired_turn or (prefix_deadline is not None and now_ms >= prefix_deadline)
            if recheck_blocked:
                publication_veto = recheck_diagnostics.get("reason") or "footprint_collision"
            else:
                publication_veto = "publish_expired" if expired else "postcheck_veto"
        if changed:
            values = [0.] * ACTION_DIM
            if publication_veto == "postcheck_veto":
                selected_values = self._dwa_values(origin)
                detail = ("deadband_changed" if policy_mod.apply_deadband(
                    selected_values, self._deadband_for(selected_values)) != selected_values else "values_changed")
                self._note_dwa_veto_detail(origin, "postselection", detail)
            self._veto_dwa(origin, publication_veto)
            decision.values = values
            self._last_decision.values = values
            obs_ms = now_ms
            forward_check = None
            recheck_deadline = None
        if scan.turn_stop_ms is not None and scan.turn_stop_ms != previous_turn_stop_ms:
            # Bracket the outgoing stop, including time spent planning it.
            scan.turn_stop_ms = now_ms
        if values != decision.values or not any(values[:2]) or values[5]:
            self._state.detour_leg = self._state.executing_leg = None
        self._state.commanded = (values[0], values[1], values[5])
        if values[0] <= .05:
            self._state.moving_for_s = 0.
        if forward_check is not None and forward_check.coast_deadline_ms is not None and any(values):
            obs_ms = min(obs_ms, forward_check.target_ms)
            evidence_deadline = min(forward_check.coast_deadline_ms, evidence_deadline or math.inf)
        message = self._command_message(values, now, obs_ms)
        self._command_motion_revisions.append((message["seq"], (depth or {}).get("motion_revision",
                                                               (odom or {}).get("motion_revision", 0))))
        if evidence_deadline is not None and any(values):
            message["ttl_ms"] = min(message["ttl_ms"], evidence_deadline - now_ms)
            if message["ttl_ms"] <= 0:
                values = decision.values = [0.] * ACTION_DIM
                message.update(values=values, obs_stamp_ms=now_ms, ttl_ms=self._ttl_ms)
                self._state.commanded = (0., 0., 0.)
                self._state.commanded_vx = 0.
                forward_check = None
        if decision.predicted_search and any(values):
            message["ttl_ms"] = min(message["ttl_ms"], self._config.max_feedback_gap_ms,
                                    depth_mod.observation_ms(depth) + self._config.depth_age_limit_ms - now_ms)
        if origin is not None and forward_check is not None and forward_check.motion_guard is not None:
            proof_end = forward_check.motion_guard.deadline_ms
            recheck_deadline = min(proof_end, recheck_deadline or proof_end)
        if recheck_deadline is not None:
            message["ttl_ms"] = min(message["ttl_ms"], recheck_deadline - now_ms)
        if values[5] and scan.turn_until_ms:
            message["ttl_ms"] = min(message["ttl_ms"], scan.turn_until_ms - now_ms)
            if buffered_turn:
                scan.turn_until_ms = now_ms + message["ttl_ms"]
        if origin is not None and any(values):
            origin = replace(origin, forward_check=forward_check)
            rejection = self._dwa_publish_rejection(message, origin, now_ms)
            if rejection is not None:
                publication_veto = rejection
                self._veto_dwa(origin, rejection)
                values = [0.] * ACTION_DIM
                message = dict(message, values=values, obs_stamp_ms=now_ms, ttl_ms=self._ttl_ms)
                forward_check = None
            else:
                self._staged_dwa_command = (message["seq"], origin)
        if any(values):
            if forward_check is not None and self._state.executing_leg is None:
                self._staged_forward_check = (message["seq"], forward_check)
            issued = time.monotonic()
            self._command_window = (issued, issued + min(message["ttl_ms"], self._config.watchdog_ms) / 1000)
        else:
            self._command_window = (0., 0.)
        expired_route = bool(publication_veto == "publish_expired" and origin is not None
                             and (origin.acceptance.route_points or origin.acceptance.motion_guard.probe_region)
                             and not recheck_blocked and not expired_turn
                             and decision.status not in (policy_mod.ARRIVED, policy_mod.FAILED))
        self._remember_decision(
            message, epoch, action_id, publication_veto if origin is None else None,
            expired_route=expired_route,
            discarded_proposal=publication_veto in _DISCARD_WITHOUT_STOP and not expired_turn)
        if self._config.local_controller == "dwa":
            trace = self._state.dwa_trace
            log_state = (epoch, action_id, decision.status, any(message["values"]),
                         trace.get("controller_used"), trace.get("branch"),
                         trace.get("fallback_reason"), trace.get("veto_reason"))
            report = log_state != self._dwa_decision_log_state or self._state.decision_id % _DWA_LOG_EVERY == 0
            self._dwa_decision_log_state = log_state
            level = logging.INFO if report else logging.DEBUG
            if log.isEnabledFor(level):
                log.log(level, "navi dwa decision: %s", _decision_log(trace))
        return message

    def _command_message(self, values, now, obs_ms):
        """Build one guarded normal-navigation command."""
        self._seq += 1
        message = build_message(
            seq=self._seq,
            values=values,
            mode=CONTROL_MODE,
            dof=ACTION_DIM,
            source=f"mcp__actucore__{self.PREFIX}",
            stamp_ms=int(now * 1000),
            # When the picture this was computed from was taken, not now. A
            # command generated this instant from a 1100 ms old frame is the
            # characteristic failure here, and only this number catches it.
            obs_stamp_ms=obs_ms,
            ttl_ms=self._ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
        )

        # Echo the downstream descriptor periodically, so the stream describes
        # itself.
        #
        # The dashboard's control renderer takes `joint_names` and `limits` out
        # of `control_interface`; without them it can only label by index and
        # infer a range from the extremes it has seen. Under `twist` that
        # labelling actively misleads: the one non-zero entry is captioned
        # "joint6" when it is the yaw rate, and the reader concludes the robot
        # is driving six joints.
        #
        # Every N commands and immediately after a limit refresh. Carrying
        # the entire declaration at 10 Hz would multiply the command stream.
        # The first command always carries it, so a panel opened at any time has
        # names straight away instead of waiting out a cycle.
        if self._descriptor_changed or self._seq % _DESCRIPTOR_EVERY == 1:
            self._descriptor_changed = False
            # With a downstream, echo its descriptor — real limits are what
            # give the panel's range bars a scale. Without one, still carry the
            # axis names: the order is the protocol's, not anyone's to ask.
            message["control_interface"] = self._descriptor or {
                "control_interface": negotiate.SCHEMA,
                "mode": CONTROL_MODE,
                "dof": ACTION_DIM,
                "joint_names": list(TWIST_AXES),
            }
        return message

    def _shape_command(self, values, previous):
        values = policy_mod.apply_deadband(values, self._deadband_for(values))
        if any(self._config.command_step) and any(values):
            cmd = tuple(values[i] for i in (0, 1, 5))
            vx, vy, wz = motion.packet_command(cmd, previous, self._config.command_step)
            values = [vx, vy, 0., 0., 0., wz]
            # A deadband and a packet step can have no shared nonzero value.
            if policy_mod.apply_deadband(values, self._deadband_for(values)) != values:
                return [0.] * ACTION_DIM
        return values

    def _deadband_for(self, values) -> list:
        """The floors that apply to *this* command.

        `min_magnitude_moving` is optional, so a chassis that does not declare
        one keeps the standing floors everywhere — the old behaviour, which errs
        towards commanding too much rather than too little.
        """
        limits = (self._descriptor.get("limits") or {}) if self._descriptor else {}
        standing = limits.get("min_magnitude")
        moving = limits.get("min_magnitude_moving")
        if not moving or not (values[0] or values[1]):
            return standing
        return list(moving)

    def _tick(self):
        entered = time.monotonic()
        with self._output_lock:
            if self._scheduled_command is not None and self._scheduled_command.stop_reason is not None:
                self._dispatch_command()
                return
        with self._lock:
            if self._publisher is None or not self._running or self._paused or self._starting:
                return
            publishing = False
            try:
                with self._output_lock:
                    epoch = self._output_epoch
                    stop, self._output_stop = self._output_stop, None
                if stop is not None:
                    stamp, reason, replan = stop
                    self._command_window = (0., 0.)
                    self._state.commanded = (0., 0., 0.)
                    self._state.commanded_vx = 0.
                    self._state.detour_leg = self._state.executing_leg = None
                    scan = self._state.active_scan
                    if reason == DEPTH_RECHECK_HOLD and scan.buffered_turn:
                        scan.pause_for_depth(stamp)
                    elif reason == TURN_SPEED_REDUCTION and scan.buffered_turn:
                        with self._obs_lock:
                            measured = self._velocity_history[-1][2] if self._velocity_history else None
                        scan.reduce_turn_speed(self._config.wz_max, measured[2] if measured else scan.motion[2])
                    elif replan and scan.active and scan.receipt_only and not scan.command_only:
                        scan.hold_for_replan(reason)
                    elif scan.buffered_turn:
                        scan.turn_until_ms = 0
                        # A candidate discarded before publication has no motion to brake.
                        scan.turn_stop_ms = None if reason == _UNSENT_TURN else stamp
                started = time.monotonic()
                previous = self._last_tick
                # If publication discovers the lost target, take one new snapshot
                # and plan its checked search in this tick, outside the output lock.
                for attempt in range(2):
                    searching = self._state.reacquire_generation is not None
                    message = self.next_command()
                    decided = time.monotonic()
                    with self._output_lock:
                        if self._config.local_controller == "dwa" and epoch != self._output_epoch:
                            self._supersede_message(message)
                            return
                        self._can_replan_search = not attempt and not searching
                        try:
                            if self._command_timer is not None:
                                if not self._stage_command(message, epoch):
                                    return
                            elif message is not None:
                                publishing = True
                                self._publish_command(message)
                                publishing = False
                        finally:
                            self._can_replan_search = False
                        if (attempt or searching or self._state.reacquire_generation is None
                                or epoch != self._output_epoch):
                            break
                finished = time.monotonic()
                period = 1.0 / self._rate_hz
                interval = self._last_tick - previous if previous else 0.
                if self._config.local_planning and (interval > 2 * period or finished - entered > period):
                    log.info("navi slow tick: interval=%.1f ms lock=%.1f ms decision=%.1f ms publish=%.1f ms seq=%s",
                             interval * 1000, (started - entered) * 1000, (decided - started) * 1000,
                             (finished - decided) * 1000, message["seq"] if message is not None else None)
            except Exception as error:                        # noqa: BLE001
                if self._scheduled_command is None or self._scheduled_command.stop_reason is None:
                    self._cancel_scheduled_motion(dwa_reason="publish_error" if publishing else "planning_error")
                self._command_window = (0., 0.)
                self._state.moving_for_s = 0.
                self._state.detour_leg = self._state.executing_leg = None
                self._last_error = f"{type(error).__name__}: {error}"
                log.warning("navi tick failed: %s", error)
                return
        # **Before the early return, not after it.** The tick publishes nothing
        # when the decision is to publish nothing — blind, searching, arrived,
        # refused — and those are exactly the moments somebody wants the picture
        # for. Drawing only while commands flow would make the overlay go dark
        # precisely when the robot stops explaining itself.
        self._publish_view()

        with self._output_lock:
            executing_arc = self._arc_in_progress(self._scheduled_command, int(time.time() * 1000))
        if not executing_arc:
            self._maybe_complete()

    def _dwa_constraints(self):
        """Values whose change invalidates an already checked DWA command."""
        config = self._config
        geometry = config.scan_geometry or config.local_geometry
        footprint = (None if geometry is None else
                     (geometry.front, geometry.rear, geometry.height,
                      geometry.horizontal, geometry.vertical,
                      geometry.free_space_validated, geometry.frame, geometry.pivot, geometry.startup_delay_s,
                      geometry.tracking_residual, tuple(geometry.base_from_optical.flat)))
        fields = ("local_controller", "local_planning", "vx_max", "vy_max", "wz_max", "use_lateral",
                  "floor_vx", "floor_vy", "floor_wz", "floor_vx_moving", "floor_vy_moving",
                  "floor_wz_moving", "left_vy_limit", "right_vy_limit", "left_wz_limit",
                  "right_wz_limit", "half_width_m", "stop_distance_m", "max_feedback_gap_ms", "use_obstacle_history",
                  "watchdog_ms", "dwa_horizon_s", "motion_acceleration", "motion_braking")
        return (tuple(getattr(config, key) for key in fields), config.depth_age_limit_ms,
                footprint, config.scan_geometry is not None, config.depth_intrinsics, config.half_fov_rad,
                self._ttl_ms, json.dumps((self._descriptor or {}).get("limits") or {}, sort_keys=True))

    def _dwa_origin(self, acceptance, constraints, epoch, action_id, had_scan_motion):
        guard = acceptance.motion_guard
        return _DwaOrigin(acceptance, epoch, id(self._state), guard.target_name, action_id, constraints,
                          guard.generation, handoff=had_scan_motion and not acceptance.angle_controlled)

    @staticmethod
    def _dwa_values(origin):
        vx, vy, wz = origin.tracking_command or origin.acceptance.command
        return [vx, vy, 0., 0., 0., wz]

    def _dwa_for_message(self, message):
        staged = self._staged_dwa_command
        return staged[1] if staged is not None and staged[0] == message["seq"] else None

    def _repair_current(self, origin, now_ms):
        acceptance = origin.acceptance
        if acceptance.repair_parent is None or self._state.committed_route is acceptance:
            return True
        basis = self._state.route_commitment
        if (basis is None or self._state.committed_route is None or basis.route_id != acceptance.repair_parent
                or basis.anchor is not self._state.goal_anchor
                or basis.generation != origin.generation):
            return False
        evidence = acceptance.repair_evidence
        switching = acceptance.repair_side != basis.side
        current = self._state.same_side_failures if switching else self._state.retained_failures
        if switching and len(evidence) < 3 or evidence and current.samples != evidence:
            return False
        # Previous failures are route-history corroboration. Only the latest
        # one supplies a current exclusion; the new motion has its own fresh
        # target, geometry, registration and complete stopping proof below.
        return ((not evidence or now_ms < evidence[-1][1])
                and all(token not in self._superseded_pair_revisions for _, _, token in evidence))

    def _dwa_publish_rejection(self, message, origin, now_ms, *, sent=False):
        self._dwa_veto_detail = None
        if not self._repair_current(origin, now_ms):
            return "superseded"
        track = self._state.tracker.track
        if (origin.epoch != self._output_epoch or origin.state_id != id(self._state)
                or origin.target != self._state.target or origin.action_id != self._acp_action_id
                or (origin.generation != (track.generation if track else None)
                    and not (track is None and (origin.acceptance.motion_guard.corner_only
                                                or sent and self._continuing_dwa_output(origin))))
                # The planner can consume a miss before its replacement result
                # is ready. An already sent command keeps its original window
                # and still passes the target/physical recheck below; a first
                # send cannot borrow that continuation privilege.
                or (origin.acceptance.target_observed and (track is None or not track.observed)
                    and not self._continuing_dwa_output(origin))
                or self._output_blocked or self._paused or not self._running
                or (self._scheduled_command is not None and self._scheduled_command.stop_reason is not None)):
            return "superseded"
        if not sent:
            expires_ms = message["stamp_ms"] + message["ttl_ms"]
            if origin.forward_check is not None and origin.forward_check.motion_guard is not None:
                expires_ms = min(expires_ms, origin.forward_check.motion_guard.deadline_ms)
            max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms")
            if type(max_age) in (int, float) and 0 < max_age < math.inf:
                raw_end = message["obs_stamp_ms"] + max_age
                if self._config.state_evidence_schema == STATE_EVIDENCE_SCHEMA and raw_end < expires_ms:
                    _, depth, _, _ = self._observation_snapshot(with_capture_timing=True)
                    raw_end = self._visual_deadline(depth, message["obs_stamp_ms"], max_age,
                                                    origin.forward_check if origin else None)
                expires_ms = min(expires_ms, raw_end)
            if not message["stamp_ms"] <= now_ms < expires_ms:
                return "publish_expired"
        values = message["values"]
        if values != self._dwa_values(origin):
            return self._note_dwa_veto_detail(origin, "publish_contract", "values_changed")
        if origin.constraints != self._dwa_constraints():
            return self._note_dwa_veto_detail(origin, "publish_contract", "constraints_changed")
        if (self._wire_twist is not None and any(self._config.command_step)
                and self._shape_command(values, self._wire_twist) != values):
            return self._note_dwa_veto_detail(origin, "publish_contract", "packet_step_changed")
        if policy_mod.apply_deadband(values, self._deadband_for(values)) != values:
            return self._note_dwa_veto_detail(origin, "publish_contract", "deadband_changed")
        config = self._config
        vx, vy, wz = origin.tracking_command or origin.acceptance.command
        (floor_x, cap_x), (floor_y, cap_y) = policy_mod._local_velocity_limits(
            config, -1. if vy > 0 else 1.)
        floor_wz = (config.floor_wz_moving if (vx or vy) and config.floor_wz_moving is not None
                    else config.floor_wz)
        cap_wz = policy_mod._scan_yaw_rate(config, -1. if wz > 0 else 1.)
        if vx < 0 or any(value and not floor <= abs(value) <= cap
                         for value, floor, cap in ((vx, floor_x, cap_x), (vy, floor_y, cap_y),
                                                   (wz, floor_wz, cap_wz))):
            return self._note_dwa_veto_detail(origin, "publish_contract", "policy_axis_bounds")
        limits = self._descriptor.get("limits") or {}
        lower, upper = limits.get("lower"), limits.get("upper")
        if lower and upper and any(not lo <= value <= hi for value, lo, hi in zip(values, lower, upper)):
            return self._note_dwa_veto_detail(origin, "publish_contract", "descriptor_bounds")
        return None

    def _note_dwa_veto_detail(self, origin, stage, detail):
        # One bounded diagnostic slot, bound to the actual decision. It cannot
        # change eligibility or attach an old command's failure to a new one.
        self._dwa_veto_detail = origin.diagnostic, stage, detail
        return "postcheck_veto"

    def _remember_decision(self, message, epoch, action_id, veto=None, *,
                           expired_route=False, discarded_proposal=False):
        if self._config.local_controller == "dwa":
            state = self._state
            identity = _DecisionIdentity(state.decision_id, epoch, id(state), state.target, action_id,
                                         veto or state.dwa_trace.get("veto_reason"), expired_route,
                                         discarded_proposal)
            self._staged_diagnostic = message["seq"], identity
            if veto is not None:
                self._dwa_event(identity, "veto", veto)

    def _diagnostic_for(self, message):
        staged = self._staged_diagnostic
        return staged[1] if staged is not None and staged[0] == message["seq"] else None

    def _dwa_event(self, identity, event, reason=None, *, packet=None, write_ms=None):
        publication = dict(decision_id=identity.decision_id, epoch=identity.epoch, state_id=identity.state_id,
                           target=identity.target, action_id=identity.action_id, event=event, reason=reason)
        detail = self._dwa_veto_detail
        if reason == "postcheck_veto" and detail is not None and all(
                getattr(detail[0], key) == getattr(identity, key)
                for key in ("decision_id", "epoch", "state_id", "target", "action_id")):
            publication.update(veto_stage=detail[1], veto_detail=detail[2])
        previous = self._dwa_publication
        if (event == "veto" and previous is not None and previous["event"] in ("veto", "stopped")
                and all(previous[key] == value for key, value in publication.items() if key != "event")):
            return
        trace = self._state.dwa_trace
        current = id(self._state) == identity.state_id and trace.get("decision_id") == identity.decision_id
        if event == "veto" and current:
            trace.update(fallback_reason="publication_veto", veto_reason=reason)
            for key in ("veto_stage", "veto_detail"):
                if key in publication:
                    trace[key] = publication[key]
        if packet is not None:
            wire = dict(wire_seq=packet["seq"], wire_values=list(packet["values"]))
            if write_ms is not None:
                wire.update(write_ms=write_ms, admission_remaining_ms=packet["stamp_ms"] + packet["ttl_ms"] - write_ms)
            publication.update(wire)
            if current:
                trace.update(wire)
        self._dwa_publication = publication
        report = (event != "published" or previous is None or previous["event"] != "published"
                  or previous["epoch"] != identity.epoch or self._published % _DWA_LOG_EVERY == 0)
        level = logging.INFO if report else logging.DEBUG
        if log.isEnabledFor(level):
            log.log(level, "navi dwa publication: %s", json.dumps(publication, ensure_ascii=False))

    def _fresh_first_send(self, origin, snapshot, now_ms):
        """Can this unsent translation earn a new window from a full physical check?"""
        check = origin.forward_check
        if (check is None or not check.renewable or check.motion_guard is None
                or self._state.decision_id != origin.acceptance.decision_id
                or self._dwa_last_published == origin.identity
                or check.motion_guard.association is None or origin.acceptance.angle_controlled
                or self._continuing_dwa_output(origin)):
            return False
        objects, depth, odom, receipt = snapshot
        if not depth or depth.get("capture_invalid") or not odom:
            return False
        depth_id = depth.get("source_stamp_ns", depth.get("frame_id"))
        odom_id = odom.get("source_sample_id", odom.get("received_ms"))
        if (depth_id == (check.source_id or check.frame_id)
                and odom_id == (check.feedback_source or check.feedback_ms)):
            return False
        depth_ms = depth_mod.observation_ms(depth) or 0
        feedback_ms = min(odom.get("received_ms", 0), odom.get("stamp_ms", now_ms))
        if (not depth_ms <= now_ms < self._visual_deadline(depth, depth_ms, self._config.depth_age_limit_ms)
                or not 0 <= now_ms - feedback_ms < min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)):
            return False
        source = observation_source(objects)
        if source is None or check.target_source is None:
            return False
        if source > check.target_source:
            return check.target_receipt_ms < receipt <= now_ms
        return (source == check.target_source and receipt == check.target_receipt_ms
                and check.target_ms <= now_ms < self._visual_deadline(depth, check.target_ms, self._config.max_obs_age_ms)
                and _motion_inputs(objects, depth, None)[2] == check.input_revision[2])

    def _recheck_dwa_inputs(self, origin, values, now_ms):
        """A newer observation must be checked before the command reaches the wire."""
        check = origin.forward_check
        if check is None:
            return self._note_dwa_veto_detail(origin, "physical_recheck", "missing_forward_check"), None
        snapshot = self._observation_snapshot(with_capture_timing=True)
        max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms")
        if not (type(max_age) in (int, float) and 0 < max_age < math.inf):
            max_age = self._config.max_obs_age_ms
        diagnostics = {}
        if check.motion_guard is None:
            return self._note_dwa_veto_detail(origin, "physical_recheck", "missing_motion_guard"), None
        corner_route = origin.acceptance.route_points if check.motion_guard.corner_only else None
        handoff_deadline = None
        if self._continuing_dwa_output(origin):
            handoff_deadline = self._wire_dwa_origin.forward_check.motion_guard.deadline_ms
        # Either planning time or a late depth exposure can consume the first-send window.
        period = math.ceil(1000 / self._rate_hz)
        work = self._scheduled_command
        outgoing = work.previous_route if work is not None else None
        owner = self._publication_owner()
        first_send = outgoing is None and not self._wire_moving
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        recent_window_ms = (max(self._recent_feedback_window(now_ms), work.feedback_window_ms if work is not None else 0)
                            if first_send else 0)
        # A fresh full sweep must consume the recent cost immediately. Waiting
        # for another nominal sweep can exhaust a valid first-send lifetime.
        feedback_window_ms = recent_window_ms
        cover_slower_feedback = bool(outgoing is not None and outgoing.repeat_until is not None
                                     and origin.acceptance.route_points
                                     and 0 < min(outgoing.expires_ms, outgoing.repeat_until[0]) - now_ms <= 2 * period)
        started = time.monotonic()
        initial = snapshot
        slow_first_send = (now_ms - origin.acceptance.motion_guard.checked_ms >= period
                           and origin.forward_check.motion_guard.deadline_ms - now_ms <= 2 * period)
        depth = snapshot[1] or {}
        original_depth_ms = origin.forward_check.depth_ms
        depth_deadline = original_depth_ms + min(max_age, self._config.depth_age_limit_ms)
        latest_ms = depth.get("frame_id") if depth.get("receipt_timed") else depth.get("capture_ms")
        newer_exposure = ((latest_ms or 0) > original_depth_ms
                          and depth_deadline - now_ms <= period)
        pair = depth.get("target_observation")
        newer_pair = (outgoing is None and pair is not None and pair.capture_ms is not None
                      and pair.capture_ms > check.target_ms and snapshot[3] > check.target_receipt_ms
                      and check.target_source is not None and observation_source(snapshot[0]) is not None
                      and observation_source(snapshot[0]) > check.target_source)
        renew = (slow_first_send or newer_exposure or newer_pair) and self._fresh_first_send(origin, snapshot, now_ms)
        # A fixed-window check can match a new detector frame without
        # taking its timestamp. Renew from the original association so
        # the newer frame has to earn its own deadline on a fresh sweep.
        if renew or check.motion_guard.deadline_ms > origin.forward_check.motion_guard.deadline_ms:
            check = origin.forward_check
        checked = self._recheck_dwa_motion(check, values, max_age, now_ms, snapshot,
                                           renew=renew, diagnostics=diagnostics,
                                           handoff_deadline_ms=handoff_deadline,
                                           cover_slower_feedback=cover_slower_feedback,
                                           corner_route=corner_route, feedback_window_ms=feedback_window_ms)
        latest = self._observation_snapshot(with_capture_timing=True)
        finished_ms = int(time.time() * 1000)
        # A cached comparison (or absent inputs) consumed no trajectory prediction.
        # It can precede the attempt's one full check on a newly completed scene.
        cached = checked is not None and checked[2] and checked[3] is check
        missing = checked is None and (not snapshot[1] or not snapshot[2])
        if cached and outgoing is not None and outgoing.repeat_until is not None and latest[3] == snapshot[3]:
            before, after = _motion_inputs(*snapshot[:3]), _motion_inputs(*latest[:3])
            if before[0] == after[0] and before[2] == after[2] and before[1] != after[1]:
                return "handoff_inputs_updated", None
        if ((missing or cached) and (latest[3] != snapshot[3]
                or _motion_inputs(*latest[:3]) != _motion_inputs(*snapshot[:3]))):
            if first_send and cached:
                # A cached comparison can observe the same feedback interval
                # as a full sweep. Spend its measured duration on the attempt's
                # complete stop instead of waiting for an already sent owner.
                _, feedback_reason = self._reconcile_motion_proof(
                    checked[3], latest, values, now_ms=finished_ms,
                    deadline_at=started + (checked[1] - now_ms) / 1000)
                if feedback_reason in ("no_feedback", "feedback_and_scene_changed"):
                    observed_window = self._renewal_feedback_window(checked[3], latest, finished_ms, gap)
                    if observed_window:
                        feedback_window_ms = max(recent_window_ms, observed_window)
                        self._remember_feedback_window(observed_window, finished_ms, owner[:3])
            if cached and finished_ms >= checked[1]:
                renew = self._fresh_first_send(origin, latest, finished_ms)
                if not renew:
                    return "publish_expired", None
            snapshot = latest
            checked = self._recheck_dwa_motion(check, values, max_age, finished_ms, snapshot,
                                               renew=renew, diagnostics=diagnostics, handoff_deadline_ms=handoff_deadline,
                                               cover_slower_feedback=cover_slower_feedback, corner_route=corner_route,
                                               feedback_window_ms=feedback_window_ms)
            latest = self._observation_snapshot(with_capture_timing=True)
        if checked is None or not checked[2]:
            return diagnostics.get("reason", "postcheck_veto"), None
        obs_ms, deadline, _, proof = checked
        deadline_at = started + (deadline - now_ms) / 1000
        if outgoing is not None and outgoing.repeat_until is not None:
            deadline_at = min(deadline_at, outgoing.expires_at, outgoing.repeat_until[1])
        now_ms = int(time.time() * 1000)
        if now_ms < obs_ms or now_ms >= deadline or time.monotonic() >= deadline_at:
            return "publish_expired", None
        if renew and (origin.acceptance.decision_id != self._state.decision_id
                      or origin.identity == self._dwa_last_published or latest[3] != proof.target_receipt_ms):
            return "superseded", None
        reconciled, reason = self._reconcile_motion_proof(proof, latest, values, now_ms=now_ms, deadline_at=deadline_at)
        if first_send and reason in ("no_feedback", "feedback_and_scene_changed"):
            observed_window = self._renewal_feedback_window(proof, latest, now_ms, gap)
            if observed_window:
                feedback_window_ms = max(feedback_window_ms, recent_window_ms, observed_window)
                self._remember_feedback_window(observed_window, now_ms, owner[:3])
                if owner != self._publication_owner():
                    return "superseded", None
                # One retry may cover a full check that took longer than its
                # cached predecessor. It earns no time beyond that proof's
                # existing deadline and still checks the entire stopped path.
                diagnostics = {}
                checked = self._recheck_dwa_motion(proof, values, max_age, now_ms, latest,
                    renew=False, diagnostics=diagnostics, corner_route=corner_route,
                    feedback_window_ms=feedback_window_ms)
                latest = self._observation_snapshot(with_capture_timing=True)
                now_ms = int(time.time() * 1000)
                if owner != self._publication_owner():
                    return "superseded", None
                if checked is None or not checked[2]:
                    return diagnostics.get("reason", "postcheck_veto"), None
                obs_ms, deadline, _, proof = checked
                reconciled, reason = self._reconcile_motion_proof(
                    proof, latest, values, now_ms=now_ms, deadline_at=deadline_at)
                if reason in (None, "no_feedback", "feedback_and_scene_changed"):
                    observed_window = self._renewal_feedback_window(proof, latest, now_ms, gap)
                    feedback_window_ms = max(feedback_window_ms, observed_window)
                    self._remember_feedback_window(observed_window, now_ms, owner[:3])
        if first_send and work is not None and self._scheduled_command is work:
            work.feedback_window_ms = max(work.feedback_window_ms, feedback_window_ms)
        if (outgoing is not None and outgoing.repeat_until is not None and (
                initial[3] != latest[3] or _motion_inputs(*initial[:3]) != _motion_inputs(*latest[:3]))):
            if any(target_objects(initial[0], check.target, self._config)) and not any(
                    target_objects(latest[0], check.target, self._config)):
                return "target_missing", None
            if reason in (None, "geometry_mismatch", "no_feedback", "feedback_and_scene_changed", "stale_observation"):
                # Keep the already-written owner until the separate handoff
                # dispatch checks a command from the updated route position.
                return "handoff_inputs_updated", None
        if reconciled is not None:
            return None, (obs_ms, deadline, True, reconciled)
        if reason in ("geometry_mismatch", "no_feedback", "stale_observation") and origin.acceptance.route_points:
            return "handoff_inputs_updated", None
        return reason, None

    def _continuing_dwa_output(self, origin):
        return bool(origin is not None and self._wire_moving and self._wire_dwa_origin is not None
                    and self._wire_dwa_origin.identity == origin.identity
                    and self._dwa_last_published == origin.identity)

    @staticmethod
    def _goal_beyond_local_grid(origin):
        goal = origin.forward_check.planning_guard.goal
        if goal is None:
            return False
        goal_f, goal_r = goal
        (min_f, min_r), (max_f, max_r) = local_path.SUPPORTED_REGION
        return not (min_f <= goal_f <= max_f and min_r <= goal_r <= max_r)

    def _veto_dwa(self, origin, reason):
        self._dwa_event(origin.diagnostic, "veto", reason)
        state, trace = self._state, self._state.dwa_trace
        # An older queued command must not rewrite a newer planner decision.
        if origin.state_id != id(state) or trace.get("decision_id") != origin.acceptance.decision_id:
            return
        if reason == "target_missing" and origin.generation is not None and state.reacquire_generation is None:
            state.reacquire_generation = origin.generation
            state.reacquire_receipt_ms = int(time.time() * 1000)
            with self._obs_lock:
                state.reacquire_source = observation_source(self._objects)
            state.missing_frames = 0
        if trace.get("accepted_twist") is not None and self._dwa_last_published != origin.identity:
            state.dwa_totals["accepted_ticks"] = max(0, state.dwa_totals.get("accepted_ticks", 0) - 1)
        trace.update(accepted_twist=None, controller_used="stop", veto_reason=reason)
        state.dwa_selected = state.checked_prefix = False
        state.commanded = (0., 0., 0.)
        state.commanded_vx = 0.
        if self._last_decision is not None:
            self._last_decision.dwa_acceptance = None
            if self._last_decision.values and any(self._last_decision.values):
                self._last_decision.values = [0.] * ACTION_DIM
                action = "等待续接" if reason in _DISCARD_WITHOUT_STOP else "停车"
                self._last_decision.reason = f"局部规划：已检查的DWA指令失效，{action}（{reason}）"

    def _claim_dwa_output(self, message, origin):
        """Under the output lock, transfer a live scan/leg slot to this exact result."""
        if origin is None or origin.acceptance.angle_controlled:
            return origin
        old = self._scheduled_command
        if not origin.handoff and not (old is not None and (old.turn is not None or old.leg is not None)):
            return origin
        if self._dwa_publish_rejection(message, origin, int(time.time() * 1000)) is not None:
            return origin
        self._output_epoch += 1
        self._scheduled_command = None
        origin = replace(origin, epoch=self._output_epoch, handoff=False)
        self._staged_dwa_command = message["seq"], origin
        return origin

    def _supersede_message(self, message):
        if message is None:
            return
        origin = self._dwa_for_message(message)
        if origin is not None:
            self._veto_dwa(origin, "superseded")
        else:
            identity = self._diagnostic_for(message)
            if identity is not None:
                self._dwa_event(identity, "veto", "superseded")

    def _route_feedback_missing(self, odom, now_ms):
        if odom is None or odom.get("received_ms") is None or odom_mod.planar_feedback(odom) is None:
            return True
        stamp = odom.get("speed_observation_ms", odom.get("received_speed_ms", odom.get("received_ms")))
        return type(stamp) is not int or not 0 <= now_ms - stamp < self._config.max_feedback_gap_ms

    def _physical_wire_check(self, check, snapshot, now_ms, deadline, trace, result, footprint,
                              measured, previous, geometry, registration, visibility, room, sources, memory):
        # This admitted stopping sweep cannot refresh feedback or target age.
        _, depth, odom, _ = snapshot
        anchor = policy_mod.dwa_grid_pose(sources, geometry, now_ms, odom)
        target = policy_mod.dwa_target_revision(self._state)
        generation = getattr(self._state.tracker.track, "generation", None)
        guard = policy_mod.DwaMotionGuard(
            checked_ms=now_ms, deadline_ms=deadline, prediction_horizon_s=trace.duration, footprint=footprint,
            goal=None, goal_error=0., measured=measured, previous=previous, pose=anchor, observed=(),
            remembered=(), memory_revision=memory, target_revision=target, generation=generation,
            association=None, association_pose=None, measured_target=None, front_required=False,
            target_name=check.target, trace=trace, check=result, visibility_required=visibility)
        evidence = self._sweep_evidence(guard, (trace.command[0], trace.command[1], 0., 0., 0., trace.command[2]), depth, geometry,
                                        registration, motion.TravelBudget(room) if room is not None else None)
        return replace(check, direct_sweep=None, planning_guard=guard, motion_guard=guard, geometry=geometry,
                       input_revision=_motion_inputs(*snapshot[:3]), memory_revision=memory, target_revision=target,
                       depth_ms=depth_mod.observation_ms(depth), source_id=depth.get("source_stamp_ns"),
                       frame_id=depth["frame_id"], sweep_evidence=evidence)

    def _check_predicted_outgoing_route(self, work, snapshot, now_ms, *, renew, target_pending=False,
                                        timing=False):
        """Recheck the actual wire twist on the previously admitted route."""
        config, state = self._config, self._state
        origin, check = work.dwa_origin, work.forward_check
        objects, depth, odom, objects_ms = snapshot
        scan = self._freeze_motion_scan()
        memory = policy_mod.dwa_memory_revision(scan, now_ms)
        sources = policy_mod.dwa_scene_sources(scan, now_ms, odom)
        if check is not None and check.source_key != (depth or {}).get("source_key"):
            return None
        track = state.tracker.track
        command = self._wire_twist
        if (not work.sent or not self._wire_moving or check is None or not command or not any(command[:2])
                or self._output_blocked or self._paused or not self._running
                or config.use_obstacle_history or depth is None or depth.get("capture_invalid")
                or state.arrived or state.failed_reason or work.turn is not None or work.leg is not None
                or work.camera_arc_end_ms is not None or work.stop_reason is not None):
            return None
        guard, geometry = check.motion_guard, check.geometry
        direct = origin is None
        if direct:
            diagnostic = work.diagnostic
            association = check.direct_association
            if (not target_pending or association is None or check.distance_m is None or diagnostic is None
                    or diagnostic.epoch != self._output_epoch or diagnostic.state_id != id(state)
                    or diagnostic.action_id != self._acp_action_id or diagnostic.target != state.target
                    or (track is not None and track.observed and track.generation != association[0].generation)
                    or policy_mod.apply_deadband(work.message["values"], self._deadband_for(work.message["values"]))
                        != work.message["values"]):
                return None
        elif (not self._continuing_dwa_output(origin) or not origin.acceptance.route_points
              # A recovery steers to a particular finite lookahead/side. A coast
              # interval alone cannot establish the present route-relative heading.
              or origin.acceptance.route_recovery or guard is not None and guard.straight_entry
              or origin.acceptance.angle_controlled or origin.acceptance.corridor_corner
              or (track is not None and track.generation != origin.generation)
              or self._dwa_publish_rejection(work.message, origin, now_ms, sent=True) is not None):
            return None
        coast_end_ms = coast_start = coast_pair = None
        pair = depth.get("target_observation")
        target_ms = pair.observation_ms if pair is not None and pair.observation_ms is not None else check.target_ms
        if target_pending:
            if policy_mod.parking_target_unobserved(config, state):
                return None
            # A duplicate or missed detection cannot renew the receipt of the
            # last range-confirmed target. A newly swept route may omit that receipt.
            target_ms = check.target_ms
            receipt = state.dwa_target_receipt
            if not target_ms and origin is not None and receipt is not None and receipt[0] == origin.generation:
                target_ms = receipt[1]
            if (state.target != "person" and check.coast_deadline_ms is None) or not target_ms or target_ms > now_ms:
                return None
            # An open front-camera detour must not outlive the target's short
            # coast. Other routes retain their independently bounded room.
            coast_s = config.idle_timeout_s
            if origin is not None and policy_mod.lateral_camera_detour(config, geometry, origin.acceptance):
                coast_s = min(coast_s, config.max_coast_s)
            coast_start = target_ms
            if depth.get("compensation") is not None:
                coast_pair = check.range_pair
                if (coast_pair is None or coast_pair.revision is not check.range_revision
                        or coast_pair.observation_ms != target_ms or coast_pair.depth.get("compensation") is None):
                    return None
                # This is the first measured state of the incumbent's acquired
                # target. Feedback or a new camera-only exposure cannot move it.
                coast_start = min(coast_pair.depth["frame_id"], check.target_receipt_ms)
            coast_end_ms = coast_start + round(coast_s * 1000)
            if coast_pair is not None:
                coast_end_ms = min(coast_end_ms, coast_pair.state_deadline_ms(config.max_obs_age_ms),
                                   check.coast_deadline_ms if check.coast_deadline_ms is not None else math.inf)
        elif (track is None or not track.observed or objects is None):
            return None
        depth_ms = depth_mod.observation_ms(depth)
        max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or config.max_obs_age_ms
        if (depth_ms is None or not depth_ms <= now_ms < self._visual_deadline(depth, depth_ms, min(config.depth_age_limit_ms, max_age))
                or (not target_pending and not target_ms <= now_ms < self._visual_deadline(depth, target_ms, min(config.max_obs_age_ms, max_age)))):
            return None
        mount = depth.get("body_from_optical")
        if check.mount_frame is not None:
            capture = depth.get("obstacle_capture_pose")
            if mount is None or capture is None or capture.frame != check.mount_frame:
                return None
            if direct:
                geometry = replace(geometry, base_from_optical=mount)
            elif not np.array_equal(mount, geometry.base_from_optical):
                return None
        match = None
        if not direct and not target_pending:
            match = self._dwa_target_match(check, objects, depth, odom, objects_ms, geometry,
                                           check.front_required, follow_route=True)
            if match is None or match.point is None:
                return None
        observation_ms = depth_ms if target_pending and coast_pair is None else min(depth_ms, target_ms)
        visual_end = (coast_end_ms if coast_pair is not None else
                      self._visual_deadline(depth, observation_ms, max_age))
        period_ms = math.ceil(1000 / self._rate_hz)
        # Cover another depth interval on straight, non-lateral motion. The
        # braking sweep below includes the entire extended command window.
        hold_periods = 3 if not config.use_lateral and not command[2] else 2
        deadline_ms = int(min(now_ms + min(self._ttl_ms, hold_periods * period_ms),
                              self._visual_deadline(depth, depth_ms, min(max_age, config.depth_age_limit_ms)), visual_end,
                              coast_end_ms if target_pending else self._visual_deadline(depth, target_ms, config.max_obs_age_ms)))
        if now_ms >= deadline_ms:
            return None
        visibility_required = guard is not None and guard.visibility_required
        projection = local_path.DepthProjection.for_observation(depth)
        grid = projection.grid_for(geometry, require_valid_depth=True, check_free_space=visibility_required)
        if grid is None:
            return None
        partial = odom_mod.planar_axes(odom)
        if depth.get("compensation") is not None and any(value is None for value in partial):
            return None
        previous = guard.previous if guard is not None else check.previous_twist
        measured = tuple(value if value is not None else requested for value, requested in zip(partial, command))
        rates = (command, previous, (0., 0., 0.), measured)
        if guard is not None:
            rates += (guard.measured,)
        bounds = tuple(tuple(bound(axis) for axis in zip(*rates)) for bound in (min, max))
        speed = max(math.hypot(*v[:2]) for v in rates)
        unobserved_travel = 0.
        if target_pending:
            # A slowing feedback sample cannot add back distance that could
            # already have been travelled before this check.
            speed_cap = math.hypot(config.vx_max, config.vy_max if config.use_lateral else 0.)
            unobserved_travel = (now_ms - coast_start) * max(speed, speed_cap) / 1000
        motion_room = policy_mod.MAX_PREDICTED_DETOUR_TRAVEL_M - unobserved_travel
        source_ms, _ = policy_mod.dwa_depth_origin(depth, depth_ms)
        registration = policy_mod.dwa_registration(None, None, source_ms, now_ms, geometry, rates)
        if depth.get("compensation") is not None:
            try:
                current = policy_mod.dwa_grid_pose(sources, geometry, now_ms, odom)
                registration = policy_mod.dwa_compensated_view(depth, geometry, current, now_ms, rates)
            except policy_mod.DwaFrameMismatch:
                return None
        target_geometry, target_registration = geometry, registration
        sample, target_config = paired_inputs(pair, replace(config, scan_geometry=geometry), now_ms)
        fronts = self._new_person_fronts(check, objects, depth, objects_ms, now_ms, geometry)
        if match is not None and match.standoff_point is not None:
            fronts += (match.standoff_point,)
        if sample is not None and any(point is not None for point in fronts):
            target_geometry = target_config.scan_geometry or geometry
            capture = pair.depth_observation_ms
            target_pose = self._target_grid_pose(sample, scan, target_geometry, odom)
            current_pose = policy_mod.dwa_grid_pose(scan, geometry, now_ms, odom)
            try:
                target_registration = policy_mod.dwa_registration(target_pose, current_pose, capture, now_ms,
                    target_geometry, rates, reference=policy_mod.dwa_pose_reference(scan, odom))
                target_registration = policy_mod.dwa_compensated_view(
                    sample, target_geometry, current_pose, now_ms, rates, target_registration)
            except policy_mod.DwaFrameMismatch:
                return None
        occupied = (registration.squares(grid[1]),) + policy_mod.dwa_front_flank_guard(
            depth, config, geometry, now_ms)
        remembered = ()
        if sources.history or sources.near.squares is not None or sources.near.hits is not None:
            if scan.near_obstacles.has_occupied and scan.near_projection.origin is None:
                return None
            current = policy_mod.dwa_grid_pose(sources, geometry, now_ms, odom)
            reference = policy_mod.dwa_pose_reference(sources, odom)

            def register_near(stamp, *, grid_pose):
                return policy_mod.dwa_registration(grid_pose, current, stamp, now_ms, geometry, rates,
                                                    reference=reference)

            try:
                remembered = policy_mod.dwa_remembered(sources, register_near)
            except policy_mod.DwaFrameMismatch:
                return None
        if direct:
            travel = speed * (config.watchdog_ms + deadline_ms - now_ms + 50) / 1000
            travel += speed ** 2 / (2 * config.motion_braking[0])
            room = min(check.distance_m - config.stop_distance_m - unobserved_travel, motion_room)
            obstacle = policy_mod.projected_forward_clearance(grid[1], geometry, config)
            if travel >= room or (obstacle is not None and
                    obstacle + policy_mod.FORWARD_CLEARANCE_MARGIN_M < check.distance_m and obstacle <= travel):
                return None
            mode = "body" if config.scan_geometry is not None else "camera_approx"
            footprint = motion.FootprintSpec(geometry.front, geometry.rear, config.half_width_m,
                                            config.clearance_margin_m, mode)
            prediction = motion.predict_motion(measured, previous, command,
                                               hold_s=(config.watchdog_ms + deadline_ms - now_ms + 50) / 1000,
                                               latency_s=0., geometry=geometry, mode=mode,
                                               acceleration=config.motion_acceleration, braking=config.motion_braking,
                                               initial_bounds=bounds)
            if self._person_front_too_close(prediction, fronts, target_geometry, target_registration, config.stop_distance_m):
                return None
            result = motion.evaluate_motion(
                prediction, footprint=footprint, occupied=occupied, remembered=remembered,
                supported_region=local_path.SUPPORTED_REGION, original_goal=None, stop_distance_m=0.,
                terminal_boundary=motion.TravelBudget(room))
            if not result.accepted:
                return None
            wire_check = self._physical_wire_check(check, snapshot, now_ms, deadline_ms, prediction, result, footprint,
                measured, previous, geometry, registration, visibility_required, room, sources, memory)
            return _PredictedRouteCheck(work, _motion_inputs(*snapshot[:3]), objects_ms, observation_ms,
                                        deadline_ms, depth_ms, coast_end_ms, bounds, wire_check)
        end = max(work.expires_ms, work.message["stamp_ms"] + work.message["ttl_ms"] + config.watchdog_ms,
                  deadline_ms + config.watchdog_ms if renew else now_ms)
        initial, incumbent, latency = command, command, 0.
        if (coast_pair is not None and odom.get("component_speed_ms", odom.get("speed_observation_ms")) == now_ms
                and odom.get("received_speed_ms", odom.get("received_ms")) == now_ms and odom_mod.planar_feedback(odom) is not None):
            # Bind the initial velocity to the actual knot. Carry the preceding
            # request through its remaining possible delivery interval.
            initial, incumbent = measured, guard.previous
            latency = max(0., (work.message["stamp_ms"] + work.message["ttl_ms"] - now_ms) / 1000)
            bounds = (measured, measured)
        prediction = motion.predict_motion(initial, incumbent, command, hold_s=(end - now_ms + 50) / 1000,
                                           latency_s=latency, geometry=geometry, mode=guard.footprint.mode,
                                           acceleration=config.motion_acceleration, braking=config.motion_braking,
                                           initial_bounds=bounds)
        planned = check.planning_guard
        if planned.pose is None or guard.pose is None or planned.pose.frame != guard.pose.frame:
            return None
        anchor = policy_mod.dwa_registration(planned.pose, guard.pose, planned.checked_ms, guard.checked_ms,
                                            geometry, rates)
        route = tuple(map(tuple, anchor.points(origin.acceptance.route_points)))
        elapsed = (now_ms - guard.checked_ms) / 1000
        if elapsed < 0.:
            return None
        # Consume the unseen translation from the original path. Camera
        # frames can refresh collision evidence, but cannot reset this room.
        room = dwa.remaining_route_length(route) - elapsed * speed
        room -= anchor.error(math.hypot(*route[-1]))
        if target_pending:
            room = min(room, motion_room)
        if room <= 0.:
            return None
        if renew:
            past = motion.predict_motion(guard.measured, guard.previous, command, hold_s=elapsed,
                                         latency_s=0., geometry=geometry, mode=guard.footprint.mode,
                                         acceleration=config.motion_acceleration, braking=config.motion_braking,
                                         stop=False)
            prior_path = past.camera_poses if guard.footprint.mode == "camera_approx" else past.body_poses
            future_path = prediction.camera_poses if guard.footprint.mode == "camera_approx" else prediction.body_poses
            pose = local_path.GridTransform(*prior_path[-1])
            positions = pose.points([point[:2] for point in future_path[:prediction.moving_count]])
            if not dwa.stays_on_route(route, positions, guard.footprint.half_width):
                return None
        result = motion.evaluate_motion(
            prediction, footprint=guard.footprint, occupied=occupied, remembered=remembered,
            supported_region=local_path.SUPPORTED_REGION, original_goal=None,
            stop_distance_m=0., terminal_boundary=motion.TravelBudget(room))
        if not result.accepted or self._person_front_too_close(
                prediction, fronts, target_geometry, target_registration, config.stop_distance_m):
            return None
        if visibility_required:
            shadow = local_path.occluded_cells(*grid, geometry)
            poses = prediction.camera_poses if guard.footprint.mode == "camera_approx" else prediction.body_poses
            if not policy_mod.dwa_trace_visible(poses, shadow, registration):
                return None
        wire_check = self._physical_wire_check(check, snapshot, now_ms, deadline_ms, prediction, result, guard.footprint,
            measured, previous, geometry, registration, visibility_required, room, sources, memory)
        return _PredictedRouteCheck(work, _motion_inputs(*snapshot[:3]), objects_ms, observation_ms, deadline_ms,
                                    depth_ms, coast_end_ms, bounds if target_pending or timing else None, wire_check)

    def _prediction_inputs_current(self, proof):
        latest = self._observation_snapshot(with_capture_timing=True)
        now_ms = int(time.time() * 1000)
        current = _motion_inputs(*latest[:3])
        if (self._scheduled_command is not proof.work or latest[3] != proof.objects_ms
                or now_ms >= proof.deadline_ms):
            return False
        if proof.revision[0] != current[0] or proof.revision[2] != current[2]:
            return False
        return self._prediction_feedback_current(proof, latest[2], current[1], now_ms)

    def _prediction_feedback_current(self, proof, odom, feedback, now_ms):
        if proof.motion_bounds is None:
            return proof.revision[1] == feedback and self._route_feedback_missing(odom, now_ms)
        if proof.revision[1] == feedback:
            return True
        comparable = proof.revision[0], feedback, proof.revision[2]
        if not _continuous_feedback_update(proof.revision, comparable, self._config.max_feedback_gap_ms,
                                           stationary=False):
            return False
        prior = proof.revision[1][-1][-1]
        history = feedback[-1]
        return _rates_in_bounds(history[history.index(prior) + 1:], proof.motion_bounds)

    def _continue_predicted_route(self, work, snapshot, now_ms, *, target_pending=False, timing=False):
        period_ms = math.ceil(1000 / self._rate_hz)
        depth_ms = depth_mod.observation_ms(snapshot[1])
        if work.forward_check is None:
            return False
        last_depth = work.predicted_depth_ms or work.forward_check.depth_ms
        renew = (depth_ms is not None and depth_ms > last_depth
                 and (now_ms - work.message["stamp_ms"] >= period_ms
                      or now_ms + period_ms >= work.expires_ms or time.monotonic() >= work.expires_at))
        owner = self._publication_owner()
        started = time.monotonic()
        with self._output_lock.preparing():
            proof = self._check_predicted_outgoing_route(work, snapshot, now_ms, renew=renew,
                                                        target_pending=target_pending, timing=timing)
        if owner != self._publication_owner():
            return None
        if proof is None:
            return False
        proof = replace(proof, deadline_at=started + (proof.deadline_ms - now_ms) / 1000)
        if not self._prediction_inputs_current(proof):
            if not target_pending or proof.wire_check is None:
                return None
            latest = self._observation_snapshot(with_capture_timing=True)
            revision = _motion_inputs(*latest[:3])
            stamp = int(time.time() * 1000)
            previous = proof.revision
            gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
            feedback = (previous[0], revision[1], previous[2])
            if (stamp >= proof.deadline_ms or time.monotonic() >= proof.deadline_at
                    or not latest[1] or latest[3] != proof.objects_ms or previous[2] != revision[2]
                    or previous[0][2] != revision[0][2] or previous[0][7:13] != revision[0][7:13]
                    or previous[0][14:] != revision[0][14:]
                    or (previous[1] != revision[1] and not _continuous_feedback_update(
                        previous, feedback, gap, stationary=False))):
                return None
            if previous[1] != revision[1]:
                low, high = proof.motion_bounds
                history = revision[1][-1]
                tail = history[history.index(previous[1][-1][-1]) + 1:]
                if any(not lo <= v <= hi for _, _, rate in tail for v, lo, hi in zip(rate, low, high)):
                    return None
            with self._output_lock.preparing():
                physical, reason = self._reconcile_motion_proof(
                    proof.wire_check, latest, tuple(work.message["values"]), now_ms=stamp,
                    deadline_at=proof.deadline_at, verified_feedback_interval=(previous[1], revision[1]))
            if owner != self._publication_owner():
                return None
            if reason in ("check_wire_region", "coverage_lost"):
                current, hazard = self._prepare_for_owner(self._wire_sweep_reason, work, latest, stamp)
                if not current:
                    return None
                if hazard is not None:
                    reason = "coverage_lost" if hazard in _DISCARD_WITHOUT_STOP else hazard
                    self._cancel_scheduled_motion(stop=(stamp, "局部规划：已发运动复检未通过", False), dwa_reason=reason)
                    return False
                return stamp < work.expires_ms and time.monotonic() < work.expires_at
            if physical is None:
                return None
            proof = replace(proof, wire_check=physical)
            depth_ms = depth_mod.observation_ms(latest[1])
            if depth_ms is None or not proof.depth_ms <= depth_ms <= stamp:
                return None
            retained = target_pending and physical.range_pair is not None and physical.range_pair.depth.get("compensation") is not None
            raw_ms = min(physical.target_ms, depth_ms) if retained and physical.target_ms else depth_ms
            proof = replace(proof, revision=revision, observation_ms=raw_ms, depth_ms=depth_ms)
            if not self._prediction_inputs_current(proof):
                return None
        if not renew:
            return now_ms < work.expires_ms and time.monotonic() < work.expires_at
        message = dict(work.message, obs_stamp_ms=proof.observation_ms)
        message.pop("control_interface", None)
        stamp = int(time.time() * 1000)
        published = self._published
        decision = self._last_decision
        if decision is not None:
            reason = decision.reason
            decision.reason = ("目标暂不可用，沿当前路线续发" if target_pending else
                               "局部规划：按上一条指令预测运动，沿当前路线续发")
        written = (self._send_scheduled(message, stamp, proof.deadline_ms - stamp,
                                       dwa_origin=work.dwa_origin, diagnostic=work.diagnostic, prediction=proof)
                   and self._published > published and self._wire_moving)
        if decision is not None and not written:
            decision.reason = reason
        return written

    def _continue_without_target(self, work, now_ms):
        if work is None:
            return False
        continued = self._continue_predicted_route(
            work, self._observation_snapshot(with_capture_timing=True), now_ms, target_pending=True)
        if not continued:
            return False
        self._state.commanded = self._wire_twist
        self._state.commanded_vx = self._wire_twist[0]
        decision = self._last_decision
        if decision is not None:
            decision.values = list(work.message["values"])
            decision.status = policy_mod.AVOIDING if work.dwa_origin is not None else policy_mod.APPROACHING
            decision.reason = "目标暂不可用，沿当前路线续发"
        return True

    def _eligible_wire_work(self):
        """Recover scheduling authority from the packet that actually reached the wire."""
        work, proof = self._wire_work, self._wire_forward_check
        track = self._state.tracker.track
        if (not self._wire_moving or work is None or not work.sent or proof is None or proof.motion_guard is None
                or proof.source_key is None or proof.range_revision is None
                or proof.sweep_evidence is None or track is None or self._state.reacquire_generation is not None
                or proof.motion_guard.generation != track.generation or proof.target != self._state.target
                or proof.motion_guard.trace.command != self._wire_twist or not proof.motion_guard.trace.stopped):
            return None
        identity = self._wire_dwa_origin or self._wire_diagnostic
        if identity is not None and (identity.epoch != self._output_epoch or identity.state_id != id(self._state)
                                     or identity.action_id != self._acp_action_id):
            return None
        with self._obs_lock:
            if (proof.source_key != self._pair_source or proof.input_revision[0][-1] != self._motion_revision
                    or proof.range_revision in self._superseded_pair_revisions
                    or any(token in self._superseded_pair_revisions for token in proof.prior_range_revisions)):
                return None
        deadline, deadline_at = work.repeat_until or (work.expires_ms, work.expires_at)
        end = min(deadline, work.expires_ms, work.message["stamp_ms"] + work.message["ttl_ms"],
                  proof.motion_guard.deadline_ms, proof.prior_range_deadline_ms or math.inf)
        end_at = min(deadline_at, work.expires_at, proof.sweep_evidence.deadline_at)
        if not work.message["stamp_ms"] <= int(time.time()*1000) < end or time.monotonic() >= end_at:
            return None
        return work

    def _wire_sweep_reason(self, work, snapshot, now_ms):
        """Inspect the complete stopped trajectory of the last successful wire write."""
        origin = self._wire_dwa_origin
        if (work is None or self._wire_forward_check is None or work.message["seq"] != self._last_wire_seq
                or origin is not None and not self._continuing_dwa_output(origin)):
            return "superseded"
        return self._cached_stopping_reason(self._wire_forward_check, snapshot, now_ms)

    @staticmethod
    def _awaiting_range(snapshot, original):
        # A newer detector may corroborate the original immutable crop. Only
        # a distinct metric acquisition can complete the prepared handoff.
        pair = (snapshot[1] or {}).get("target_observation")
        return pair is None or (original is not None and pair.revision is original.revision)

    def _keep_wire_after_pair_veto(self, latest, reason, authority, *, awaiting_range):
        """Check only the successful packet after its replacement lost authority."""
        incumbent = self._eligible_wire_work()
        if incumbent is None:
            if self._scheduled_command is not self._wire_work:
                self._scheduled_command = None
            return None
        current, hazard = self._prepare_for_owner(
            self._cached_stopping_reason, self._wire_forward_check, latest, int(time.time()*1000),
            paired_successor=True, awaiting_range=awaiting_range,
            target_authority=authority if reason in ("target_standoff", "stale_observation") else None)
        if not current:
            return None
        if hazard is not None:
            if hazard in _DISCARD_WITHOUT_STOP:
                hazard = "coverage_lost"
            self._cancel_scheduled_motion(stop=(int(time.time()*1000), "局部规划：已发运动复检未通过", False),
                                          dwa_reason=hazard)
            return None
        self._scheduled_command = self._eligible_wire_work()
        return self._scheduled_command

    def _dispatch_pending_pair(self, incumbent, now_ms):
        pending = incumbent.pending_pair
        snapshot = self._observation_snapshot(with_capture_timing=True)
        awaiting_range = self._awaiting_range(snapshot, pending.original)
        source = (snapshot[0] or {}).get("source_stamp_ns")
        incumbent.pending_pair = None
        if self._eligible_wire_work() is not incumbent:
            self._scheduled_command = None
            return
        proof, reason = None, "stale_observation"
        within = now_ms < pending.deadline_ms and time.monotonic() < pending.deadline_at
        if within and not awaiting_range and source == pending.source_ns:
            current, result = self._prepare_for_owner(
                self._pair_at_write, pending.physical, pending.authority, pending.original, snapshot,
                pending.values, now_ms, None)
            if not current:
                return
            proof, reason = result
        candidate = pending.candidate
        if (proof is not None and candidate is not None and self._eligible_wire_work() is incumbent
                and int(time.time()*1000) < pending.deadline_ms and time.monotonic() < pending.deadline_at):
            # Only a completed acquisition can put this proposal back through
            # normal dispatch. Keep the original packet and work deadlines.
            if candidate.dwa_origin is not None:
                candidate.forward_check = proof
                candidate.dwa_origin = replace(candidate.dwa_origin, forward_check=proof)
            elif candidate.forward_check is not None:
                candidate.forward_check = replace(candidate.forward_check, direct_sweep=proof,
                    prior_range_revisions=proof.prior_range_revisions, prior_range_deadline_ms=proof.prior_range_deadline_ms)
            remaining = min(candidate.expires_ms - now_ms, pending.deadline_ms - now_ms,
                            int(1000 * (min(candidate.expires_at, pending.deadline_at) - time.monotonic())))
            if remaining > 0:
                previous_seq = self._last_wire_seq
                self._scheduled_command = candidate
                candidate.previous_route, candidate.pending_pair = incumbent, pending
                try:
                    packet = dict(candidate.message, values=list(pending.values), obs_stamp_ms=pending.observation_ms)
                    self._send_scheduled(packet, now_ms, remaining, dwa_origin=candidate.dwa_origin,
                                         diagnostic=candidate.diagnostic)
                finally:
                    candidate.previous_route = candidate.pending_pair = None
                    if self._wire_work is candidate and self._last_wire_seq != previous_seq:
                        candidate.sent = True
                    elif self._scheduled_command is candidate:
                        self._scheduled_command = self._eligible_wire_work()
            return
        kept = self._keep_wire_after_pair_veto(snapshot, reason, pending.authority, awaiting_range=awaiting_range)
        if kept is incumbent and awaiting_range:
            # A superseded or expired proposal cannot return. Its incumbent
            # still needs the next obstacle exposure within its own wire lease.
            incumbent.pending_pair = pending if within and source == pending.source_ns else replace(pending, candidate=None)

    def _cached_stopping_reason(self, proof, snapshot, now_ms, *, paired_successor=False, target_authority=None,
                                awaiting_range=False):
        guard = proof.motion_guard
        objects, depth, odom, receipt = snapshot
        if (guard is None or guard.trace.command != self._wire_twist or not guard.trace.stopped or not depth
                or depth.get("capture_invalid") or depth.get("map") is None):
            return "coverage_lost"
        if (proof.input_revision[0][-1] != self._motion_revision or proof.source_key != depth.get("source_key")
                or self._state.active_scan.correction_hold_until >= now_ms):
            return "geometry_mismatch"
        retired = depth.get("superseded_target_revisions", ())
        if proof.range_revision in retired or any(token in retired for token in proof.prior_range_revisions):
            return "stale_observation"
        scan = self._freeze_motion_scan()
        sources = policy_mod.dwa_scene_sources(scan, now_ms, odom)
        geometry = proof.geometry
        twists = (guard.measured, guard.previous, guard.trace.command)
        try:
            scene = self._registered_dwa_scene(proof, depth, odom, now_ms, depth_mod.observation_ms(depth), geometry,
                                               twists, scan=scan, sources=sources, anchor_changed=False,
                                               at_wire_origin=True)
        except policy_mod.DwaFrameMismatch:
            return "geometry_mismatch"
        if scene is None:
            return "coverage_lost"
        current, view, occupied, remembered, _, _, target, shadow = scene
        result = motion.evaluate_motion(guard.trace, footprint=guard.footprint, occupied=occupied, remembered=remembered,
                                        supported_region=local_path.SUPPORTED_REGION, original_goal=None,
                                        stop_distance_m=0., cull_obstacles=True)
        result = dwa.check_measured_standoff(guard.trace, result, target, self._config.stop_distance_m)
        if not result.accepted:
            return result.reason
        if target_authority is not None and target_authority.target != "person":
            # A matched object can lie above the obstacle grid. Its standoff
            # still applies to the packet already moving in its own trace frame.
            _, reason = self._reconcile_target(proof, snapshot, now_ms, authority=target_authority)
            if reason == "target_standoff":
                return reason
        if shadow is not None:
            poses = guard.trace.camera_poses if guard.footprint.mode == "camera_approx" else guard.trace.body_poses
            if not policy_mod.dwa_trace_visible(poses, shadow, view):
                return "occluded_prefix"
        witness = proof.sweep_evidence
        if witness is not None:
            planes = self._prepare_sweep_planes(local_path.DepthProjection.for_observation(depth), geometry)
            if planes is None or self._sweep_coverage_lost(witness, planes):
                return "coverage_lost"
        fronts = self._new_person_fronts(proof, objects, depth, receipt, now_ms, geometry,
                                        paired_successor=paired_successor, awaiting_range=awaiting_range)
        if paired_successor and any(front is None for front in fronts):
            return "target_range_unavailable"
        if any(front is not None for front in fronts):
            pair = depth.get("target_observation")
            sample, config = paired_inputs(pair, replace(self._config, scan_geometry=geometry), now_ms)
            if sample is None:
                return "target_range_unavailable"
            capture_ms = pair.depth_observation_ms
            capture = self._target_grid_pose(sample, sources, config.scan_geometry, odom)
            try:
                front_view = policy_mod.dwa_registration(capture, current, capture_ms, guard.checked_ms,
                                                         config.scan_geometry, twists,
                                                         reference=policy_mod.dwa_pose_reference(sources, odom))
            except policy_mod.DwaFrameMismatch:
                return "geometry_mismatch"
            if self._person_front_too_close(guard.trace, fronts, config.scan_geometry, front_view,
                                           self._config.stop_distance_m):
                return "target_standoff"
        return None

    def _freeze_motion_scan(self):
        scan = copy(self._state.active_scan)
        scan.poses = deque(scan.poses, maxlen=scan.poses.maxlen)
        scan.views = deque(scan.views, maxlen=scan.views.maxlen)
        return scan

    def _retain_checked_route(self, work, now_ms, *, rejected=None, check_outgoing_sweep=False):
        # A failed handoff does not extend the checked route or authorize a
        # wire write. The controller owns its next physical check.
        if work is None or not work.sent or work.repeat_until is None:
            return False
        origin = work.dwa_origin
        now = time.monotonic()
        track = self._state.tracker.track
        if (not self._continuing_dwa_output(origin) or not origin.acceptance.route_points
                or track is None or not track.observed or self._state.reacquire_generation is not None
                or not work.message["stamp_ms"] <= now_ms < min(work.expires_ms, work.repeat_until[0])
                or now >= min(work.expires_at, work.repeat_until[1])
                or self._dwa_publish_rejection(work.message, origin, now_ms, sent=True) is not None):
            return False
        if check_outgoing_sweep:
            # A failed replacement can intersect a different obstacle than the
            # packet already on the wire. Check only that packet's stopping envelope.
            snapshot = self._observation_snapshot(with_capture_timing=True)
            owner = self._publication_owner()
            with self._output_lock.preparing():
                reason = self._wire_sweep_reason(work, snapshot, now_ms)
            if owner != self._publication_owner():
                return True
            if (reason or time.monotonic() >= min(work.expires_at, work.repeat_until[1])
                    or int(time.time() * 1000) >= min(work.expires_ms, work.repeat_until[0])):
                return False
            work.retry_after_rejection = True
        if rejected is not None:
            self._veto_dwa(rejected, "publish_expired")
        self._state.commanded = self._wire_twist
        self._state.commanded_vx = self._wire_twist[0]
        self._command_window = (work.expires_at - self._config.watchdog_ms / 1000, work.expires_at)
        self._scheduled_command = work
        if self._last_decision is not None:
            self._last_decision.reason = "候选路线未通过发布复检，控制器保留上一条路线"
        return True

    def _hold_route_for_search(self, work, now_ms, *, rejected=None):
        if (work is None or not work.sent or work.repeat_until is None
                or not self._continuing_dwa_output(work.dwa_origin)):
            return False
        route_end, route_end_at = work.repeat_until
        expires_ms = min(work.expires_ms, route_end)
        expires_at = min(work.expires_at, route_end_at)
        if now_ms >= expires_ms or time.monotonic() >= expires_at:
            return False
        if rejected is not None:
            self._veto_dwa(rejected, "target_missing")
        # Let the admitted packet end in its original execution window.
        # Suppress route repeats while the planner selects a search turn.
        work.expires_ms, work.expires_at = expires_ms, expires_at
        work.repeat_until = None
        work.expiry_stop_reason = "target_missing"
        self._scheduled_command = work
        self._state.commanded = self._wire_twist
        self._state.commanded_vx = self._wire_twist[0]
        return True

    def _arc_in_progress(self, work, now_ms):
        """An admitted translation owns the wire until its checked window ends."""
        if work is None or not work.sent or not self._wire_moving:
            return False
        if not (now_ms < work.expires_ms and time.monotonic() < work.expires_at):
            return False
        if work.camera_arc_end_ms is not None:
            return now_ms < work.camera_arc_end_ms
        origin = work.dwa_origin
        return (self._continuing_dwa_output(origin) and bool(origin.acceptance.route_points)
                and now_ms < origin.forward_check.motion_guard.deadline_ms)

    @staticmethod
    def _fixed_arc(work):
        return (work.camera_arc_end_ms is not None
                or work.dwa_origin is not None and work.dwa_origin.acceptance.corridor_corner)

    def _stage_command(self, message, epoch):
        """Hand the publisher one checked result. New work replaces old work."""
        with self._output_lock:
            if epoch != self._output_epoch or self._output_blocked:
                self._supersede_message(message)
                return False
            if self._scheduled_command is not None and self._scheduled_command.stop_reason is not None:
                return False
            now_ms = int(time.time() * 1000)
            active = self._scheduled_command
            decision = self._last_decision
            track = self._state.tracker.track
            if (active is not None and self._config.local_controller == "dwa"
                    and self._state.target == "person" and decision is not None
                    and decision.status in (policy_mod.SEARCHING, policy_mod.ALIGNING, policy_mod.AVOIDING,
                                            policy_mod.BLIND, policy_mod.APPROACHING)
                    and (decision.target_pending or track is None or not track.observed or
                         (track.front_required and track.front_fix is None))
                    and self._continue_without_target(active, now_ms)):
                return True
            finish_ms = None
            if (message is not None and any(message["values"])
                    and now_ms < message["stamp_ms"] + message["ttl_ms"]
                    and self._arc_in_progress(active, now_ms) and self._fixed_arc(active)):
                # The next arc can wait for this one, while the actual wire
                # command remains the origin for motion accounting.
                self._state.commanded = self._wire_twist
                self._state.commanded_vx = self._wire_twist[0]
                finish_ms = min(active.expires_ms, active.camera_arc_end_ms
                                if active.camera_arc_end_ms is not None
                                else active.dwa_origin.forward_check.motion_guard.deadline_ms)
                self._command_window = (time.monotonic() - (now_ms - active.message["stamp_ms"]) / 1000,
                                        active.expires_at)
            self._pending_route = None
            if (message is None and self._last_decision is not None and self._last_decision.hold_search
                    and active is not None and active.sent
                    and active.turn is None and active.dwa_origin is None
                    and now_ms < active.expires_ms and time.monotonic() < active.expires_at
                    and active.message["values"] == self._last_decision.values):
                return True
            if ((message is None or not any(message["values"])) and active is not None and active.sent
                    and self._last_decision is not None
                    and self._last_decision.reason == policy_mod.DEPTH_CAPTURE_STALE):
                _, depth, _, _ = self._observation_snapshot(with_capture_timing=True)
                now_ms = int(time.time() * 1000)
                max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
                fresh = (depth is not None and not depth.get("capture_invalid")
                         and 0 <= now_ms - depth_mod.observation_ms(depth) < max_age)
                if not fresh:
                    return True
            if message is None:
                if self._scheduled_command is not None:
                    if not self._retain_checked_route(self._scheduled_command, int(time.time() * 1000)):
                        self._cancel_scheduled_motion(dwa_reason="superseded")
                return True
            now = time.monotonic()
            command_only = not self._config.odom_expected and self._state.motion_source == "command"
            diagnostic = self._diagnostic_for(message)
            proposal = self._dwa_for_message(message)
            if ((diagnostic is not None and diagnostic.expired_route)
                    or (proposal is not None and proposal.acceptance.route_points
                        and now_ms >= message["stamp_ms"] + message["ttl_ms"])):
                if self._retain_checked_route(self._scheduled_command, now_ms, rejected=proposal):
                    return True
            if not any(message["values"]):
                if diagnostic is not None and diagnostic.discarded_proposal:
                    return True
                if command_only and (not self._wire_moving
                                     or (self._last_decision is not None
                                         and self._last_decision.status == policy_mod.BLIND)):
                    self._scheduled_command = None
                    return True
                no_route = (self._last_decision is not None and
                            self._last_decision.reason in (policy_mod.NO_LOCAL_ROUTE, policy_mod.NO_ROUTE_CONTINUATION))
                if (active is not None and active.sent and active.dwa_origin is not None
                        and self._last_decision is not None
                        and self._last_decision.reason in (policy_mod.FEEDBACK_STALE, policy_mod.FEEDBACK_SWITCH)):
                    snapshot = self._observation_snapshot(with_capture_timing=True)
                    if self._continue_predicted_route(
                            active, snapshot, now_ms, timing=not self._route_feedback_missing(snapshot[2], now_ms)):
                        self._state.commanded = self._wire_twist
                        self._last_decision.values = list(active.message["values"])
                        self._last_decision.reason = "局部规划：按上一条指令预测运动，维持当前路线"
                        return True
                if (no_route and active is not None and active.camera_arc_end_ms is not None
                        and active.sent and now_ms < active.expires_ms and now < active.expires_at):
                    # There is no successor. The already swept packet can end
                    # on its own driver lease without an intermediate zero.
                    return True
                blocked_candidate = (diagnostic is not None
                                     and diagnostic.veto_reason in ("footprint_collision", "remembered_obstacle"))
                search_timed_out = (diagnostic is not None and diagnostic.decision_id == self._state.decision_id
                                    and self._last_decision is not None
                                    and self._last_decision.status in (policy_mod.ALIGNING, policy_mod.AVOIDING)
                                    and self._state.dwa_trace.get("fallback_reason") == "search_deadline"
                                    and diagnostic.veto_reason is None)
                if ((no_route or blocked_candidate or search_timed_out)
                        and self._retain_checked_route(self._scheduled_command, now_ms, check_outgoing_sweep=True)):
                    return True
                self._scheduled_command = None
                self._send_scheduled(dict(message, obs_stamp_ms=now_ms), now_ms, self._ttl_ms,
                                     diagnostic=self._diagnostic_for(message))
                return True
            previous = self._scheduled_command
            if (previous is not None and (previous.turn is not None or previous.leg is not None)
                    and previous.sent and (now >= previous.expires_at or now_ms >= previous.expires_ms)):
                self._cancel_scheduled_motion(stop=(now_ms, "速度指令窗口已到期", False))
                return False
            origin = self._dwa_for_message(message)
            camera_arc = command_only and self._state.camera_arc_selected
            if finish_ms is not None:
                if not (camera_arc or (origin is not None and origin.acceptance.route_points)):
                    return True
            else:
                origin = self._claim_dwa_output(message, origin)
            if (finish_ms is None and origin is not None and previous is not None and previous.repeat_until is not None
                    and previous.checking_new_target
                    and min(previous.expires_ms, previous.repeat_until[0]) - now_ms <= math.ceil(1000 / self._rate_hz)
                    and self._queue_route_candidate(message, origin, previous, now_ms)):
                # The controller already has a sweep in flight. Avoid taking
                # its last chance to publish with a locked first-send check.
                return True
            expires_ms = message["stamp_ms"] + message["ttl_ms"]
            max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms")
            if type(max_age) in (int, float) and 0 < max_age < math.inf:
                raw_end = message["obs_stamp_ms"] + max_age
                if self._config.state_evidence_schema == STATE_EVIDENCE_SCHEMA and raw_end < expires_ms:
                    _, depth, _, _ = self._observation_snapshot(with_capture_timing=True)
                    raw_end = self._visual_deadline(depth, message["obs_stamp_ms"], max_age,
                                                    origin.forward_check if origin else None)
                expires_ms = min(expires_ms, int(raw_end))
            scan = self._state.active_scan
            turn = None
            leg = self._state.executing_leg
            feedback = None
            depth_grid = None
            if (leg is not None and scan.receipt_only and scan.buffered_odom and scan.poses
                    and scan.pose_origin is None and leg.geometry is self._config.local_geometry
                    and self._state.use_body_mount is not True
                    and any(message["values"][:2]) and not message["values"][5]):
                feedback = replace(scan, poses=deque(scan.poses, maxlen=scan.poses.maxlen),
                                   views=deque(), phase="idle")
                if scan.current_frame:
                    expires_ms = min(expires_ms, scan.current_frame + self._config.depth_age_limit_ms)
                if (previous is not None and previous.leg is not None and previous.leg.geometry is leg.geometry
                        and previous.feedback.occluded_route == feedback.occluded_route):
                    depth_grid = previous.depth_grid
            else:
                leg = None
            if (scan.buffered_turn and scan.turn_sweep is not None and scan.poses
                    and message["values"][5] and not any(message["values"][1:5])
                    and (not message["values"][0] or scan.turn_sweep.twists is not None)):
                # Only the copied integration state belongs to the publisher.
                turn = replace(scan, poses=deque((scan.poses[-1],), maxlen=scan.poses.maxlen))
                if scan.current_frame:
                    expires_ms = min(expires_ms, scan.current_frame + self._config.depth_age_limit_ms)
            expires_at = now + max(0, min(message["ttl_ms"], expires_ms - now_ms)) / 1000
            previous_motion = (tuple(previous.message["values"][:2])
                               if previous is not None and previous.sent else (0., 0.))
            staged = self._staged_forward_check
            forward_check = staged[1] if staged is not None and staged[0] == message["seq"] else None
            work = _ScheduledCommand(
                dict(message, values=list(message["values"])), expires_ms, expires_at, turn,
                leg=leg, feedback=feedback, depth_grid=depth_grid,
                checked_pose=scan.pose if leg is not None else None, previous_motion=previous_motion,
                forward_check=forward_check, command_only=command_only,
                camera_arc_end_ms=expires_ms if camera_arc else None,
                dwa_origin=origin, diagnostic=diagnostic)
            if finish_ms is not None:
                if turn is None and leg is None and expires_ms > finish_ms:
                    active.successor = work
                return True
            self._scheduled_command = work
            if turn is None:
                # Deliver a new result immediately. The independent timer
                # can repeat the checked prefix while the next search runs.
                if (previous is not None and previous.repeat_until is not None and origin is not None
                        and (origin.acceptance.route_points or origin.acceptance.motion_guard.probe_region)):
                    work.previous_route = previous
                direct_handoff = (origin is None and forward_check is not None and not command_only
                                  and previous is not None and previous.sent and self._wire_moving
                                  and previous.message["seq"] == self._last_wire_seq)
                if direct_handoff:
                    work.previous_route = previous
                try:
                    self._dispatch_command()
                    if direct_handoff and not work.sent and self._scheduled_command is work:
                        self._scheduled_command = previous
                    if (camera_arc and not work.sent and self._scheduled_command is work
                            and previous is not None and previous.camera_arc_end_ms is not None
                            and previous.sent and time.monotonic() < previous.expires_at):
                        self._scheduled_command = previous
                finally:
                    work.previous_route = None
            return True

    def _check_scheduled_leg(self, work, now_ms, remaining_ms):
        with self._obs_lock:
            history = self._velocity_timeline or tuple(self._velocity_history)
            frame, ground = self._depth_map, self._depth_ground
            projection = self._depth_projection
            depth_ms = self._obstacle_observation_ms()
            source = self._depth_source_ns
            odom_ms = self._odom_ms
        config = self._config
        feedback, leg = work.feedback, work.leg
        stop = feedback.sync_buffered_motion(history, now_ms)
        if stop is not None:
            return stop
        if not 0 <= now_ms - odom_ms <= self._odom_max_age_ms:
            return "局部规划：运动反馈已到期，停车后重规划", True
        if (work.depth_grid is not None and source is not None and work.depth_grid[0] is not None
                and source <= work.depth_grid[0]):
            if source < work.depth_grid[0]:
                return "局部规划：深度帧顺序倒退，停车后重规划", True
            depth_ms = work.depth_grid[1]
        if not 0 <= now_ms - depth_ms < config.depth_age_limit_ms or not depth_mod.has_valid_returns(frame):
            return "局部规划：深度暂不可用，停车后重规划", True
        if (work.depth_grid is None or work.depth_grid[:2] != (source, depth_ms)
                or work.depth_grid[4] is not projection):
            observation = {"map": frame, "ground": ground, "grid_projection": projection}
            owner = self._publication_owner()
            with self._output_lock.preparing():
                grid = local_path.project_observation(observation, leg.geometry, require_valid_depth=True,
                                                      check_free_space=feedback.occluded_route)
                shadow = (local_path.occluded_cells(*grid, leg.geometry)
                          if feedback.occluded_route and grid is not None else None)
            if owner != self._publication_owner():
                return None
            work.depth_grid = (source, depth_ms, grid, shadow, projection)
        command = tuple(work.message["values"][:2])
        brake_horizon = (config.watchdog_ms + 50) / 1000
        horizon = brake_horizon + min(remaining_ms, config.depth_age_limit_ms) / 1000
        # The image was taken before this command. Cover motion since that
        # frame as well as the braking horizon, even if it is reused.
        previous = command if work.sent else work.previous_motion
        velocities = feedback.motion[:2], previous, command
        shadow = work.depth_grid[3]
        if shadow is not None and any(local_path.visible_prefix(
                ((0., 0.), (vx * horizon, -vy * horizon)), shadow) < 2 for vx, vy in velocities):
            return "局部规划：前进段进入遮挡区，等待新视角复检", True
        velocity = max(math.hypot(*v) for v in velocities)
        keep = policy_mod._keepout_m(config)
        radius = math.hypot(max(leg.geometry.front, leg.geometry.rear), keep)
        padding = (velocity + radius * abs(feedback.motion[2])) * (now_ms - depth_ms) / 1000
        reason = leg.check(feedback.pose, feedback.motion, previous, command, work.depth_grid[2],
                           keep, horizon, brake_horizon, padding=padding)
        if reason is not None:
            return reason, True
        remembered = feedback.remembered_hits
        if remembered is not None and remembered.any():
            radius = math.hypot(max(leg.geometry.front, leg.geometry.rear), keep) + velocity * horizon
            padding = (math.dist(feedback.pose[:2], work.checked_pose[:2])
                       + radius * (abs(feedback.pose[2] - work.checked_pose[2])
                                   + abs(feedback.motion[2]) * horizon))
            if not local_path.transition_clear((None, remembered), leg.geometry, keep,
                                               horizon, velocities, padding=padding):
                return "局部规划：执行段扫掠区有已记录障碍，停车后重规划", True
        return None

    def _renewal_measurements(self, history, window_ms):
        """Recent measured extrema and readout steps not explained by the response."""
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        if not history:
            return (), (0., 0., 0.), (False, False, False)
        receipt, source, _ = history[-1]
        if (type(receipt) is not int or type(source) is not int or not 0 < source <= receipt
                or any(type(row[0]) is not int or not 0 < row[0] <= receipt for row in history)):
            return None
        recent = tuple(row for row in history if receipt - row[0] <= gap)
        # Receipt-timed streams deliberately retain unknown component dates.
        # They break this window; skipping one would invent continuity across
        # the gap. Once its receipt is outside the window, newer complete
        # samples can establish their own evidence without reviving it.
        if any(type(stamp) is not int or not 0 < stamp <= seen
               or not 0 <= source - stamp <= gap for seen, stamp, _ in recent):
            return None
        if any(rate is None or len(rate) != 3 or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for value in rate) for _, _, rate in recent):
            return None
        rates = tuple(map(max, zip(self._config.motion_acceleration, self._config.motion_braking)))
        uncertainty = [0., 0., 0.]
        for before, after in zip(recent, recent[1:]):
            if (any(not 0 <= after[index] - before[index] <= gap for index in (0, 1))
                    or after[1] == before[1] and after[2] != before[2]):
                return None
            elapsed = max(after[0] - before[0], after[1] - before[1]) / 1000
            for axis, response in enumerate(rates):
                excess = abs(after[2][axis] - before[2][axis]) - response * elapsed
                if excess > response * gap / 1000:
                    return None
                if max(receipt - before[0], source - before[1]) <= window_ms:
                    # A previous acceleration or stop is not persistent
                    # readout noise at the current measured speed.
                    uncertainty[axis] = max(uncertainty[axis], excess)
        samples = tuple(rate for seen, stamp, rate in recent
                        if max(receipt - seen, source - stamp) <= window_ms)
        # Keep measured sign crossings across controller visits without
        # treating older, genuinely different speeds as the current state.
        crossing = tuple(min(axis) < 0. < max(axis) for axis in zip(*(rate for _, _, rate in recent)))
        return samples, tuple(uncertainty), crossing

    def _renewal_rate_bounds(self, measured, previous, command, window_ms, *, samples=(),
                             uncertainty=(0., 0., 0.), crossing=(False, False, False)):
        # Integrate the response limits for the observed duration of the check.
        # Quantized/noisy feedback is a measured interval, not a new physical
        # acceleration limit. Sweep its recent extrema as well as the response
        # during this finite check. Unknown axes never enter this interval.
        low, high = [], []
        axes = zip(measured, *samples)
        for readings, old, requested, accel, brake, error, crosses in zip(axes, previous, command,
                self._config.motion_acceleration, self._config.motion_braking, uncertainty, crossing):
            step = max(accel, brake) * window_ms / 1000 + error + 1e-12
            lower, upper = min(readings), max(readings)
            low.append(lower - step if min(lower, old, requested) < 0. or error or crosses else max(0., lower - step))
            high.append(upper + step if max(upper, old, requested) > 0. or error or crosses else min(0., upper + step))
        return tuple(low), tuple(high)

    def _renewal_feedback_window(self, proof, latest, now_ms, gap):
        before = proof.input_revision
        current = _motion_inputs(*latest[:3])
        comparable = before[0], current[1], before[2]
        if not _continuous_feedback_update(before, comparable, gap, stationary=False,
                                           speed_only=before[1][3:5] == (None, None)):
            return 0
        guard = proof.motion_guard
        history = current[1][-1]
        tail = history[history.index(before[1][-1][-1]) + 1:]
        # Receipt, source and check clocks may advance by different amounts.
        # Velocity readout steps need not equal exact physical acceleration.
        # Bound corrections by the existing full feedback-registration window;
        # the new sweep must then cover the actual recent measured extrema,
        # without claiming a larger actuator acceleration or a newer capture.
        receipt, source, measured = before[1][-1][-1]
        reach = tuple(max(a, b) * gap / 1000 + 1e-12
                      for a, b in zip(self._config.motion_acceleration, self._config.motion_braking))
        for next_receipt, next_source, rate in tail:
            if not all(abs(value - initial) <= bound for value, initial, bound in zip(rate, measured, reach)):
                return 0
            receipt, source = next_receipt, next_source
        return min(gap, max(now_ms - guard.checked_ms, receipt - before[1][-1][-1][0],
                            source - before[1][-1][-1][1]))

    def _check_route_control(self, origin, check, max_age, now_ms, snapshot, scan, diagnostics, *,
                             renew, packet_deadline_ms, target_refresh=False, cover_slower_feedback=False,
                             single_packet=False, retry_option=0, feedback_window_ms=0):
        odom = snapshot[2] or {}
        original = check.planning_guard
        current = policy_mod.dwa_grid_pose(scan, check.geometry, now_ms, odom)
        measured = odom_mod.planar_feedback(odom)
        if (original.pose is None or current is None or measured is None
                or not 0 <= now_ms - current.stamp_ms < min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
                or (check.motion_guard.pose is not None and current.stamp_ms < check.motion_guard.pose.stamp_ms)):
            diagnostics["reason"] = "no_feedback"
            return None, None
        try:
            transform = policy_mod.dwa_registration(
                original.pose, current, original.checked_ms, now_ms, check.geometry,
                (measured, self._wire_twist or measured), reference=policy_mod.dwa_pose_reference(scan, odom))
        except policy_mod.DwaFrameMismatch:
            diagnostics["reason"] = "geometry_mismatch"
            return None, None
        cfg = self._config
        route_transform = transform.at_pivot(check.geometry.pivot) if original.straight_entry else transform
        points = route_transform.points(origin.acceptance.route_points)
        nominal = policy_mod.passing_speed_limit(snapshot[1] or {}, cfg, now_ms,
                                                 math.hypot(*origin.acceptance.command[:2]))
        route_error = route_transform.error(math.hypot(*origin.acceptance.route_points[-1]))
        yaw_limit = (-policy_mod._scan_yaw_rate(cfg, 1.), policy_mod._scan_yaw_rate(cfg, -1.))
        track = self._state.tracker.track
        view_bearing = None
        blocker_exit = origin.acceptance.blocker_exit
        camera_detour = (cfg.use_lateral and origin.acceptance.locks_detour
                         and not origin.acceptance.corridor_corner and origin.acceptance.passage_exit is None)
        protect_view = (origin.target == "person"
                        and policy_mod.lateral_camera_detour(cfg, check.geometry, origin.acceptance))
        if ((camera_detour or protect_view) and track is not None
                and track.generation == original.generation and track.observed and track.navigation_range_known):
            yaw_limit = dwa.view_yaw_limits(yaw_limit, track.bearing_rad, cfg.half_fov_rad,
                                            original.prediction_horizon_s, protect_person_view=protect_view)
            if (camera_detour and blocker_exit is not None and abs(track.bearing_rad) > cfg.half_fov_rad / 2
                    and not local_path.passage_ahead(transform.points(blocker_exit))):
                view_bearing = track.bearing_rad
        checked = values = previous_values = None
        previous = self._wire_twist or original.previous
        best = None
        best_cost = math.inf
        swept_into_obstacle = bool(retry_option)
        skip_turn_samples = False
        keep_detour = self._state.committed_route is origin.acceptance
        (forward_floor, _), (lateral_floor, _) = policy_mod._local_velocity_limits(cfg, 1.)
        if origin.acceptance.route_recovery or origin.acceptance.preserve_clearance_command:
            vx, vy, wz = origin.acceptance.command
            values = [vx, vy, 0., 0., 0., wz]
            room = dwa.remaining_route_length(points) - route_error
            (_, max_x), (_, max_y) = policy_mod._local_velocity_limits(cfg, -1. if vy > 0 else 1.)
            if (room <= 0. or vx > max_x or abs(vy) > max_y or self._shape_command(values, previous) != values
                    or math.hypot(vx, vy) > nominal + 1e-8 or not yaw_limit[0] <= wz <= yaw_limit[1]):
                diagnostics["reason"] = "insufficient_room" if room <= 0. else "postcheck_veto"
                return None, None
            checked = self._recheck_dwa_motion(
                check, values, max_age, now_ms, snapshot, renew=renew, diagnostics=diagnostics, scan=scan,
                route_room=room, packet_deadline_ms=packet_deadline_ms, target_refresh=target_refresh,
                cover_slower_feedback=cover_slower_feedback, keep_detour=keep_detour, feedback_window_ms=feedback_window_ms)
            if checked is not None and checked[2]:
                evidence = checked[3].sweep_evidence
                if (diagnostics.pop("visual_command", values) != values
                        or checked[3].motion_guard.trace.command != (vx, vy, wz)
                        or evidence is not None and evidence.values != tuple(values)):
                    diagnostics["reason"] = "postcheck_veto"
                    return None, None
            return checked, values
        survey = None
        ramping_lateral = previous[1] if abs(measured[1]) < lateral_floor else 0.
        yaw_step = cfg.handoff_yaw_slew / self._rate_hz
        try_sidestep = (cfg.use_lateral and yaw_step < cfg.floor_wz_moving and view_bearing is None
                        and (previous[2] != 0. or abs(measured[2]) > policy_mod.STILL_YAW))
        can_crawl = ((cfg.use_lateral and cfg.floor_wz_moving > 0.)
                     or (not cfg.use_lateral and check.geometry.camera_approx))
        crawl = can_crawl and forward_floor <= nominal * dwa.ROUTE_CRAWL_SCALE
        options = dwa.pursuit_options(yaw_limit, fallback_scales=(dwa.ROUTE_CRAWL_SCALE,) if crawl else ())
        if single_packet:
            # Check the held heading at the same speed before slowing. Each
            # timer tick proves only one packet, within the existing lease.
            options = sorted(options, key=lambda option: -option[1])
        for index, (steering, scale) in enumerate(options):
            if index < retry_option:
                continue
            if scale == dwa.ROUTE_CRAWL_SCALE and (best is not None or not swept_into_obstacle):
                break
            hold_heading = steering != yaw_limit
            if hold_heading and not (try_sidestep or (best is None and swept_into_obstacle)):
                continue
            if skip_turn_samples and not hold_heading:
                continue
            tracked = dwa.track_route(
                points, nominal * scale, original.prediction_horizon_s, steering,
                body_origin=original.trace.body_poses[0][:2], lateral=cfg.use_lateral,
                yaw_floor=cfg.floor_wz_moving, lateral_floor=lateral_floor, view_bearing=view_bearing,
                steering_horizon=cfg.dwa_horizon_s if camera_detour and check.geometry.camera_approx else None,
                hold_heading=hold_heading, ramping_lateral=ramping_lateral, lateral_step=cfg.lateral_step,
                previous_yaw=previous[2], measured_yaw=measured[2], yaw_step=yaw_step)
            if tracked is None:
                break
            (vx, vy, wz), room = tracked
            (_, max_x), (_, max_y) = policy_mod._local_velocity_limits(cfg, -1. if vy > 0 else 1.)
            if max_y < lateral_floor:
                vy = 0.
            candidate = [min(vx, max_x), math.copysign(min(abs(vy), max_y), vy), 0., 0., 0., wz]
            candidate = self._shape_command(candidate, previous)
            if room <= route_error:
                break
            if (not any(candidate[:2]) or candidate == previous_values
                    or (hold_heading and not candidate[1] and not swept_into_obstacle)):
                continue
            previous_values = candidate
            diagnostics.pop("reason", None)
            checked = self._recheck_dwa_motion(
                check, candidate, max_age, now_ms, snapshot, renew=renew, diagnostics=diagnostics, scan=scan,
                route_room=room - route_error, packet_deadline_ms=packet_deadline_ms,
                cover_slower_feedback=(cover_slower_feedback or target_refresh or self._goal_beyond_local_grid(origin)),
                target_refresh=target_refresh, keep_detour=keep_detour, feedback_window_ms=feedback_window_ms)
            values = diagnostics.pop("visual_command", candidate)
            contact = diagnostics.get("reason") in ("footprint_collision", "remembered_obstacle")
            if single_packet:
                if (checked is not None and not checked[2] and contact
                        and (candidate[5] or previous[2] or retry_option) and index + 1 < len(options)):
                    diagnostics["next_pursuit_option"] = index + 1
                return checked, values
            if checked is not None and checked[2]:
                guard = checked[3].motion_guard
                result = guard.check
                if survey is None:
                    survey = local_path.ClearanceSurvey(*policy_mod._clearance_survey(
                        scan, cfg, check.geometry, odom, now_ms, current, measured, previous))
                layers = local_path.PreparedObstacleLayers(guard.observed, guard.remembered)
                profile = motion.stopping_clearance_profile(guard.trace, guard.footprint, layers,
                                                            dwa.PREFERRED_CLEARANCE_M, survey)
                cost = dwa.pursuit_cost(tuple(values[i] for i in (0, 1, 5)), previous, nominal, yaw_limit, result,
                                        profile=profile, lateral_camera=cfg.use_lateral and check.geometry.camera_approx)
                if cost < best_cost:
                    best_cost = cost
                    best = checked, values, diagnostics.copy()
                if (scale == 1. and profile.cost == 0.
                        and values[5] * previous[2] >= 0.):
                    if not try_sidestep:
                        break
                    skip_turn_samples = True
            else:
                reason = diagnostics.get("reason")
                swept_into_obstacle |= bool(contact and (wz or previous[2]))
                if (checked is None or reason not in
                        ("insufficient_room", "outside_grid", "footprint_collision", "remembered_obstacle",
                         "occluded_prefix", "target_standoff")
                        or (not (wz or previous[2] or try_sidestep) and not hold_heading
                            and reason not in ("insufficient_room", "target_standoff"))):
                    break
            if int(time.time() * 1000) >= packet_deadline_ms:
                break
        if best is not None:
            checked, values, selected_diagnostics = best
            diagnostics.clear()
            diagnostics.update(selected_diagnostics)
        if values is None:
            diagnostics.setdefault("reason", "route_end")
        return checked, values

    def _repeat_dwa_command(self, work):
        # Recompute the twist on the planner's frozen route from live feedback.
        # Its lifetime and the last admitted packet's watchdog are independent.
        with self._output_lock:
            origin = work.dwa_origin
            wire_seq = self._last_wire_seq
            now_ms = int(time.time() * 1000)
            started = time.monotonic()
            route_end, route_end_at = work.repeat_until or (work.expires_ms, work.expires_at)
            cutoff, cutoff_at = min(route_end, work.expires_ms), min(route_end_at, work.expires_at)
            if self._scheduled_command is not work or not self._continuing_dwa_output(origin):
                return
            check = origin.forward_check
            fixed_arc = self._fixed_arc(work)
            snapshot = self._observation_snapshot(with_capture_timing=True)
            if check.coast_deadline_ms is not None and not fixed_arc and origin.acceptance.route_points:
                if (now_ms < min(check.coast_deadline_ms, work.message["stamp_ms"] + work.message["ttl_ms"], cutoff)
                        and started < cutoff_at and not any(target_objects(snapshot[0], check.target, self._config))):
                    if self._continue_predicted_route(work, snapshot, now_ms, target_pending=True):
                        return
            if (not fixed_arc and origin.acceptance.route_points
                    and not self._config.use_obstacle_history and self._route_feedback_missing(snapshot[2], now_ms)):
                continued = self._continue_predicted_route(work, snapshot, now_ms)
                if continued is not False:
                    return
                if work.predicted_depth_ms is not None:
                    self._cancel_scheduled_motion(stop=(now_ms, "局部规划：预测续发复检未通过", False),
                                                  dwa_reason="predicted_route_veto")
                    return
            if (not fixed_arc and origin.acceptance.route_points
                    and cutoff - now_ms <= math.ceil(1000 / self._rate_hz)):
                if self._continue_predicted_route(work, snapshot, now_ms, timing=True):
                    return
                if self._state.target == "person" and self._continue_without_target(work, now_ms):
                    return
            if now_ms >= cutoff or started >= cutoff_at or (work.repeat_until is None and not fixed_arc):
                return
            revision = _motion_inputs(*snapshot[:3])
            odom = snapshot[2] or {}
            target_refresh = False
            if "received_speed_ms" in odom:
                speed_ms = odom.get("component_speed_ms")
                fresh_feedback = (type(speed_ms) is int and speed_ms == odom["received_speed_ms"]
                                  and check.motion_guard.checked_ms < speed_ms <= now_ms)
                source = observation_source(snapshot[0])
                target_refresh = (not fresh_feedback and type(speed_ms) is int
                                  and speed_ms == odom["received_speed_ms"]
                                  and 0 <= now_ms - speed_ms < min(self._odom_max_age_ms,
                                                                   self._config.max_feedback_gap_ms)
                                  and cutoff - now_ms <= math.ceil(2000 / self._rate_hz)
                                  and source is not None and check.target_source is not None
                                  and source > check.target_source and snapshot[3] > check.target_receipt_ms)
            else:
                sample = odom.get("source_sample_id")
                fresh_feedback = sample is not None and check.feedback_source is not None and sample > check.feedback_source
            new_scene = revision[0] != check.input_revision[0] or revision[2] != check.input_revision[2]
            if check.sweep_evidence is not None and revision == check.sweep_evidence.checked_revision:
                fresh_feedback = target_refresh = new_scene = False
            if not fresh_feedback and not target_refresh and not new_scene and odom:
                message = work.message
                deadline = min(cutoff, check.motion_guard.deadline_ms, message["stamp_ms"] + message["ttl_ms"])
                period = math.ceil(1000 / self._rate_hz)
                if (work.repeat_until is not None and origin.acceptance.followed_route and work.successor is None
                        and 0 < deadline - now_ms <= period and now_ms - message["stamp_ms"] >= period
                        and revision == check.input_revision and snapshot[3] == check.target_receipt_ms
                        and self._repeat_state_current(check, now_ms)
                        and self._dwa_publish_rejection(message, origin, now_ms) is None):
                    # Reuse exactly the admitted sweep, including its wire deadline.
                    packet = dict(message)
                    packet.pop("control_interface", None)
                    self._send_scheduled(packet, now_ms, deadline - now_ms,
                                         dwa_origin=origin, diagnostic=work.diagnostic)
                return
            feedback_window_ms = work.feedback_window_ms
            work.feedback_window_ms = 0
            work.checking_new_target = target_refresh
            # Keep scratch caches and pose registration local to this attempt.
            scan = self._freeze_motion_scan()
            max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
        # Projection and the full receive-watchdog/braking sweep may overlap
        # cancellation or a replacement plan. Reclaim the wire only afterwards.
        with self._output_lock.preparing():
            diagnostics = {}
            if (fresh_feedback or target_refresh) and not fixed_arc:
                checked, values = self._check_route_control(
                    origin, check, max_age, now_ms, snapshot, scan, diagnostics, renew=True,
                    packet_deadline_ms=cutoff, target_refresh=target_refresh, single_packet=True,
                    retry_option=work.pursuit_retry_option, feedback_window_ms=feedback_window_ms)
            else:
                # A new obstacle/target can veto the outstanding wire command even
                # if the driver has repeated its most recent speed measurement.
                values = work.message["values"]
                outgoing = check
                if fixed_arc and not any(target_objects(snapshot[0], origin.target, self._config)):
                    # Detector loss does not steer a committed corner. Depth still
                    # checks the actual packet's braking envelope.
                    outgoing = replace(check, motion_guard=replace(check.motion_guard,
                                                                   association=None, corner_only=True))
                checked = self._recheck_dwa_motion(outgoing, values, max_age, now_ms, snapshot, renew=not fixed_arc,
                                                   diagnostics=diagnostics, scan=scan,
                                                   packet_deadline_ms=work.message["stamp_ms"] + work.message["ttl_ms"],
                                                   check_outgoing=fixed_arc,
                                                   corner_route=origin.acceptance.route_points if fixed_arc else None)
        gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
        if not fixed_arc and (fresh_feedback or target_refresh) and checked is not None and checked[2]:
            latest = self._observation_snapshot(with_capture_timing=True)
            now_ms = int(time.time() * 1000)
            if now_ms >= cutoff or time.monotonic() >= cutoff_at:
                return
            proof, reason = self._reconcile_motion_proof(checked[3], latest, tuple(values),
                                                        now_ms=now_ms, deadline_at=cutoff_at)
            observed_window = (self._renewal_feedback_window(checked[3], latest, now_ms, gap)
                               if reason in ("no_feedback", "feedback_and_scene_changed") else 0)
            if observed_window:
                feedback_window_ms = max(feedback_window_ms, observed_window)
                # A changing report overtook the exact sweep. Recheck once on
                # the same lease, covering new samples in the stopped prediction.
                # The duration can stay equal while the measured interval changes.
                with self._output_lock:
                    if (self._scheduled_command is not work or self._last_wire_seq != wire_seq
                            or not self._continuing_dwa_output(origin)):
                        return
                    scan = self._freeze_motion_scan()
                with self._output_lock.preparing():
                    checked, values = self._check_route_control(
                        origin, check, max_age, now_ms, latest, scan, diagnostics, renew=True,
                        packet_deadline_ms=cutoff, target_refresh=target_refresh, single_packet=True,
                        feedback_window_ms=feedback_window_ms)
                latest = self._observation_snapshot(with_capture_timing=True)
                now_ms = int(time.time() * 1000)
                if checked is not None and checked[2]:
                    proof, reason = self._reconcile_motion_proof(
                        checked[3], latest, tuple(values), now_ms=now_ms, deadline_at=cutoff_at)
                    if reason in ("no_feedback", "feedback_and_scene_changed"):
                        # The retry itself may take longer than the first
                        # check. Keep that observation for the next bounded
                        # attempt instead of relearning the short window.
                        feedback_window_ms = max(feedback_window_ms,
                            self._renewal_feedback_window(checked[3], latest, now_ms, gap))
                else:
                    reason = diagnostics.get("reason", "postcheck_veto")
            if reason is not None:
                diagnostics["reason"] = "check_wire_region" if reason == "feedback_and_scene_changed" else reason
                checked = None
            else:
                checked = (*checked[:3], proof)
            snapshot, revision = latest, _motion_inputs(*latest[:3])
        reason = diagnostics.get("reason")
        if (not fixed_arc and (fresh_feedback or target_refresh) and (checked is None or not checked[2])
                and reason in ("target_range_unavailable", "target_standoff")):
            now_ms = int(time.time() * 1000)
            if now_ms < cutoff and time.monotonic() < cutoff_at:
                if (reason == "target_range_unavailable"
                        and self._repeat_feedback_admitted(
                            origin, check, (*revision[:2], check.input_revision[2]), work.message["values"], gap)
                        and _only_expired_views(check.memory_revision, policy_mod.dwa_memory_revision(
                            self._state.active_scan, now_ms), now_ms)):
                    return
                incumbent_reason = self._wire_sweep_reason(work, snapshot, now_ms)
                if incumbent_reason is None:
                    return
                diagnostics["reason"] = incumbent_reason
                checked = None
        with self._output_lock:
            if (self._scheduled_command is not work or work.dwa_origin is not origin
                    or self._last_wire_seq != wire_seq or not self._continuing_dwa_output(origin)):
                return
            now_ms = int(time.time() * 1000)
            work.feedback_window_ms = feedback_window_ms
            if fresh_feedback or target_refresh:
                work.pursuit_retry_option = 0
            if checked is None or not checked[2]:
                reason = diagnostics.get("reason", "postcheck_veto")
                if checked is None and diagnostics.get("reason") != "target_standoff":
                    latest = self._observation_snapshot(with_capture_timing=True)
                    if revision != _motion_inputs(*latest[:3]) or latest[3] != snapshot[3]:
                        return
                if (reason in ("target_missing", "target_range_unavailable")
                        and self._continue_without_target(work, now_ms)):
                    return
                if (reason == "target_missing" and not fixed_arc and now_ms < cutoff
                        and time.monotonic() < cutoff_at and any(target_objects(snapshot[0], origin.target, self._config))
                        and self._repeat_feedback_admitted(
                            origin, check, (*revision[:2], check.input_revision[2]), work.message["values"], gap)
                        and _only_expired_views(check.memory_revision, policy_mod.dwa_memory_revision(
                            self._state.active_scan, now_ms), now_ms)):
                    # The visible detector update alone cannot revoke this
                    # packet's admitted motion. Wait for the next checked view.
                    return
                if (diagnostics.get("reason") == "target_missing" and isinstance(snapshot[0], Mapping)
                        and revision[0] == check.input_revision[0]
                        and not any(target_objects(snapshot[0], origin.target, self._config))
                        and self._hold_route_for_search(work, now_ms, rejected=origin)):
                    return
                if ((fresh_feedback or target_refresh) and not fixed_arc
                        and reason in ("check_wire_region", "footprint_collision", "remembered_obstacle", "insufficient_room",
                                       "outside_grid", "occluded_prefix", "coverage_lost")):
                    owner = self._publication_owner()
                    with self._output_lock.preparing():
                        incumbent_reason = self._wire_sweep_reason(work, snapshot, now_ms)
                    if owner != self._publication_owner():
                        return
                    if incumbent_reason is None:
                        work.pursuit_retry_option = diagnostics.get("next_pursuit_option", 0)
                        return
                    reason = incumbent_reason
                if reason in _DISCARD_WITHOUT_STOP:
                    # Leave the already sent packet on its original deadline.
                    # The next tick can try new evidence without renewing it here.
                    return
                self._cancel_scheduled_motion(stop=(now_ms, "局部规划：续发复检未通过", False),
                                              dwa_reason=reason)
                return
            track = self._state.tracker.track
            if (fixed_arc or not (fresh_feedback or target_refresh) or track is None or not track.observed
                    or (target_refresh and checked[3].target_ms <= check.target_ms)):
                return
            obs_ms, deadline, _, proof = checked
            remaining = min(deadline - now_ms, cutoff - now_ms, int((cutoff_at - time.monotonic()) * 1000))
            if remaining <= 0:
                return
            message = dict(work.message, values=values, obs_stamp_ms=obs_ms)
            message.pop("control_interface", None)
            tracked_origin = replace(origin, forward_check=proof, tracking_command=tuple(values[i] for i in (0, 1, 5)))
            if proof.motion_guard.trace.initial_body_bounds is not None:
                work.feedback_window_ms = feedback_window_ms
            self._send_scheduled(message, now_ms, remaining, dwa_origin=tracked_origin,
                                 diagnostic=work.diagnostic, repeat_feedback=odom)

    def _repeat_feedback_admitted(self, origin, proof, revision, values, gap):
        return (revision == proof.input_revision
                or _continuous_feedback_update(proof.input_revision, revision, gap, stationary=False, unchanged=True)
                or _speed_only_feedback_within_sweep(proof, revision, values, gap, int(time.time() * 1000))
                or _slower_forward_within_sweep(proof, revision, gap)
                or (self._goal_beyond_local_grid(origin) and _feedback_within_sweep(proof, revision, values, gap)))

    def _repeat_state_current(self, proof, now_ms):
        return (_only_expired_views(proof.memory_revision, policy_mod.dwa_memory_revision(
                    self._state.active_scan, now_ms), now_ms)
                and policy_mod.dwa_target_revision(self._state) == proof.target_revision)

    def _queue_route_candidate(self, message, origin, previous, now_ms):
        if (previous is None or previous.repeat_until is None or origin.handoff
                or not origin.acceptance.route_points or not origin.forward_check.renewable
                or origin.forward_check.planning_guard.association is None
                or origin.forward_check.planning_guard.pose is None
                or not self._retain_checked_route(previous, now_ms)):
            return False
        self._pending_route = message, origin
        return True

    def _dispatch_route_candidate(self):
        with self._output_lock:
            pending, previous = self._pending_route, self._scheduled_command
            if pending is None:
                return False
            message, origin = pending
            now_ms = int(time.time() * 1000)
            now = time.monotonic()
            if (previous is None or previous.repeat_until is None or not self._continuing_dwa_output(previous.dwa_origin)
                    or self._dwa_publish_rejection(message, origin, now_ms, sent=True) is not None
                    or now_ms >= min(previous.expires_ms, previous.repeat_until[0])
                    or now >= min(previous.expires_at, previous.repeat_until[1])):
                self._pending_route = None
                self._veto_dwa(origin, "superseded")
                return False
            check = origin.forward_check
            planned = check.planning_guard
            route_end = planned.checked_ms + round(planned.prediction_horizon_s * 1000)
            route_end_at = now + (route_end - now_ms) / 1000
            handoff_cutoff = min(previous.expires_ms, previous.repeat_until[0])
            handoff_cutoff_at = min(previous.expires_at, previous.repeat_until[1])
            if now_ms >= route_end:
                self._pending_route = None
                self._veto_dwa(origin, "publish_expired")
                return False
            scan = self._freeze_motion_scan()
            max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
            snapshot = self._observation_snapshot(with_capture_timing=True)
            owner = self._publication_owner()
            feedback_window_ms = previous.feedback_window_ms
        diagnostics = {}
        with self._output_lock.preparing():
            checked, values = self._check_route_control(origin, check, max_age, now_ms, snapshot, scan, diagnostics,
                                                   renew=True, single_packet=True, packet_deadline_ms=route_end,
                                                   cover_slower_feedback=handoff_cutoff - now_ms <= math.ceil(1000 / self._rate_hz),
                                                   feedback_window_ms=feedback_window_ms)
        with self._output_lock:
            if owner != self._publication_owner() or self._pending_route is not pending:
                return False
            self._pending_route = None
            now_ms = int(time.time() * 1000)
            now = time.monotonic()
            if now_ms >= handoff_cutoff or now >= handoff_cutoff_at:
                self._veto_dwa(origin, "publish_expired")
                return False
            if checked is None or not checked[2]:
                self._veto_dwa(origin, diagnostics.get("reason", "postcheck_veto"))
                return False
            obs_ms, deadline, _, proof = checked
            remaining = min(deadline - now_ms, int((route_end_at - now) * 1000))
            if remaining <= 0:
                self._veto_dwa(origin, "publish_expired")
                return False
            candidate = dict(message, values=values, stamp_ms=now_ms, obs_stamp_ms=obs_ms, ttl_ms=remaining)
            origin = replace(origin, forward_check=proof, tracking_command=tuple(values[i] for i in (0, 1, 5)))
            rejection = self._dwa_publish_rejection(candidate, origin, now_ms)
            if rejection is not None:
                self._veto_dwa(origin, rejection)
                return False
            work = _ScheduledCommand(candidate, now_ms + remaining, now + remaining / 1000, None,
                                     forward_check=proof, dwa_origin=origin, diagnostic=origin.diagnostic,
                                     repeat_until=(route_end, route_end_at), previous_route=previous,
                                     feedback_window_ms=feedback_window_ms)
            self._scheduled_command = work
            self._send_scheduled(candidate, now_ms, remaining, dwa_origin=origin, repeat_feedback=snapshot[2])
            work.previous_route = None
            if self._continuing_dwa_output(origin):
                work.sent = True
                return True
            if self._scheduled_command is work:
                # A candidate uses its own full physical proof, but its observed
                # check duration remains useful to the next candidate. Losing
                # that hint here repeatedly restarts every handoff at zero.
                previous.feedback_window_ms = max(previous.feedback_window_ms, work.feedback_window_ms)
                self._scheduled_command = previous
                self._veto_dwa(origin, "stale_observation")
            return False

    def _prepare_camera_arc(self, work, now_ms):
        snapshot = self._observation_snapshot(with_capture_timing=True)
        depth = snapshot[1]
        if depth is None or depth["frame_id"] <= work.camera_successor_frame:
            return False
        work.camera_successor_frame = depth["frame_id"]
        age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
        if (work.forward_check is None or policy_mod.apply_deadband(
                work.message["values"], self._deadband_for(work.message["values"])) != work.message["values"]):
            return False
        candidate = self._plan_camera_successor(work.forward_check, work.message["values"], age, now_ms,
                                                 snapshot=snapshot)
        if candidate is None:
            return False
        obs_ms, deadline, proof, values = candidate
        with self._output_lock:
            now_ms = int(time.time() * 1000)
            now = time.monotonic()
            remaining = deadline - now_ms
            if (self._scheduled_command is not work or work.successor is not None
                    or remaining <= 0
                    or now >= work.expires_at or now_ms >= work.expires_ms
                    or deadline <= work.camera_arc_end_ms):
                return False
            message = dict(work.message, stamp_ms=now_ms, obs_stamp_ms=obs_ms, ttl_ms=remaining,
                           values=values)
            message.pop("control_interface", None)
            work.successor = _ScheduledCommand(
                message, deadline, now + remaining / 1000, None, forward_check=proof,
                command_only=True, camera_arc_end_ms=deadline, diagnostic=work.diagnostic)
            return True

    def _dispatch_command(self):
        camera_to_prepare = None
        with self._output_lock:
            active = self._scheduled_command
            now_ms = int(time.time() * 1000)
            if active is not None and active.pending_pair is not None:
                if active is self._wire_work:
                    self._dispatch_pending_pair(active, now_ms)
                return
            too_close = False
            if active is not None and active.sent and self._wire_moving and active.forward_check is not None:
                current, too_close = self._prepare_for_owner(
                    self._outgoing_person_standoff, active.forward_check, active.message["values"], now_ms,
                    min(active.expires_ms, active.message["stamp_ms"] + active.message["ttl_ms"]),
                    self._observation_snapshot(with_capture_timing=True))
                if not current:
                    return
            if too_close:
                self._cancel_scheduled_motion(stop=(now_ms, "局部规划：目标间距不足，停车", True),
                                              dwa_reason="target_standoff")
                return
            executing = self._arc_in_progress(active, now_ms)
            if (active is not None and active.camera_arc_end_ms is not None and active.sent
                    and active.successor is None and active.forward_check is not None
                    and self._running and self._publisher is not None and not self._output_blocked and not self._paused
                    and self._wire_moving and now_ms < active.expires_ms and time.monotonic() < active.expires_at
                    and active.camera_arc_end_ms - now_ms <= 1000 / self._rate_hz):
                camera_to_prepare = active
            elif not executing and active is not None and active.successor is not None:
                work, active.successor = active.successor, None
                remaining = min(work.expires_ms - now_ms, round((work.expires_at - time.monotonic()) * 1000))
                if (remaining > 0 and not self._output_blocked and not self._paused
                        and self._running and self._publisher is not None
                        and (work.dwa_origin is None or self._dwa_publish_rejection(
                            work.message, work.dwa_origin, now_ms) is None)):
                    self._scheduled_command = work
                    work.previous_route = active
                    published = self._published
                    self._send_scheduled(work.message, now_ms, remaining, dwa_origin=work.dwa_origin,
                                         diagnostic=work.diagnostic)
                    work.previous_route = None
                    if self._published > published and self._wire_moving:
                        work.sent = True
                        return
                    if self._scheduled_command is work:
                        self._scheduled_command = active
            if (active is not None and active.dwa_origin is None and active.expiry_stop_reason == "target_missing"
                    and self._last_decision is not None and self._last_decision.target_pending
                    and self._continue_without_target(active, now_ms)):
                return
        if camera_to_prepare is not None:
            if self._prepare_camera_arc(camera_to_prepare, now_ms):
                self._dispatch_command()
            return
        if self._dispatch_route_candidate():
            return
        work = self._scheduled_command
        if (work is not None and work.sent and work.dwa_origin is not None
                and (work.repeat_until is not None or self._fixed_arc(work)
                     or work.dwa_origin.acceptance.route_points)):
            with self._output_lock:
                if self._scheduled_command is not work or work.checking:
                    return
                work.checking = True
                pending_before = self._pending_route
            try:
                self._repeat_dwa_command(work)
            finally:
                with self._output_lock:
                    finish_handoff = work.checking_new_target
                    work.checking_new_target = False
                    work.checking = False
            if self._scheduled_command is not work:
                return
            if (finish_handoff and self._pending_route is not None and self._pending_route is not pending_before
                    and self._dispatch_route_candidate()):
                return
        with self._output_lock:
            if not self._running or self._publisher is None:
                return
            now_ms = int(time.time() * 1000)
            work = self._scheduled_command
            if work is not None and work.stop_reason is not None:
                # A stop is still owed even while paused or after the motion's
                # deadline. Each timer dispatch attempts exactly one packet.
                if self._send_scheduled(None, now_ms, self._ttl_ms,
                                        dwa_origin=work.dwa_origin, diagnostic=work.diagnostic,
                                        stop_reason=work.stop_reason):
                    if self._scheduled_command is work:
                        self._scheduled_command = None
                return
            if work is None:
                return
            if self._output_blocked or self._paused:
                return
            remaining_ms = min(work.expires_ms - now_ms, round((work.expires_at - time.monotonic()) * 1000))
            if work.command_only and work.turn is None and work.leg is None:
                if remaining_ms <= 0 or now_ms < work.message["stamp_ms"]:
                    self._scheduled_command = None
                    return
                if work.sent:
                    if work.camera_arc_end_ms is None:
                        self._repeat_command_only(work, now_ms)
                    return
            rejection = (self._dwa_publish_rejection(work.message, work.dwa_origin, now_ms, sent=work.sent)
                         if work.dwa_origin is not None else None)
            stop = (rejection, False) if rejection is not None else None
            if stop is None and (work.turn is not None and not work.sent and not self._wire_moving
                    and now_ms >= work.message["stamp_ms"]
                    and remaining_ms < math.ceil(1000 / self._rate_hz)):
                stop = (_UNSENT_TURN, False)
            elif stop is None and (remaining_ms <= 0 or now_ms < work.message["stamp_ms"]):
                stop = ("速度指令窗口已到期", False)
            elif stop is None and work.sent and work.dwa_origin is not None:
                # Eligible repeats already ran outside the output lock above.
                return
            elif stop is None and work.turn is not None:
                with self._obs_lock:
                    history = self._velocity_timeline or tuple(self._velocity_history)
                    depth_ok = (0 <= now_ms - self._obstacle_observation_ms() < self._config.depth_age_limit_ms
                                and depth_mod.has_valid_returns(self._depth_map))
                if depth_ok:
                    stop = work.turn.check_turn_feedback(history, now_ms, self._config.wz_max)
                else:
                    stop = (DEPTH_RECHECK_HOLD, True)
            elif stop is None and work.leg is not None:
                owner = self._publication_owner()
                stop = self._check_scheduled_leg(work, now_ms, remaining_ms)
                if owner != self._publication_owner():
                    return
                now_ms = int(time.time() * 1000)
                remaining_ms = min(work.expires_ms - now_ms,
                                   round((work.expires_at - time.monotonic()) * 1000))
                if remaining_ms <= 0 or now_ms < work.message["stamp_ms"]:
                    stop = ("速度指令窗口已到期", False)
                elif stop is None and now_ms - work.feedback.poses[-1][0] > work.feedback.max_feedback_gap_ms:
                    stop = ("局部规划：运动反馈已到期，停车后重规划", True)
            renewed = False
            recheck_diagnostics = {}
            may_renew = (work.camera_arc_end_ms is None and work.forward_check is not None and work.forward_check.renewable
                         and not (work.dwa_origin is not None and (work.dwa_origin.acceptance.angle_controlled
                                                                 or work.dwa_origin.acceptance.corridor_corner))
                         and remaining_ms <= math.ceil(2000 / self._rate_hz))
            if stop is None and may_renew:
                max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
                # The final timer visit can be arbitrarily close to cutoff.
                # Start matching new target evidence in the full recheck window.
                refresh_direct = (work.sent and work.dwa_origin is None and work.turn is None and work.leg is None
                                  and work.forward_check.direct_association is not None
                                  and not self._state.failed_reason)
                snapshot = self._observation_snapshot(with_capture_timing=True) if refresh_direct else None
                current_owner, checked = self._prepare_for_owner(self._recheck_forward_with_feedback, work.forward_check, work.message["values"],
                                                max_age, now_ms, allow_same_depth=True,
                                                diagnostics=recheck_diagnostics, snapshot=snapshot,
                                                refresh_direct=refresh_direct)
                if not current_owner:
                    return
                now_ms = int(time.time() * 1000)
                remaining_ms = min(work.expires_ms - now_ms,
                                   round((work.expires_at - time.monotonic()) * 1000))
                if (refresh_direct and checked is not None and checked[2]
                        and checked[3].target_ms != work.forward_check.target_ms):
                    # Only a completed check can replace the running window.
                    latest = self._observation_snapshot(with_capture_timing=True)
                    revision = _motion_inputs(*snapshot[:3])
                    current = _motion_inputs(*latest[:3])
                    gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
                    if (remaining_ms > 0 and latest[3] == snapshot[3] and current != revision
                            and (current[0] != revision[0] or _continuous_feedback_update(
                                 revision, current, gap, stationary=False))):
                        # Keep the matched range and check the latest depth or
                        # measured twist before the outgoing window closes.
                        obs_ms, deadline, _, newer = checked
                        physical = newer.direct_sweep
                        if physical is None:
                            checked = None
                        else:
                            current_owner, result = self._prepare_for_owner(
                                self._reconcile_motion_proof, physical, latest, tuple(newer.direct_values),
                                now_ms=now_ms, deadline_at=work.expires_at)
                            if not current_owner:
                                return
                            physical, reason = result
                            if (reason == "check_wire_region" or reason == "no_feedback" and revision[0] != current[0]
                                    and tuple(work.message["values"]) == newer.direct_values):
                                # A malformed newer speed report cannot authorize the
                                # candidate. A new obstacle can still revoke actual motion.
                                current_owner, hazard = self._prepare_for_owner(
                                    self._wire_sweep_reason, work, latest, now_ms)
                                if not current_owner:
                                    return
                                reason = hazard or "stale_observation"
                                if hazard in ("geometry_mismatch", "superseded"):
                                    reason = "coverage_lost"
                            if physical is None:
                                checked = None
                                if reason not in _DISCARD_WITHOUT_STOP:
                                    recheck_diagnostics["reason"] = reason
                            else:
                                checked = (obs_ms, deadline, True,
                                           replace(newer, direct_sweep=physical, input_revision=current))
                        now_ms = int(time.time() * 1000)
                        remaining_ms = min(work.expires_ms - now_ms,
                                           round((work.expires_at - time.monotonic()) * 1000))
                        revision = current
                        latest = self._observation_snapshot(with_capture_timing=True)
                        current = _motion_inputs(*latest[:3])
                    track = self._state.tracker.track
                    association, _ = work.forward_check.direct_association
                    if (remaining_ms <= 0 or self._state.failed_reason or self._state.reacquire_generation is not None
                            or track is None or not track.observed or track.generation != association.generation
                            or latest[3] != snapshot[3] or current != revision):
                        checked = None
                if (checked is None and recheck_diagnostics.get("reason") == "target_missing"
                        and self._continue_without_target(work, now_ms)):
                    return
                if checked is None and recheck_diagnostics.get("reason"):
                    stop = ("局部规划：续发所用目标或运动约束已失效", True)
                # The old window can elapse while a new observation is
                # being checked. A still-valid new check has its own deadline.
                if checked is not None and checked[0] <= now_ms < checked[1]:
                    obs_ms, deadline, clear, newer = checked
                    if not clear:
                        stop = ("局部规划：续发前扫掠复检发现障碍", True)
                        recheck_diagnostics.setdefault("reason", "footprint_collision")
                    elif min(now_ms + self._ttl_ms, deadline) > now_ms + remaining_ms:
                        if work.dwa_origin is None:
                            packet = dict(work.message, obs_stamp_ms=obs_ms)
                            if newer.direct_values is not None:
                                packet["values"] = list(newer.direct_values)
                            packet.pop("control_interface", None)
                            self._send_scheduled(packet, now_ms, min(self._ttl_ms, deadline-now_ms),
                                                 diagnostic=work.diagnostic, direct_candidate=newer)
                            return
                        work.forward_check = newer
                        work.message = dict(work.message, obs_stamp_ms=obs_ms)
                        if newer.direct_values is not None:
                            work.message["values"] = list(newer.direct_values)
                        remaining_ms = min(self._ttl_ms, deadline - now_ms)
                        if work.dwa_origin is not None:
                            work.message = dict(work.message, stamp_ms=now_ms, ttl_ms=remaining_ms)
                            work.dwa_origin = replace(work.dwa_origin, forward_check=newer)
                        work.expires_ms = now_ms + remaining_ms
                        work.expires_at = time.monotonic() + remaining_ms / 1000
                        renewed = True
                    elif work.dwa_origin is not None:
                        work.forward_check = newer
                        work.dwa_origin = replace(work.dwa_origin, forward_check=newer)
                if stop is None and remaining_ms <= 0:
                    stop = ("速度指令窗口已到期", False)
            if stop is not None:
                reason = rejection or recheck_diagnostics.get("reason")
                if reason is None and remaining_ms <= 0:
                    reason = work.expiry_stop_reason or "publish_expired"
                self._cancel_scheduled_motion(stop=(now_ms, *stop), dwa_reason=reason)
                return
            # Turns and fixed legs can repeat within the existing window.
            # Other forward motion requires a newly checked observation.
            if not work.sent or renewed or work.turn is not None or work.leg is not None:
                message = work.message
                if work.sent and "control_interface" in message:
                    message = message.copy()
                    del message["control_interface"]
                published = self._published
                written = self._send_scheduled(message, now_ms, remaining_ms,
                                               dwa_origin=work.dwa_origin, diagnostic=work.diagnostic)
                if (work.camera_arc_end_ms is not None
                        or (work.dwa_origin is not None and work.dwa_origin.acceptance.route_points)):
                    written = self._published > published and self._wire_moving
                # A staged direct handoff is acknowledged by its own successful wire write.
                if work.previous_route is None or work.dwa_origin is not None:
                    work.sent = work.sent or written
                if (work.dwa_origin is not None and self._wire_dwa_origin is not None
                        and self._wire_dwa_origin.identity == work.dwa_origin.identity):
                    work.dwa_origin = self._wire_dwa_origin
                    work.forward_check = self._wire_dwa_origin.forward_check

    def _repeat_command_only(self, work, now_ms):
        """Check new depth before repeating an unexpired camera-frame approach."""
        check = work.forward_check
        if check is None or not check.renewable or not self._wire_moving:
            return
        max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
        snapshot = self._observation_snapshot(with_capture_timing=True)
        diagnostics = {}
        checked = self._recheck_forward(check, work.message["values"], max_age, now_ms,
                                        snapshot=snapshot, diagnostics=diagnostics, command_only=True,
                                        handoff_deadline_ms=work.expires_ms)
        now_ms = int(time.time() * 1000)
        reason = diagnostics.get("reason")
        if checked is not None and not checked[2]:
            reason = "footprint_collision"
        if reason is not None:
            self._cancel_scheduled_motion(stop=(now_ms, "局部规划：续发复检触发停车", True),
                                          dwa_reason=reason)
            return
        if checked is None:
            return
        _, deadline, _, newer = checked
        remaining = min(work.expires_ms - now_ms, deadline - now_ms,
                        round((work.expires_at - time.monotonic()) * 1000))
        # New depth may veto the outgoing motion. Only the original, still
        # current target observation can authorize it to be sent again.
        latest = self._observation_snapshot(with_capture_timing=True)
        if (remaining <= 0 or latest[3] != check.target_receipt_ms or latest[1] is None
                or _motion_inputs(*latest[:3])[2] != _motion_inputs(*snapshot[:3])[2]
                or (latest[1]["frame_id"], latest[1].get("source_stamp_ns")) != (newer.frame_id, newer.source_id)):
            return
        message = dict(work.message)
        message.pop("control_interface", None)
        self._send_scheduled(message, now_ms, remaining, diagnostic=work.diagnostic, direct_candidate=newer)

    def _next_wire_seq(self, requested):
        """Allocate under the output lock, including attempts the transport may lose."""
        self._wire_seq = max(self._wire_seq + 1, requested)
        return self._wire_seq

    def _send_scheduled(self, message, now_ms, ttl_ms, *, dwa_origin=None, diagnostic=None, stop_reason=None,
                        repeat_feedback=None, prediction=None, direct_candidate=None):
        """Serialize wire sequence numbers for plan results and checked repeats."""
        seq = message["seq"] if message is not None else 0
        if self._command_timer is not None:
            seq = self._next_wire_seq(seq)
        if message is None:
            packet = build_message(seq=seq, values=[0.] * ACTION_DIM, mode=CONTROL_MODE,
                                   dof=ACTION_DIM, source=f"mcp__actucore__{self.PREFIX}",
                                   stamp_ms=now_ms, obs_stamp_ms=now_ms, ttl_ms=ttl_ms,
                                   priority=int(self._cfg.get("priority", 50)))
        else:
            packet = dict(message, seq=seq, stamp_ms=now_ms, ttl_ms=ttl_ms)
        owner = self._publication_owner()
        try:
            if prediction is not None:
                moving = self._publish_checked_command(packet, dwa_origin, diagnostic, stop_reason, prediction=prediction)
            elif direct_candidate is not None:
                moving = self._publish_command(packet, diagnostic=diagnostic, direct_candidate=direct_candidate)
            else:
                moving = (self._publish_command(packet, dwa_origin=dwa_origin, diagnostic=diagnostic,
                                            stop_reason=stop_reason, repeat_feedback=repeat_feedback)
                      if dwa_origin is not None or diagnostic is not None
                      else self._publish_command(packet))
        except Exception as error:                            # noqa: BLE001
            if owner != self._publication_owner():
                return False
            log.warning("navi velocity publish failed: %s", error)
            pending_stop = self._scheduled_command is not None and self._scheduled_command.stop_reason is not None
            if dwa_origin is not None and any(packet["values"]) and not pending_stop:
                self._cancel_scheduled_motion(stop=(now_ms, "局部规划：速度发布失败，等待重规划", False),
                                              dwa_reason="publish_error")
            return False
        self._wire_moving = moving if isinstance(moving, bool) else any(packet["values"])
        return True

    def _cancel_scheduled_motion(self, *, block=False, stop=None, dwa_reason=None):
        with self._output_lock:
            self._pending_route = None
            work = self._scheduled_command
            origin = ((work.dwa_origin if work is not None else None)
                      or (self._staged_dwa_command[1] if self._staged_dwa_command is not None else None)
                      or self._wire_dwa_origin)
            diagnostic = work.diagnostic if work is not None else self._wire_diagnostic
            reason = ((work.stop_reason if work is not None else None)
                      or dwa_reason or ("postcheck_veto" if stop is not None else "superseded"))
            if origin is not None:
                self._veto_dwa(origin, reason)
            elif diagnostic is not None and stop is not None:
                self._dwa_event(diagnostic, "veto", reason)
            self._output_epoch += 1
            self._output_blocked |= block
            timed_motion = (work is not None and work.sent
                            and (work.turn is not None or work.leg is not None
                                 or (origin is not None and origin.acceptance.angle_controlled)))
            if (not block and not timed_motion and dwa_reason in _DISCARD_WITHOUT_STOP
                    and (work is None or work.stop_reason is None)):
                self._output_stop = stop
                self._scheduled_command = None
                return
            if self._command_timer is None:
                if origin is not None and self._wire_moving and self._publisher is not None:
                    now = time.time()
                    try:
                        self._publish_command(self._command_message([0.] * ACTION_DIM, now, int(now * 1000)),
                                              dwa_origin=origin, diagnostic=diagnostic, stop_reason=reason)
                    except Exception as error:                # noqa: BLE001
                        log.warning("navi stop command failed: %s", error)
                return
            self._output_stop = stop
            self._scheduled_command = None
            if stop is not None:
                log.info("navi velocity hold: %s", stop[1])
            if self._wire_moving and self._publisher is not None:
                self._send_scheduled(None, int(time.time() * 1000), self._ttl_ms,
                                     dwa_origin=origin, diagnostic=diagnostic, stop_reason=reason)

    def _publish_command(self, message, *, dwa_origin=None, diagnostic=None, stop_reason=None, repeat_feedback=None,
                         direct_candidate=None):
        with self._output_lock:
            return self._publish_checked_command(message, dwa_origin, diagnostic, stop_reason, repeat_feedback=repeat_feedback,
                                                 direct_candidate=direct_candidate)

    def _publish_checked_command(self, message, dwa_origin, diagnostic, stop_reason, *,
                                 repeat_feedback=None, prediction=None, direct_candidate=None):
        from std_msgs.msg import String

        if "state_evidence" in message:
            # A retry may copy the earlier packet, including its wire proof.
            # Only this write's verified trace can supply an estimate.
            message = message.copy()
            del message["state_evidence"]
        entered_ms, entered_at = int(time.time()*1000), time.monotonic()
        direct_packet_end_at = entered_at + (message["stamp_ms"] + message["ttl_ms"] - entered_ms)/1000
        with self._obs_lock:
            target_generation, target_evidence = self._pair_generation, self._usable_target_pair()
        renewed_first_send = False
        origin = dwa_origin
        if origin is None and diagnostic is None:
            origin = self._dwa_for_message(message)
            diagnostic = self._diagnostic_for(message) if self._command_timer is None else None
        if not any(message["values"]) and diagnostic is None and origin is None:
            origin, diagnostic = self._wire_dwa_origin, self._wire_diagnostic
        if origin is not None and origin.handoff and any(message["values"]):
            origin = self._claim_dwa_output(message, origin)
        if origin is not None:
            diagnostic = origin.diagnostic
        if (stop_reason is None and diagnostic is not None and diagnostic.discarded_proposal
                and not any(message["values"])):
            return self._wire_moving
        if (prediction is not None and origin is None
                and (message["values"] != prediction.work.message["values"] or not self._prediction_inputs_current(prediction))):
            return self._wire_moving
        work = self._scheduled_command
        plan_seq = work.message["seq"] if self._command_timer is not None and work else message["seq"]
        checked_motion_revision = next((rev for seq, rev in reversed(self._command_motion_revisions)
                                        if seq == plan_seq), 0)
        straight_handoff = None
        direct_proof = None
        check = None
        direct_dependencies = ()
        direct_wire_check = None
        range_revision = (prediction.work.forward_check.range_revision if prediction is not None
                          and prediction.work.forward_check is not None else None)
        shaped_revision = None
        if origin is None and prediction is None and any(message["values"][:2]):
            work = self._scheduled_command
            staged = self._staged_forward_check
            if direct_candidate is not None:
                check = direct_candidate
            elif self._command_timer is not None and work is not None:
                check = work.forward_check
            elif staged is not None and staged[0] == message["seq"]:
                check = staged[1]
            if check is not None:
                now_ms = int(time.time() * 1000)
                snapshot = self._observation_snapshot(with_capture_timing=True)
                straight_handoff = check.straight_handoff
                if check.direct_association is not None and check.input_revision is not None:
                    direct_proof = check.input_revision[2]
                    range_revision = check.range_revision
                    direct_dependencies = check.prior_range_revisions
                    if check.direct_sweep is not None and tuple(message["values"]) == check.direct_values:
                        shaped_revision = check.input_revision
                        direct_wire_check = check.direct_sweep
                front_blocked = False
                if check.straight_forward:
                    near_hits = (self._state.active_scan.near_hits
                                 if check.mount_frame is None and check.geometry.camera_approx else None)
                    current, cap = self._prepare_for_owner(
                        policy_mod.straight_handoff_speed, snapshot[1], self._config, check.distance_m,
                        odom_mod.planar_feedback(snapshot[2]), self._wire_twist or check.previous_twist,
                        near_hits=near_hits)
                    if not current:
                        return self._wire_moving
                    if cap < message["values"][0]:
                        values = [cap, *message["values"][1:]]
                        front_blocked = cap <= 0. or self._shape_command(values, self._wire_twist or check.previous_twist) != values
                        if not front_blocked:
                            # Reducing only vx can tighten a residual turn. Prove the actual
                            # packet, including the previous wire request and full brake tail.
                            current, checked = self._prepare_for_owner(
                                self._recheck_forward_with_feedback, replace(check, direct_values=None), values, self._config.max_obs_age_ms, now_ms,
                                snapshot=snapshot, allow_same_depth=True, recheck_feedback=True,
                                renew=False, changed_command=True, refresh_direct=direct_proof is not None)
                            if not current:
                                return self._wire_moving
                            wire_end = message["stamp_ms"] + message["ttl_ms"]
                            front_blocked = checked is None or not checked[2]
                            if not front_blocked:
                                end = min(checked[1], wire_end)
                                front_blocked = end <= int(time.time() * 1000)
                                proof = checked[3]
                                message = dict(message, values=list(proof.direct_values or values),
                                               ttl_ms=end - message["stamp_ms"])
                                shaped_revision = proof.input_revision
                                direct_wire_check = proof.direct_sweep
                                if direct_proof is not None:
                                    direct_proof = proof.input_revision[2]
                                    range_revision = proof.range_revision
                                    direct_dependencies = proof.prior_range_revisions
                too_close = False
                if not front_blocked:
                    current, too_close = self._prepare_for_owner(self._outgoing_person_standoff, check, message["values"],
                            now_ms, message["stamp_ms"] + message["ttl_ms"], snapshot)
                    if not current:
                        return self._wire_moving
                if front_blocked or too_close:
                    self._scheduled_command = None
                    stop_reason = "forward_obstacle" if front_blocked else "target_standoff"
                    message = dict(message, values=[0.] * ACTION_DIM, stamp_ms=now_ms,
                                   obs_stamp_ms=now_ms, ttl_ms=self._ttl_ms)
                elif ((direct_proof is not None and direct_proof != _motion_inputs(*snapshot[:3])[2])
                      or (direct_proof is not None or check.straight_forward) and direct_wire_check is None
                      and (work is None or not work.command_only)):
                    # A newer detector may coexist with the admitted target's
                    # fixed lifetime. Sweep the exact tuple on this scene before writing.
                    current, checked = self._prepare_for_owner(
                        self._recheck_forward_with_feedback, replace(check, direct_values=None), message["values"], self._config.max_obs_age_ms,
                        now_ms, snapshot=snapshot, allow_same_depth=True, recheck_feedback=True,
                        renew=False, changed_command=True, refresh_direct=True,
                        planned_end_ms=(message["stamp_ms"] + message["ttl_ms"] if
                            (work is None or not work.sent) and check.input_revision == _motion_inputs(*snapshot[:3])
                            else None))
                    if not current:
                        return self._wire_moving
                    if checked is None:
                        return self._wire_moving
                    if not checked[2]:
                        if self._wire_moving:
                            # Candidate contact may be outside the actual owner's stopped trace.
                            incumbent = self._wire_forward_check
                            hazard = "coverage_lost"
                            if incumbent is not None:
                                current, hazard = self._prepare_for_owner(
                                    self._cached_stopping_reason, incumbent, snapshot, now_ms)
                                if not current:
                                    return self._wire_moving
                            if hazard is not None:
                                reason = "coverage_lost" if hazard in _DISCARD_WITHOUT_STOP else hazard
                                self._cancel_scheduled_motion(
                                    stop=(now_ms, "局部规划：已发运动复检未通过", False), dwa_reason=reason)
                        return self._wire_moving
                    _, deadline, _, proof = checked
                    end = min(deadline, message["stamp_ms"] + message["ttl_ms"])
                    if end <= int(time.time() * 1000):
                        return self._wire_moving
                    message = dict(message, ttl_ms=end - message["stamp_ms"],
                                   values=list(proof.direct_values or message["values"]))
                    direct_proof = proof.input_revision[2]
                    range_revision = proof.range_revision
                    direct_dependencies = proof.prior_range_revisions
                    direct_wire_check = proof.direct_sweep
                    shaped_revision = proof.input_revision
                    if work is not None and not work.sent:
                        direct_candidate = proof
        if origin is not None and any(message["values"]):
            now_ms = int(time.time() * 1000)
            rejection = self._dwa_publish_rejection(message, origin, now_ms, sent=prediction is not None)
            work = self._scheduled_command
            if prediction is not None:
                if (rejection is not None or not self._continuing_dwa_output(origin)
                        or message["values"] != prediction.work.message["values"]
                        or not self._prediction_inputs_current(prediction)):
                    return self._wire_moving
            elif rejection is None and repeat_feedback is not None:
                proof = origin.forward_check
                latest = self._observation_snapshot(with_capture_timing=True)
                revision = _motion_inputs(*latest[:3])
                gap = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
                feedback = latest[2] or {}
                speed_ms = feedback.get("component_speed_ms")
                if ("received_speed_ms" in repeat_feedback and (type(speed_ms) is not int
                        or speed_ms != feedback.get("received_speed_ms") or not 0 <= now_ms - speed_ms < gap
                        or speed_ms < repeat_feedback["component_speed_ms"])):
                    return self._wire_moving
            elif rejection is None:
                # An unsent route does not own the wire. Reuse its original
                # proof for unchanged inputs, or check the newer stopping sweep.
                owner = self._publication_owner()
                with self._output_lock.preparing():
                    rejection, checked = self._recheck_dwa_inputs(origin, message["values"], now_ms)
                if owner != self._publication_owner():
                    return self._wire_moving
                now_ms = int(time.time() * 1000)
                if checked is not None:
                    obs_ms, deadline, _, proof = checked
                    renewed_first_send = deadline > origin.forward_check.motion_guard.deadline_ms
                    if renewed_first_send:
                        if self._state.decision_id != origin.acceptance.decision_id:
                            rejection = "superseded"
                        elif not obs_ms <= now_ms < deadline:
                            rejection = "publish_expired"
                        else:
                            message = dict(message, stamp_ms=now_ms, obs_stamp_ms=obs_ms, ttl_ms=deadline - now_ms)
                    else:
                        message = dict(message, ttl_ms=min(message["ttl_ms"], deadline - message["stamp_ms"]))
                    wire_deadline = message["stamp_ms"] + message["ttl_ms"]
                    if wire_deadline < proof.motion_guard.deadline_ms:
                        proof = replace(proof, motion_guard=replace(proof.motion_guard, deadline_ms=wire_deadline))
                    origin = replace(origin, forward_check=proof)
                rejection = rejection or self._dwa_publish_rejection(message, origin, now_ms)
            if rejection is not None:
                previous = work.previous_route if work is not None else None
                if rejection == "check_wire_region":
                    incumbent = previous or work
                    latest = self._observation_snapshot(with_capture_timing=True)
                    current, hazard = self._prepare_for_owner(self._wire_sweep_reason, incumbent, latest, now_ms)
                    if current and hazard is not None:
                        reason = "coverage_lost" if hazard in _DISCARD_WITHOUT_STOP else hazard
                        self._cancel_scheduled_motion(stop=(now_ms, "局部规划：已发运动复检未通过", False),
                                                      dwa_reason=reason)
                    elif current and previous is not None:
                        self._scheduled_command = previous
                    return self._wire_moving
                if rejection == "handoff_inputs_updated" and self._queue_route_candidate(message, origin, previous, now_ms):
                    self._dwa_event(origin.diagnostic, "deferred", "stale_observation")
                    return self._wire_moving
                if rejection == "handoff_inputs_updated":
                    # The retained route's controller sweeps the unchecked
                    # inputs on its next visit, inside the window already sent.
                    rejection = "stale_observation"
                if rejection in ("target_missing", "target_range_unavailable") and previous is not None:
                    self._scheduled_command = previous
                    if self._continue_without_target(previous, now_ms):
                        self._dwa_event(origin.diagnostic, "deferred", rejection)
                        return True
                    if self._scheduled_command is previous:
                        self._scheduled_command = work
                self._veto_dwa(origin, rejection)
                if (rejection == "target_missing" and self._can_replan_search
                        and self._state.reacquire_generation is not None
                        and self._hold_route_for_search(previous, now_ms)):
                    return True
                if rejection in _DISCARD_WITHOUT_STOP:
                    if not self._retain_checked_route(previous, now_ms) and work is self._scheduled_command:
                        self._scheduled_command = None
                    return self._wire_moving
                if rejection in ("footprint_collision", "remembered_obstacle") and self._retain_checked_route(
                        previous, now_ms, check_outgoing_sweep=True):
                    return self._wire_moving
                stop_reason = rejection
                message = dict(message, values=[0.] * ACTION_DIM, stamp_ms=now_ms,
                               obs_stamp_ms=now_ms, ttl_ms=self._ttl_ms)
        if origin is not None and any(message["values"]):
            guard = origin.forward_check.motion_guard if origin.forward_check else origin.acceptance.motion_guard
            if guard.trace.command != tuple(message["values"][i] for i in (0, 1, 5)):
                self._veto_dwa(origin, "postcheck_veto")
                return self._wire_moving
        # With no outstanding motion there is nothing to brake. Drop only
        # this rejected plan so the checked search can take the wire slot.
        if (self._can_replan_search and not self._wire_moving and not any(message["values"])
                and self._state.reacquire_generation is not None
                and (stop_reason or (diagnostic and diagnostic.veto_reason)) == "target_missing"
                and diagnostic is not None and diagnostic.state_id == id(self._state)
                and diagnostic.decision_id == self._state.decision_id):
            work = self._scheduled_command
            if (work is not None and work.stop_reason is None and work.dwa_origin is not None
                    and origin is not None and work.dwa_origin.identity == origin.identity):
                self._scheduled_command = None
            if work is None or work.stop_reason is None:
                return False
        if self._command_timer is None:
            # Direct plans and their timer-dispatched stop retries share this
            # sequence. Resolve plan-sequence-specific proof before renumbering.
            message = dict(message, seq=self._next_wire_seq(message["seq"]))
        deferred = work.pending_pair if work is not None and work is not self._wire_work else None
        if deferred is not None and any(message["values"]):
            end = min(message["stamp_ms"] + message["ttl_ms"], deferred.deadline_ms)
            message = dict(message, ttl_ms=end - message["stamp_ms"],
                           obs_stamp_ms=min(message["obs_stamp_ms"], deferred.observation_ms))
        payload = String()
        owner = self._publication_owner()
        successor = latest = None
        successor_reason = None
        try:
            with self._output_lock.preparing():
                # Compute the geometric witness before taking either commit lock.
                # A later snapshot may invalidate this exact proof at write time.
                prepared_evidence = prepared_pair = None
                if any(message["values"]) and self._config.state_evidence_schema == STATE_EVIDENCE_SCHEMA:
                    age = min(self._config.max_obs_age_ms, self._config.depth_age_limit_ms)
                    raw_end = message["obs_stamp_ms"] + age
                    packet_end = message["stamp_ms"] + message["ttl_ms"]
                    if packet_end > raw_end:
                        physical = (prediction.wire_check if prediction is not None else
                                    origin.forward_check if origin is not None else direct_wire_check)
                        scene = self._observation_snapshot(with_capture_timing=True)
                        scene_pair = (scene[1] or {}).get("target_observation")
                        prepared_pair = scene_pair.depth.get("compensation") if scene_pair is not None else None
                        prepared_evidence = self._wire_state_evidence(message, physical, scene, packet_end,
                            coasting=prediction is not None and prediction.coast_end_ms is not None)
                        if prepared_evidence is None:
                            if int(time.time() * 1000) >= raw_end:
                                return self._wire_moving
                            message = dict(message, ttl_ms=int(raw_end - message["stamp_ms"]))
                        else:
                            message = dict(message, state_evidence=prepared_evidence,
                                           ttl_ms=prepared_evidence["valid_until_ms"] - message["stamp_ms"])
                payload.data = json.dumps(message, ensure_ascii=False)
                if any(message["values"]):
                    with self._obs_lock:
                        if target_generation == self._pair_generation and target_evidence is not self._usable_target_pair():
                            latest = self._observation_snapshot(with_capture_timing=True)
                    if latest is not None:
                        authority = (work.forward_check if prediction is not None else
                                     origin.forward_check if origin is not None else direct_wire_check)
                        physical = (prediction.wire_check if prediction is not None else
                                    origin.forward_check if origin is not None else direct_wire_check)
                        successor, successor_reason = self._pair_at_write(
                            physical, authority, target_evidence, latest, tuple(message["values"]), int(time.time()*1000), prediction)
        except Exception:
            if owner != self._publication_owner():
                return self._wire_moving
            raise
        if owner != self._publication_owner() or message["seq"] <= self._last_wire_seq:
            return self._wire_moving
        if successor_reason is not None:
            awaiting_range = self._awaiting_range(latest, target_evidence)
            incumbent = self._keep_wire_after_pair_veto(latest, successor_reason, authority, awaiting_range=awaiting_range)
            source = (latest[0] or {}).get("source_stamp_ns")
            if (incumbent is not None and awaiting_range
                    and type(source) is int and target_evidence is not None and physical is not None and authority is not None
                    and physical.sweep_evidence is not None and physical.motion_guard is not None):
                candidate = work if work is not None and work is not incumbent and not work.sent and prediction is None else None
                incumbent.pending_pair = _PendingPair(
                    source, target_evidence, physical, authority, tuple(message["values"]), candidate, message["obs_stamp_ms"],
                    min(message["stamp_ms"] + message["ttl_ms"], physical.motion_guard.deadline_ms),
                    min(direct_packet_end_at, physical.sweep_evidence.deadline_at))
            return self._wire_moving
        if successor is not None:
            target_evidence = latest[1]["target_observation"]
            if prediction is not None:
                prediction = replace(prediction, wire_check=successor, revision=successor.sweep_evidence.checked_revision,
                                     objects_ms=latest[3])
            elif origin is not None:
                origin = replace(origin, forward_check=successor)
            else:
                direct_wire_check, direct_proof = successor, successor.input_revision[2]
                direct_dependencies = tuple(dict.fromkeys((*direct_dependencies, *successor.prior_range_revisions)))
        write_ms, write_tick = int(time.time() * 1000), time.monotonic()
        work = self._scheduled_command
        moving = any(message["values"])
        if origin is not None and moving and origin.acceptance.route_points and not (
                message["stamp_ms"] <= write_ms < message["stamp_ms"] + message["ttl_ms"]):
            self._veto_dwa(origin, "publish_expired")
            return self._wire_moving
        if work is not None and work.command_only and moving:
            if (write_tick >= work.expires_at or not message["stamp_ms"] <= write_ms
                    < min(work.expires_ms, message["stamp_ms"] + message["ttl_ms"])):
                return self._wire_moving
        if repeat_feedback is not None and moving:
            write_before, write_before_at = work.repeat_until
            previous = work.previous_route
            if previous is not None:
                write_before = min(write_before, previous.expires_ms, previous.repeat_until[0])
                write_before_at = min(write_before_at, previous.expires_at, previous.repeat_until[1])
            if (write_ms >= write_before or write_tick >= write_before_at or not message["stamp_ms"] <= write_ms
                    < message["stamp_ms"] + message["ttl_ms"]):
                return self._wire_moving
        # Use the revision of the work actually admitted. An odom edit may have
        # completed before publication started, or while the payload was serialized.
        proof_revision = shaped_revision
        if proof_revision is None and prediction is not None:
            proof_revision = prediction.revision
        if proof_revision is None and origin is not None and origin.forward_check is not None:
            proof_revision = origin.forward_check.input_revision
        if proof_revision is not None:
            checked_motion_revision = proof_revision[0][-1]
        range_dependencies = direct_dependencies
        if origin is not None and origin.forward_check is not None:
            range_revision = origin.forward_check.range_revision
            range_dependencies = origin.forward_check.prior_range_revisions
        elif moving and work is not None and work.forward_check is not None:
            range_dependencies = tuple(dict.fromkeys((*range_dependencies, *work.forward_check.prior_range_revisions)))
        if successor is not None:
            range_dependencies = tuple(dict.fromkeys((*range_dependencies, *successor.prior_range_revisions,
                                                      target_evidence.revision)))
        camera_write = moving and work is not None and work.camera_arc_end_ms is not None
        try:
            with self._obs_lock if moving else nullcontext():
                if moving and self._state.active_scan.correction_hold_until >= write_ms:
                    return self._wire_moving
                if moving and (checked_motion_revision != self._motion_revision
                               or self._state.motion_revision != self._motion_revision or
                               range_revision in self._superseded_pair_revisions
                               or any(token in self._superseded_pair_revisions for token in range_dependencies)
                               or target_generation != self._pair_generation or
                               target_evidence is not self._usable_target_pair()):
                    return self._wire_moving
                if (moving and origin is not None and origin.forward_check is not None
                        and prediction is None and origin.forward_check.sweep_evidence is not None):
                    auth = origin.forward_check
                    latest = self._observation_snapshot(with_capture_timing=True)
                    current_revision, changed = self._sweep_update(auth, latest, message["values"],
                                                                   int(time.time() * 1000), prepared_only=True)
                    if changed is not None:
                        raise _WireSceneChanged(changed)
                    if current_revision != auth.sweep_evidence.checked_revision:
                        evidence = replace(auth.sweep_evidence, checked_revision=current_revision)
                        origin = replace(origin, forward_check=replace(auth, sweep_evidence=evidence))
                if direct_proof is not None and moving:
                    latest = self._observation_snapshot(with_capture_timing=True)
                    if _motion_inputs(*latest[:3])[2] != direct_proof:
                        return self._wire_moving
                if moving and (direct_wire_check is not None or prediction is not None):
                    physical = direct_wire_check if prediction is None else prediction.wire_check
                    latest = self._observation_snapshot(with_capture_timing=True)
                    if physical is not None and not _same_sweep_memory(physical.memory_revision,
                            policy_mod.dwa_memory_revision(self._state.active_scan, write_ms), write_ms):
                        raise _WireSceneChanged("sweep_changed")
                    if direct_wire_check is not None:
                        _, changed = self._sweep_update(physical, latest, message["values"], write_ms, prepared_only=True)
                        if changed:
                            if (changed in ("no_feedback", "geometry_mismatch", "stale_observation")
                                    and physical.input_revision[0] != _motion_inputs(*latest[:3])[0]):
                                changed = "check_wire_region"
                            raise _WireSceneChanged(changed)
                if moving and origin is None and prediction is None and direct_wire_check is None:
                    memory_proof = check or (work.forward_check if work is not None else None)
                    if memory_proof is not None and memory_proof.memory_revision is not None and not _same_sweep_memory(
                            memory_proof.memory_revision, policy_mod.dwa_memory_revision(self._state.active_scan, write_ms),
                            write_ms):
                        latest = self._observation_snapshot(with_capture_timing=True)
                        raise _WireSceneChanged("sweep_changed")
                if shaped_revision is not None and direct_wire_check is None and moving:
                    latest = self._observation_snapshot(with_capture_timing=True)
                    if (_motion_inputs(*latest[:3]) != shaped_revision
                            or int(time.time() * 1000) >= message["stamp_ms"] + message["ttl_ms"]):
                        return self._wire_moving
                if prediction is not None and not self._prediction_inputs_current(prediction):
                    return self._wire_moving
                if camera_write:
                    check = work.forward_check
                    snapshot = self._observation_snapshot(with_capture_timing=True)
                    if (check is None or self._wire_twist not in (None, check.previous_twist)
                            or snapshot[3] != check.target_receipt_ms
                            or _motion_inputs(*snapshot[:3]) != check.input_revision):
                        if diagnostic is not None:
                            self._dwa_event(diagnostic, "veto", "stale_observation")
                        return self._wire_moving
                    write_ms, write_tick = int(time.time() * 1000), time.monotonic()
                    if (write_tick >= work.expires_at or write_ms >= message["stamp_ms"] + message["ttl_ms"]
                            or write_ms >= work.camera_arc_end_ms):
                        if diagnostic is not None:
                            self._dwa_event(diagnostic, "veto", "publish_expired")
                        return self._wire_moving
                write_ms, write_tick = int(time.time() * 1000), time.monotonic()
                if moving:
                    # Both clocks are sampled after all validation and lock waits.
                    deadline = message["stamp_ms"] + message["ttl_ms"]
                    deadline_at = math.inf
                    if prediction is not None:
                        deadline_at = prediction.deadline_at
                    elif direct_wire_check and direct_wire_check.sweep_evidence:
                        deadline_at = direct_wire_check.sweep_evidence.deadline_at
                    elif origin and origin.forward_check and origin.forward_check.sweep_evidence:
                        deadline_at = origin.forward_check.sweep_evidence.deadline_at
                    corroborated = (prediction.wire_check if prediction is not None else origin.forward_check
                                    if origin is not None else direct_wire_check)
                    if corroborated is not None and corroborated.prior_range_revisions and corroborated.sweep_evidence:
                        deadline = min(deadline, corroborated.motion_guard.deadline_ms,
                                       corroborated.prior_range_deadline_ms or math.inf)
                        deadline_at = min(deadline_at, corroborated.sweep_evidence.deadline_at)
                    if origin is None and prediction is None:
                        deadline_at = min(deadline_at, direct_packet_end_at)
                        if work is not None:
                            deadline_at = min(deadline_at, work.expires_at)
                    if direct_candidate is not None:
                        deadline_at = min(deadline_at, direct_candidate.admission_deadline_at)
                        if work is not None and work.sent:
                            deadline = min(deadline, work.expires_ms)
                            deadline_at = min(deadline_at, work.expires_at)
                    if work is not None and (work.command_only or camera_write or repeat_feedback is not None):
                        deadline, deadline_at = min(deadline, work.expires_ms), min(deadline_at, work.expires_at)
                    if repeat_feedback is not None:
                        deadline, deadline_at = min(deadline, write_before), min(deadline_at, write_before_at)
                    if camera_write:
                        deadline = min(deadline, work.camera_arc_end_ms)
                    write_ms, write_tick = int(time.time() * 1000), time.monotonic()
                    if deferred is not None and (self._eligible_wire_work() is not work.previous_route
                            or write_ms >= deferred.deadline_ms or write_tick >= deferred.deadline_at):
                        return self._wire_moving
                    if not message["stamp_ms"] <= write_ms < deadline or write_tick >= deadline_at:
                        if origin is not None:
                            self._veto_dwa(origin, "publish_expired")
                        return self._wire_moving
                if moving and prepared_evidence is not None:
                    latest = self._observation_snapshot(with_capture_timing=True)
                    candidate = (latest[1] or {}).get("compensation")
                    latest_pair = (latest[1] or {}).get("target_observation")
                    pair_state = latest_pair.depth.get("compensation") if latest_pair is not None else None
                    if (prepared_pair != pair_state or successor is not None or corroborated is None or candidate is None
                            or candidate.revision != prepared_evidence["revision"]
                            or candidate.reference_ms != prepared_evidence["estimate_stamp_ms"]
                            or candidate.deadline_ms < prepared_evidence["valid_until_ms"]
                            or corroborated.input_revision != _motion_inputs(*latest[:3])
                            or prepared_evidence["valid_until_ms"] > deadline
                            or int(time.time() * 1000) >= deadline or time.monotonic() >= deadline_at):
                        return self._wire_moving
                if moving and origin is not None and not self._repair_current(origin, write_ms):
                    return self._wire_moving
                self._publisher.publish(payload)
        except _WireSceneChanged as changed:
            reason = changed.args[0]
            if (reason in ("no_feedback", "feedback_and_scene_changed") and work is not None
                    and origin is not None and origin.forward_check is not None):
                work.feedback_window_ms = self._renewal_feedback_window(
                    origin.forward_check, latest, int(time.time() * 1000),
                    min(self._odom_max_age_ms, self._config.max_feedback_gap_ms))
            if reason == "feedback_and_scene_changed":
                reason = "check_wire_region"
            if reason in ("check_wire_region", "sweep_changed", "sweep_and_coverage_changed", "coverage_lost") and self._wire_moving:
                incumbent = work.previous_route if work and work.previous_route else work
                owner = self._publication_owner()
                with self._output_lock.preparing():
                    unsafe = self._wire_sweep_reason(incumbent, latest, int(time.time() * 1000))
                if unsafe is not None and owner == self._publication_owner():
                    if unsafe in _DISCARD_WITHOUT_STOP:
                        unsafe = "coverage_lost"
                    self._cancel_scheduled_motion(stop=(write_ms, "局部规划：已发运动的扫掠证据失效", False), dwa_reason=unsafe)
            return self._wire_moving
        except Exception:
            if origin is not None:
                self._veto_dwa(origin, "publish_error")
            elif diagnostic is not None:
                self._dwa_event(diagnostic, "veto", "publish_error")
            if (not any(message["values"]) and
                    (origin is not None or (self._config.local_controller == "dwa" and self._wire_moving))):
                # Keep the owed zero even if policy issued it before entering
                # observation. The next dispatch retries once before any motion.
                self._scheduled_command = _ScheduledCommand(
                    dict(message), 0, 0., None, dwa_origin=origin, diagnostic=diagnostic,
                    stop_reason=stop_reason or "publish_error")
            raise
        self._last_wire_seq = message["seq"]
        route_id = self._wire_route_id
        if moving:
            if origin is None or not origin.acceptance.route_points:
                route_id = None
            elif self._wire_dwa_origin is None or (
                    self._wire_dwa_origin.acceptance is not origin.acceptance and not origin.acceptance.followed_route):
                route_id = message["seq"]
        self._wire_route_id = route_id if moving else None
        record = None
        if log.isEnabledFor(logging.DEBUG):
            track = self._state.tracker.track
            record = {key: message[key] for key in ("seq", "values", "stamp_ms", "ttl_ms", "obs_stamp_ms", "source", "mode")}
            record.update(session=self._wire_session, write_ms=write_ms, write_monotonic_s=write_tick,
                          reason=None if moving else stop_reason or (diagnostic and diagnostic.veto_reason) or "policy_stop",
                          epoch=self._output_epoch, action_id=diagnostic.action_id if diagnostic else self._acp_action_id,
                          target_generation=(origin.forward_check.motion_guard.generation if origin and origin.forward_check
                                             and origin.forward_check.motion_guard else getattr(track, "generation", None)),
                          route_id=route_id, decision_id=diagnostic.decision_id if diagnostic else None)
        self._published += 1
        if moving and renewed_first_send:
            remaining = message["stamp_ms"] + message["ttl_ms"] - write_ms
            self._command_window = (write_tick, write_tick + min(remaining, self._config.watchdog_ms) / 1000)
        work = self._scheduled_command
        if moving and work is not None and work.camera_arc_end_ms is not None:
            watchdog = (self._descriptor.get("rate") or {}).get("watchdog_ms")
            if watchdog == self._config.watchdog_ms:
                work.expires_ms = write_ms + watchdog
                work.expires_at = write_tick + watchdog / 1000
                self._command_window = (write_tick, work.expires_at)
        if moving and work is not None and work.previous_route is not None and origin is None:
            work.sent = True
        if moving and direct_candidate is not None and work is not None:
            end = message["stamp_ms"] + message["ttl_ms"]
            work.message, work.forward_check = message, direct_candidate
            work.expires_ms = end
            work.expires_at = min(write_tick + (end-write_ms)/1000, direct_candidate.admission_deadline_at)
        if moving and prediction is not None:
            remaining = message["stamp_ms"] + message["ttl_ms"] - write_ms
            watchdog = (self._descriptor.get("rate") or {}).get("watchdog_ms")
            lease = watchdog if watchdog == self._config.watchdog_ms else min(remaining, self._config.watchdog_ms)
            work.message = message
            work.predicted_depth_ms = prediction.depth_ms
            work.expires_ms = write_ms + lease
            if prediction.coast_end_ms is not None:
                work.expires_ms = min(work.expires_ms, prediction.coast_end_ms)
                work.expiry_stop_reason = "target_missing"
            else:
                work.expiry_stop_reason = None
            work.expires_at = write_tick + (work.expires_ms - write_ms) / 1000
            if origin is not None:
                work.repeat_until = work.expires_ms, work.expires_at
            self._command_window = (write_tick, work.expires_at)
        elif (moving and origin is not None and work is not None and work.dwa_origin is not None
                and work.dwa_origin.identity == origin.identity):
            # TTL is an admission deadline. Once written, ordinary translation
            # has the receive-watchdog hold already swept by dwa_hold().
            guard = origin.forward_check.motion_guard
            if renewed_first_send:
                work.message, work.forward_check, work.dwa_origin = message, origin.forward_check, origin
                work.predicted_depth_ms = None
                work.expires_ms = guard.deadline_ms
                work.expires_at = write_tick + (work.expires_ms - write_ms) / 1000
            watchdog = (self._descriptor.get("rate") or {}).get("watchdog_ms")
            if ((message["values"][0] > 0 or (self._config.use_lateral and message["values"][1]))
                    and work.turn is None and work.leg is None
                    and not origin.acceptance.angle_controlled and type(watchdog) in (int, float)
                    and 0 < watchdog == self._config.watchdog_ms <= guard.prediction_horizon_s * 1000):
                if (not work.sent and origin.forward_check.renewable and guard.association is not None
                        and origin.acceptance.route_points and origin.forward_check.planning_guard.pose is not None):
                    planned = origin.forward_check.planning_guard
                    end = planned.checked_ms + round(planned.prediction_horizon_s * 1000)
                    work.repeat_until = end, write_tick + (end - write_ms) / 1000
                work.message, work.forward_check, work.dwa_origin = message, origin.forward_check, origin
                if repeat_feedback is not None:
                    work.predicted_depth_ms = None
                    work.expiry_stop_reason = None
                work.pursuit_retry_option = 0
                work.retry_after_rejection = False
                work.expires_ms = write_ms + watchdog
                work.expires_at = write_tick + watchdog / 1000
                self._command_window = (write_tick, work.expires_at)
            else:
                work.expires_ms = min(work.expires_ms, guard.deadline_ms)
                work.expires_at = min(work.expires_at, write_tick + (work.expires_ms - write_ms) / 1000)
                if (origin.acceptance.route_recovery and not any(message["values"][:2]) and message["values"][5]
                        and work.repeat_until is None and guard.pose is not None and origin.forward_check.renewable
                        and watchdog == self._config.watchdog_ms):
                    end = min(work.expires_ms, message["stamp_ms"] + message["ttl_ms"])
                    work.repeat_until = end, min(work.expires_at, write_tick + (end-write_ms)/1000)
        self._wire_moving = moving
        self._wire_work = work if moving else None
        self._wire_twist = tuple(message["values"][i] for i in (0, 1, 5))
        self._wire_forward_check = (prediction.wire_check if moving and prediction is not None else
                                    origin.forward_check if moving and origin is not None else
                                    direct_wire_check if moving else None)
        self._wire_dwa_origin = origin if moving else None
        self._wire_diagnostic = diagnostic if moving else None
        if moving:
            state = self._state
            if origin is not None and origin.acceptance.route_points and origin.forward_check is not None:
                policy_mod.install_route_commitment(state, origin.acceptance, (self._wire_session, self._last_wire_seq),
                                                    origin.forward_check.geometry)
                state.committed_route = origin.acceptance
                state.route_in_view = local_path.Detour(
                    None, origin.acceptance.route_points, origin.forward_check.geometry)
            elif camera_write:
                state.committed_route = None
                state.route_in_view = work.forward_check.camera_passage.route
            elif work is not None and work.leg is not None:
                state.route_in_view = None
            else:
                if straight_handoff is not None and state.committed_route is straight_handoff:
                    state.goal_anchor = state.dwa_guidance = None
                state.committed_route = state.route_in_view = None
        if self._state.committed_route is None:
            self._state.route_commitment = None
        if record is not None:
            basis = self._state.route_commitment
            record.update(detour_lineage=basis.lineage if basis else None, logical_route_id=basis.route_id if basis else None)
        totals = self._state.dwa_totals
        if origin is not None and moving:
            if self._dwa_last_published != origin.identity:
                totals["published_decisions"] = totals.get("published_decisions", 0) + 1
                self._dwa_last_published = origin.identity
            totals["published_packets"] = totals.get("published_packets", 0) + 1
        if moving and diagnostic is not None:
            self._dwa_event(diagnostic, "published", packet=message, write_ms=write_ms)
        elif not moving and (origin is not None or self._config.local_controller == "dwa"):
            totals["stop_packets"] = totals.get("stop_packets", 0) + 1
            reason = stop_reason or (diagnostic.veto_reason if diagnostic is not None else None) or "policy_stop"
            reasons = totals.setdefault("stop_reasons", {})
            reasons[reason] = reasons.get(reason, 0) + 1
            if diagnostic is not None:
                self._dwa_event(diagnostic, "stopped", reason, packet=message, write_ms=write_ms)
            if origin is not None:
                work = self._scheduled_command
                if work is not None and work.dwa_origin is not None and work.dwa_origin.identity == origin.identity:
                    if work.stop_reason is not None:
                        self._scheduled_command = None
                    else:
                        self._cancel_scheduled_motion(stop=(int(time.time() * 1000), reason, False),
                                                      dwa_reason=reason)
        if record is not None:
            with self._output_lock.preparing():
                log.debug("navi wire write: %s", json.dumps(record))
        return self._wire_moving

    def _publish_stop_if_moving(self):
        if self._scheduled_command is not None and self._scheduled_command.stop_reason is not None:
            return
        if (self._command_timer is not None or self._staged_dwa_command is not None
                or self._wire_dwa_origin is not None):
            self._cancel_scheduled_motion()
            self._state.commanded = (0., 0., 0.)
            self._state.commanded_vx = 0.
            return
        scan = self._state.active_scan
        if ((self._config.watchdog_ms <= 300 and not (scan.active or scan.result_frame))
                or self._publisher is None
                or not any(self._state.commanded)):
            return
        now = time.time()
        try:
            self._publish_command(self._command_message([0.0] * ACTION_DIM, now, int(now * 1000)))
        except Exception as error:                            # noqa: BLE001
            log.warning("navi stop command failed: %s", error)
            return
        self._state.commanded = (0.0, 0.0, 0.0)
        self._state.commanded_vx = 0.0

    def _publish_view(self):
        """Hand the current decision to the render thread. **Never render here.**

        This runs on the timer that feeds the chassis at `rate_hz`. Rendering a
        frame costs **27 ms measured on Orin 5** — a quarter of a 10 Hz command
        period — so doing it inline stalls the command stream every time the
        overlay ticks. The module docstring already said a picture for a human
        must not be able to stop a robot; that was written about exceptions, and
        only exceptions were guarded. Latency is the same promise.

        So the tick does the cheap part — a snapshot of references, microseconds
        — and a worker does the rest at its own pace. One slot, newest wins: an
        overlay frame from two seconds ago is worse than a dropped one, exactly
        as with the camera frames upstream.
        """
        if self._view_queue is None or self._view_hz <= 0:
            return
        now = time.monotonic()
        if now < self._view_next_at:
            return
        self._view_next_at = now + 1.0 / self._view_hz

        track = self._state.tracker.track
        detour, key = self._state.view_detour, self._state.local_plan.key
        proposal = self._state.dwa_proposal
        leg = self._state.executing_leg
        scan = self._state.active_scan
        pose = scan.pose
        selected_route = scan.route_segment and scan.phase in ("brake", "turn", "evaluate")
        wire_route = None
        if self._command_timer is not None:
            with self._output_lock:
                work = self._scheduled_command
                wire_route = self._state.route_in_view
                if work is None or not work.sent or now >= work.expires_at:
                    leg = None
                elif work.leg is not None:
                    leg, pose = work.leg, work.feedback.pose
        executing = None if leg is None else local_path.Detour(
            None, ((0., 0.), leg.remaining(pose)), leg.geometry)
        ended = (self._last_decision is not None
                 and self._last_decision.status in (policy_mod.IDLE, policy_mod.ARRIVED, policy_mod.FAILED))
        project_executing = wire_route is None
        if wire_route is not None:
            executing = wire_route
        if ended:
            executing = None
        project_detour = True
        with self._obs_lock:
            objects, objects_ms = self._objects, self._objects_ms
            pair = self._usable_target_pair()
            fix = track.measured_point if track is not None else None
            if fix is not None and fix.revision in self._superseded_pair_revisions:
                fix = None
            image_age = int(time.time() * 1000) - self._image_ms
            jpeg = (self._image_jpeg if self._image_ms and 0 <= image_age <= self._config.max_obs_age_ms
                    else None)
            depth, ground = self._depth_map, self._depth_ground
            if ended or executing is not None:
                detour = None
            elif self._command_timer is not None and isinstance(proposal, policy_mod.DwaProposal):
                detour = None
            elif isinstance(proposal, policy_mod.DwaProposal):
                if not self._state.dwa_selected:
                    detour = None
                elif proposal.branch in ("route", "reachable_prefix"):
                    detour = proposal.reference
                # A newer exposure can arrive while planning. The renderer
                # can show a schematic path until that exposure is planned.
                projection = self._state.dwa_projection
                project_detour = projection is not None and depth is projection.frame
            elif not selected_route and (key is None or self._depth_ms != key[0]):
                detour = None
        if not ended and selected_route and detour is None and executing is None and scan.advance_m is not None:
            geometry = self._config.scan_geometry or self._config.local_geometry
            if geometry is not None:
                origin = scan.advance_origin
                if origin is None:
                    f, r, heading = scan.origin if scan.origin_set else scan.pose
                    origin = (f, r, heading + scan.directions[0] * scan.turn_angle)
                selected = policy_mod.PathLeg(geometry, (scan.advance_m, 0.), origin)
                detour = local_path.Detour(None, ((0., 0.), selected.remaining(scan.pose)), geometry)
        person = track is not None and track.front_required
        person_box = person_range = None
        box_last_seen = False
        if person and track.front_box:
            now_ms = int(time.time() * 1000)
            current_box = (track.observed and track.since_obs_s * 1000 < self._config.max_obs_age_ms
                           and 0 <= now_ms - objects_ms < self._config.max_obs_age_ms
                           and observation_source(objects) == track.source
                           and any(tuple(obj.get("bbox_norm") or ()) == track.front_box
                                   for obj in (objects or {}).get("objects") or ()))
            if current_box:
                person_box = track.front_box
                if (fix is not None and fix.box == person_box and fix.observation_ms
                        and track.front_fix is not None
                        and 0 <= now_ms - fix.observation_ms < self._config.depth_age_limit_ms):
                    person_range = math.hypot(*fix.point)
            elif track.drivable and track.since_obs_s <= self._config.max_coast_s:
                person_box, box_last_seen = track.front_box, True
        snapshot = {
            "person": person,
            "person_box": person_box,
            "target_observation": pair,
            "person_range": person_range,
            "box_last_seen": box_last_seen,
            # Arrays and payloads are *replaced* by their callbacks, never
            # mutated in place, so holding a reference is a safe snapshot.
            "depth_m": depth,
            "ground": ground,
            "detour": detour,
            "executing": executing,
            "project_detour": project_detour,
            "project_executing": project_executing,
            "objects": objects,
            "jpeg": jpeg,
            "decision": self._last_decision,
            "track": self._state.tracker.describe(),
            # The scalar, not the Track: that object is mutated in place by the
            # tick and reading it from another thread would tear.
            "bearing": track.bearing_rad if track is not None else None,
            "target": (self._state.target or "").strip().lower(),
            "clearance": self._state.last_clearance,
            "coverage": self._state.last_coverage,
        }
        try:
            self._view_queue.put_nowait(snapshot)
        except queue.Full:
            try:
                self._view_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._view_queue.put_nowait(snapshot)
            except queue.Full:
                pass

    def _view_worker(self):
        """Render and publish, off the command tick.

        A failure disables the port and is logged once: the command stream must
        carry on, and a log line per frame from a broken codec would bury it.
        """
        while not self._view_stop.is_set():
            try:
                snapshot = self._view_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            publisher = self._view_publisher
            if publisher is None:
                continue
            try:
                from sensor_msgs.msg import CompressedImage

                from . import view as view_mod

                box, measured = self._box_for(snapshot)
                frame = view_mod.render(
                    depth_m=snapshot["depth_m"],
                    decision=snapshot["decision"],
                    track=snapshot["track"],
                    box=box, measured=measured, box_last_seen=snapshot["box_last_seen"],
                    clearance=snapshot["clearance"],
                    coverage=snapshot["coverage"],
                    rgb_jpeg=snapshot["jpeg"], blend=self._view_blend,
                    ground=snapshot["ground"], detour=snapshot["detour"],
                    executing=snapshot["executing"], project_detour=snapshot["project_detour"],
                    project_executing=snapshot["project_executing"],
                    config=self._config)
                message = CompressedImage()
                message.format = "jpeg"
                message.data = view_mod.encode(frame)
                publisher.publish(message)
            except Exception as error:                        # noqa: BLE001
                if not self._view_failed:
                    self._view_failed = True
                    log.warning("navi view render failed, disabling it: %s",
                                error, exc_info=True)
                self._view_publisher = None

    def _box_stats(self) -> dict:
        """Why the overlay has a box or has not, without guessing.

        Four things have to line up — a detection arrived, vop attached a pixel
        box, the camera declared a resolution to normalise it with, and the name
        matches what is being chased — and all four failures look identical on
        the picture. These say which.
        """
        payload = self._objects or {}
        objects = payload.get("objects") or []
        target = (self._state.target or "").strip().lower()
        named = [o for o in objects
                 if target and (target in str(o.get("name") or "").lower()
                                or str(o.get("name") or "").lower() in target)]
        return {
            "detections": len(objects),
            "with_bbox": sum(1 for o in objects if o.get("bbox")),
            "with_bbox_norm": sum(1 for o in objects if o.get("bbox_norm")),
            "matching_target": len(named),
            "target_has_box": sum(1 for o in named if o.get("bbox_norm")),
        }

    def _box_for(self, snapshot: dict):
        """`(box, measured_distance)` for the thing being chased, or `(None, None)`.

        The measured distance is drawn **next to the tracker's**, and that
        comparison is the point. The two are different quantities: one is what
        the depth map says right now, the other is a filtered estimate that has
        been ego-motion compensated every tick since the last observation. When
        there is no odometry the compensation runs on the *commanded* twist, so
        a robot told to walk at 1 m/s that does not quite manage it has its
        target dragged 0.1 m closer per tick with nothing to pull it back but a
        4 Hz detector — which shows up as a tracked range **below the nearest
        thing in the whole picture**, an impossible reading that nothing was
        reporting.

        Associated here rather than carried through the tracker on purpose: the
        tracker works in metres and bearings and has no use for a rectangle, and
        threading one through it to draw a picture would put display concerns
        into the estimator. The cost is that this is a *display-time* guess —
        the nearest detection by bearing, of the right name — and when the
        detector is not seeing a non-person target there is no box. The
        person overlay uses the tracker association copied by the tick.
        """
        if snapshot.get("person"):
            return snapshot["person_box"], snapshot["person_range"]
        payload = snapshot["objects"] or {}
        target = snapshot["target"]
        bearing = snapshot["bearing"]
        if not target or bearing is None:
            return None, None
        best, best_gap, best_obj = None, 1e9, None
        for obj in payload.get("objects") or []:
            name = str(obj.get("name") or "").lower()
            if target not in name and name not in target:
                continue
            box = obj.get("bbox_norm")
            if not box:
                continue
            obj_bearing = policy_mod._target_measurement(obj, None, self._config).bearing
            gap = abs(obj_bearing - bearing)
            if gap < best_gap:
                best, best_gap, best_obj = box, gap, obj
        if best_obj is None:
            return None, None
        pair = snapshot.get("target_observation")
        source, config = paired_inputs(pair, self._config, int(time.time() * 1000))
        try:
            crop = pair.crop_for(best_obj) if source is not None and pair.matches(payload) else None
            measured = policy_mod.target_distance(crop, source, config) if crop is not None else None
        except Exception:                                     # noqa: BLE001
            measured = None
        return best, measured

    def _cancel_active_action(self, reason: str):
        """Settle the replaced or stopped action while the caller holds _lock."""
        action_id, self._acp_action_id = self._acp_action_id, ""
        if action_id:
            result = {"status": "cancelled", "reason": reason, "target": self._state.target}
            threading.Thread(target=self._post_acp, args=(action_id, "failed", result),
                             daemon=True, name="navi_acp").start()

    def _maybe_complete(self):
        """Report the outcome once, on arrival **or** failure.

        Both are answers the caller is owed. Reporting only success is how an
        action that failed sits open until the ACP timeout, holding the barrier
        and telling nobody why.
        """
        with self._lock:
            decision = self._last_decision
            if decision is None or decision.status not in (policy_mod.ARRIVED, policy_mod.FAILED):
                return
            status = "completed" if decision.status == policy_mod.ARRIVED else "failed"
            action_id, self._acp_action_id = self._acp_action_id, ""
            if not action_id:
                return
            result = {"status": decision.status, "reason": decision.reason,
                      "target": self._state.target, "distance_m": decision.distance_m}
            if status == "failed" and self._state.partial_result is not None:
                result.update(self._state.partial_result)
        threading.Thread(target=self._post_acp, args=(action_id, status, result),
                         daemon=True, name="navi_acp").start()

    def _post_acp(self, action_id: str, status: str, result: dict):
        """POST the completion to agent-core, off the timer thread.

        On a thread because this runs from the publish tick: a slow or hanging
        HTTP call here would stall the command stream, and a stalled stream is
        a robot whose watchdog stops it — a network hiccup must not become a
        motion fault.
        """
        import json as _json
        import os as _os
        import ssl as _ssl
        import urllib.request as _urllib

        url = _os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
        context = _ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = _ssl.CERT_NONE
        payload = _json.dumps({"action_id": action_id, "status": status,
                               "result": result, "tool": "navi",
                               "ts": time.time()}).encode()
        request = _urllib.Request(f"{url}/api/acp/complete", data=payload,
                                  headers={"Content-Type": "application/json"})
        try:
            _urllib.urlopen(request, timeout=10, context=context).read()
            log.info("navi ACP %s: %s", status, result.get("reason"))
        except Exception as error:                            # noqa: BLE001
            log.warning("navi ACP callback failed: %s", error)
