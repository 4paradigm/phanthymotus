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
from copy import deepcopy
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
from . import timing as timing_mod
from . import camera as camera_mod
from . import depth as depth_mod
from . import motion
from . import local_path
from . import odom as odom_mod
from . import policy as policy_mod
from .track import TargetObservation, conflicting_crops, corroborated_crops, reprojected_crops, paired_inputs, COASTING, CONFIRMED, observation_source, target_objects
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
             depth.get("command_near_cells"), depth.get("front_flank_ms"), depth.get("blind_passing_flank_ms"), depth.get("obstacle_driver_ms"),
             depth.get("obstacle_driver_pose"), getattr(depth.get("surface_evidence"), "revision", None), depth.get("source_key"),
             depth.get("motion_revision", odom.get("motion_revision", 0))),
            (odom_mod.planar_feedback(odom), odom.get("source_sample_id", odom.get("received_ms")),
             odom.get("stamp_ms"), odom.get("motion_pose"), odom.get("obstacle_pose"),
             tuple(odom.get("velocity_history", ()))),
            ((observation_source(objects), getattr(depth.get("target_observation"), "revision", None), tuple(
                (obj.get("name"), policy_mod.hue_of(obj), obj.get("confidence"), tuple(obj.get("position") or ()),
                 tuple(obj.get("bbox_norm") or ())) for obj in objects.get("objects") or ()))
             if isinstance(objects, Mapping) else None))


@dataclass(frozen=True)
class _TargetCaptureDependency:
    stamp_ns: int
    mounted: bool
    pose: odom_mod.PlanarPose | None
    mount_revision: tuple | None
    validated: bool | None
    ground_revision: tuple | None
    receipt_mount_span: tuple | None
    receipt_body: tuple = ()
    registrations: tuple = ()

    @classmethod
    def from_sample(cls, sample, receipt_mount_span=None, registrations=(), receipt_body=()):
        return cls(sample["source_stamp_ns"], bool(sample.get("body_mount_required")),
                   sample.get("obstacle_capture_pose"), local_path.array_revision(sample.get("body_from_optical")),
                   sample.get("mount_accuracy_validated"), local_path.array_revision(sample.get("ground")),
                   receipt_mount_span, receipt_body, registrations)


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
    forward_check: _ForwardCheck | None = None
    command_only: bool = False
    camera_arc_end_ms: int | None = None
    dwa_origin: _DwaOrigin | None = None
    diagnostic: _DecisionIdentity | None = None
    stop_reason: str | None = None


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
        self._plan_windows = {}
        self._plan_owners = {}
        self._plan_diagnostics = {}
        self._dwa_last_published = None
        self._dwa_publication = None
        self._dwa_decision_log_state = None
        self._dwa_veto_detail = None
        self._wire_diagnostic = None
        self._wire_dwa_origin = None
        self._wire_forward_check = None
        self._wire_work = None
        self._wire_plan_window = None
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
        self._pair_stamps_comparable = False
        self._pair_optical_frame = None
        self._target_observation = None
        self._receipt_depth = self._receipt_pair = None
        self._receipt_depth_seen = False
        self._receipt_depth_sequence = 0
        self._legacy_detections = deque(maxlen=128)
        self._projection_attempt = None
        self._paired_depth_high_ns = 0
        self._detector_high_ns = None
        self._depth_coordinate_frame = None
        self._pending_detections = {}
        # Retain the configured time window at sensor cadence. A separate byte
        # budget bounds decoded images without silently reducing that window to eight frames.
        self._history_ms = max(1, int(self._cfg.get("target_history_ms", MAP_AGE_MS)))
        self._published_commands = timing_mod.PublishedCommandHistory(retain_ms=self._history_ms)
        self._depth_history = timing_mod.DepthHistory(retain_ms=self._history_ms,
            max_frames=(max(1, int(self._cfg["target_history_frames"]))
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
        self._view_image_identity = self._view_registered_frame = self._view_route_end = None
        self._objects_ms = 0
        self._objects_received_tick_ms = None
        self._detector_publication = None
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
        self._command_near_cells = (None, None)
        self._depth_passing_flanks = ((None, False), (None, False))
        self._depth_vertical = None
        self._depth_bands = {}
        self._depth_ms = 0
        self._depth_received_tick_ms = None
        self._summary_source = None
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
        self._obstacle_poses = deque(maxlen=self._history_ms + math.ceil(self._config.depth_age_limit_ms) + 2)
        self._odom = None
        self._odom_ms = 0
        self._odom_received_ms = 0
        self._odom_received_tick_ms = None
        self._odom_source_ms = None
        self._velocity_timeline = None
        self._motion_revision = 0
        self._retired_pose_frames = deque(maxlen=32)
        self._pose_segment_start_ns = 0
        self._retired_speed_epochs = deque(maxlen=32)
        self._velocity_history = deque(maxlen=max(4096, self._obstacle_poses.maxlen))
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
            self._plan_windows.clear()
            self._plan_owners.clear()
            self._plan_diagnostics.clear()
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
            self._receipt_depth = self._receipt_pair = None
            self._receipt_depth_seen = False
            self._receipt_depth_sequence = 0
            self._legacy_detections.clear()
            self._pending_detections.clear()
            self._depth_history.clear()
            self._objects, self._objects_ms = None, 0
            self._objects_received_tick_ms = self._detector_publication = None
            self._recent.clear()
            self._image_jpeg = None
            self._image_ms = 0
            self._view_image_identity = self._view_registered_frame = self._view_route_end = None
            self._depth_map = None
            self._depth_ground = None
            self._registration_times.clear()
            self._depth_projection = None
            self._surface_previous = None
            self._depth_front_flank_ms = (None, None)
            self._command_near_cells = (None, None)
            self._depth_passing_flanks = ((None, False), (None, False))
            self._depth_vertical = None
            self._depth_bands = {}
            self._depth_ms = 0
            self._depth_received_tick_ms = None
            self._summary_source = None
            self._published_commands = timing_mod.PublishedCommandHistory(retain_ms=self._history_ms)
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
            self._odom_received_tick_ms = None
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
            image_decl = for_topic(declarations, binding.get("image"))
            image_vendor = image_decl.get("vendor") or {}
            image_source = camera_mod.registered_target_source(
                {"objects": binding.get("image"), "depth_map": binding.get("depth_map")}, image_decl, depth_decl)
            self._view_registered_frame = (self._depth_vendor.get("frame_id") if (
                image_source and image_source[0] == "registered" and self._depth_capture_mapped()
                and camera_mod.source_capture_clock(image_vendor) and image_vendor.get("timestamp_source") != "driver_receive"
                and image_vendor.get("clock_reference") == self._depth_vendor.get("clock_reference")
                and image_vendor.get("frame_id") == self._depth_vendor.get("frame_id")
                and not camera_mod.optical_distortion(depth_decl)) else None)
            self._pair_optical_frame = next((v["frame_id"] for v in vendors if v.get("frame_id")), None)
            self._target_mount_required = bool(binding.get("body_mount") or any(
                isinstance(v.get("body_mount"), dict) and v["body_mount"].get("mode") == "dynamic" for v in vendors))
            distortion = camera_mod.optical_distortion(depth_decl)
            self._pair_projection_distortion = (() if distortion is None else tuple(distortion)
                if isinstance(distortion, (list, tuple)) and all(type(value) in (int, float)
                    and math.isfinite(value) for value in distortion) else None)
            capture_clocks = tuple(camera_mod.source_capture_clock(v) for v in vendors)
            same_clock = (all(capture_clocks) and vendors[0].get("clock_reference") == vendors[1].get("clock_reference")
                          and all(v.get("timestamp_source") != "driver_receive" for v in vendors))
            conflicting_clock = any(vendors[0].get(field) and vendors[1].get(field)
                and vendors[0][field] != vendors[1][field] for field in ("clock_reference", "clock_id", "timestamp_semantics"))
            shared_image = source is not None and source[0] == "jpeg"
            precise_source = source is not None and source[0] in ("jpeg", "registered")
            self._pair_stamps_comparable = bool(precise_source and (shared_image or (same_clock and not conflicting_clock)))
            self._pair_clock_mapped = bool(precise_source and not conflicting_clock and (same_clock or (shared_image and any(capture_clocks)
                and all(v.get("timestamp_source") != "driver_receive" for v in vendors))))
            self._pair_compensation_mapped = self._pair_clock_mapped and same_clock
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
                self._state.commanded = self._wire_twist or (0., 0., 0.)
                self._state.commanded_vx = self._state.commanded[0]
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
                                     lambda msg: self._on_image(msg, epoch=epoch), qos)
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
        if pair.capture_ms is not None or (pair.receipt_associated and pair.depth.get("body_from_optical") is not None):
            span = ((pair.depth["receipt_mount_start_ns"], pair.visibility_receipt_ms * 10**6 + 999999)
                    if pair.receipt_associated else None)
            body = (self._receipt_body_intervals(pair.detector_receipt_ms, pair.depth["source_stamp_ns"], pair.visibility_receipt_ms)
                    if span else ())
            capture = _TargetCaptureDependency.from_sample(pair.depth, span, pair.registrations, body)
            if self._target_capture_changed(capture):
                self._superseded_pair_revisions.add(pair.revision)
            else:
                self._target_capture_dependencies[pair.revision] = capture
        else:
            self._target_capture_dependencies[pair.revision] = None

    def _target_capture_changed(self, capture, changed_mount_ns=None):
        for ns, original_pose, original_mount, original_valid in capture.registrations:
            mounted = self._projection_mount(ns)
            if (self._capture_pose_at(ns) != original_pose or mounted is None
                    or local_path.array_revision(mounted[0]) != original_mount or mounted[1] != original_valid):
                return True
        mount = self._mounts.get(capture.stamp_ns) if capture.mounted else None
        matrix, valid = mount if mount is not None else (None, None)
        if valid != capture.validated or local_path.array_revision(matrix) != capture.mount_revision:
            return True
        if capture.receipt_mount_span is not None:
            start, end = capture.receipt_mount_span
            if changed_mount_ns is not None:
                return start <= changed_mount_ns <= end and not self._same_receipt_mount(mount, self._mounts.get(changed_mount_ns))
            return any(odom_mod.capture_registration(self._obstacle_poses, self._velocity_timeline, a, b) != registered
                       for a, b, registered in capture.receipt_body)
        return (self._capture_pose_at(capture.stamp_ns) != capture.pose
                or (self._depth_source_ns == capture.stamp_ns
                    and local_path.array_revision(self._depth_ground) != capture.ground_revision))

    def _retire_changed_target_captures(self, changed_mount_ns=None):
        """Called under the observation lock, including on the geometry writer's commit."""
        for revision, capture in tuple(self._target_capture_dependencies.items()):
            if capture is not None and self._target_capture_changed(capture, changed_mount_ns):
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
        self._receipt_depth = self._receipt_pair = None
        self._receipt_depth_seen = False
        self._receipt_depth_sequence = 0
        self._legacy_detections.clear()
        self._projection_attempt = None
        self._pending_detections.clear()
        self._depth_history.clear()
        self._objects, self._objects_ms = None, 0
        self._objects_received_tick_ms = self._detector_publication = None
        self._recent.clear()
        self._depth_ms = 0
        self._depth_received_tick_ms = None
        self._summary_source = None
        self._depth_high_ns = self._depth_source_ns = self._depth_coordinate_frame = None
        self._depth_map = self._depth_ground = self._depth_projection = self._surface_previous = None
        self._depth_front_flank_ms = (None, None)
        self._command_near_cells = (None, None)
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
        for stamp, (_, receipt) in tuple(self._pending_detections.items()):
            if now - receipt >= retain_ms:
                del self._pending_detections[stamp]

    @staticmethod
    def _same_receipt_mount(first, second):
        # Allow 0.1 mm translation and rotation matrix noise of 1e-4.
        return (first is not None and second is not None
                and np.allclose(first[0], second[0], rtol=0., atol=1e-4))

    def _receipt_target_mount(self, pair):
        # The detector receipts bound corroborating image regions, not exposures.
        # A moving head may put background at the old pixels and then turn back.
        ns = pair.depth.get("source_stamp_ns")
        if (not ns or not self._depth_capture_mapped()
                or pair.detections.get("source_stamp_ns") or pair.confirmed_by.get("source_stamp_ns")
                or not pair.detector_receipt_ms <= ns // 10**6 <= pair.metric_receipt_ms
                or ns // 10**6 >= pair.visibility_receipt_ms
                or pair.visibility_receipt_ms - ns // 10**6 >= min(self._config.depth_age_limit_ms, self._config.max_obs_age_ms)):
            return None, None
        earliest = pair.detector_receipt_ms * 10**6
        start = max((t for t in self._mounts if t <= earliest), default=None)
        if start is None or earliest - start > self._config.max_obs_age_ms * 10**6:
            return None, None
        end = pair.visibility_receipt_ms * 10**6 + 999999
        mount = self._mounts.get(ns)
        if (mount is None or any(not self._same_receipt_mount(mount, sample)
                for t, sample in self._mounts.items() if start <= t <= end)):
            return None, None
        if not self._receipt_motion_fits_crops(pair, mount[0]):
            return None, None
        return mount, start

    def _receipt_body_intervals(self, first_ms, native_ns, last_ms):
        return tuple((a, b, odom_mod.capture_registration(self._obstacle_poses, self._velocity_timeline, a, b))
                     for a, b in ((first_ms * 10**6, native_ns), (native_ns, last_ms * 10**6)))

    def _receipt_motion_fits_crops(self, pair, mount):
        """Bound how far the native camera ray could move inside its corroborated crop."""
        image = pair.depth["map"]
        geometry = self._config.scan_geometry or self._config.local_geometry
        if (geometry is None or geometry.horizontal is None or geometry.vertical is None
                or self._pair_projection_distortion is None or any(self._pair_projection_distortion)):
            return False
        first = pair.detector_receipt_ms
        last = pair.visibility_receipt_ms
        native = pair.depth["source_stamp_ns"]
        commands = self._published_commands.snapshot()
        config = self._config
        limits = config.gap_speed_bounds or (config.vx_max, config.vy_max if config.use_lateral else 0., config.wz_max)
        error = 0.
        nearest = float(np.min(image, where=np.isfinite(image) & (image > 0.), initial=np.inf))
        if not math.isfinite(nearest):
            return False
        offset = math.hypot(*mount[:2, 3])
        for a, b, registered in self._receipt_body_intervals(first, native, last):
            if registered is not None:
                before, after, shift_error, turn_error = registered
                dx, dy, yaw = after.relative_to(before)
                travel, turn = math.hypot(dx, dy) + shift_error, abs(yaw) + turn_error
            elif self._velocity_history:
                feedback = dict(velocity_history=tuple(self._velocity_history), velocity_timeline=self._velocity_timeline)
                travel, turn = policy_mod._receipt_motion_bounds(a // 10**6, (b + 999999) // 10**6,
                                                                 feedback, config, commands)
            else:
                bound = commands.bounds(a // 10**6, (b + 999999) // 10**6, max_linear=math.hypot(*limits[:2]),
                                        max_angular=limits[2], braking=(min(config.motion_braking[:2]), config.motion_braking[2]))
                travel, turn = bound.distance_m, bound.turn_rad
            error = max(error, turn + math.asin(min(1., (travel + offset * min(2., turn)) / nearest)))
        fx, cx, fy, cy = local_path.intrinsics_for(geometry, *image.shape)
        h, w = image.shape
        for current, index in zip(pair.confirmed_by["objects"], pair.crop_indices):
            if index is None:
                continue
            owner = pair.detections["objects"][index]
            boxes = [obj.get("bbox_norm") or depth_mod.point_window(image.shape, obj.get("position"))
                     for obj in (owner, current)]
            left, top = max(box[0] for box in boxes), max(box[1] for box in boxes)
            right, bottom = min(box[2] for box in boxes), min(box[3] for box in boxes)
            x = ((boxes[0][0] + boxes[0][2]) * w / 2 - cx) / fx
            y = ((boxes[0][1] + boxes[0][3]) * h / 2 - cy) / fy
            # Angular distance from the owner's central ray to each common crop wall.
            walls = ((x, (left*w-cx)/fx), (x, (right*w-cx)/fx),
                     (y, (top*h-cy)/fy), (y, (bottom*h-cy)/fy))
            sine = min(abs(center-edge)/math.hypot(1., edge) for center, edge in walls) / math.hypot(1., x, y)
            if error >= math.asin(min(1., sine)):
                return False
        return True

    def _join_receipt_target(self, now):
        """Associate legacy inputs on arrival, keeping pixel ownership and original ages.

        A receipt sequence identifies a decoded sample; it is not a source
        timestamp. Reusing its pixels needs uninterrupted support for the
        original crop, even across changes in optional source metadata.
        """
        sample, objects = self._receipt_depth, self._objects
        if self._pair_source is None or sample is None or objects is None:
            return
        tick = int(time.monotonic() * 1000)
        valid = (self._receipt_age(sample["frame_id"], sample["received_tick_ms"], now, tick) < self._config.depth_age_limit_ms
                 and self._receipt_age(self._objects_ms, self._objects_received_tick_ms, now, tick) < self._config.max_obs_age_ms
                 and not (sample.get("source_frame_id") and objects.get("source_frame_id")
                          and sample["source_frame_id"] != objects["source_frame_id"]))
        expected = self._pair_optical_frame
        valid = valid and all(not expected or not frame or expected == frame
                             for frame in (objects.get("source_frame_id"), sample.get("source_frame_id")))
        previous = self._receipt_pair
        if not valid:
            self._receipt_depth_seen = True
            self._receipt_pair = None
            if previous is not None:
                self._superseded_pair_revisions.add(previous.revision)
            return
        if sample.get("map") is None:
            # A summary carries angular bands, not pixels whose crop can be
            # registered. Keep that original degraded estimate and receipt age.
            pair = TargetObservation(objects, sample, None, self._pair_source, self._objects_ms,
                                     visibility_receipt_tick_ms=self._objects_received_tick_ms, receipt_associated=True)
        elif previous is None:
            if self._receipt_depth_seen:
                return
            self._receipt_depth_seen = True
            owner_ms, owner, confirmations = self._objects_ms, objects, (objects,)
            if sample.get("body_mount_required") and self._depth_capture_mapped() and sample.get("source_stamp_ns"):
                # A native frame may arrive after both corroborating detections.
                exposure = sample["source_stamp_ns"] // 10**6
                before = next(((t, d) for t, d in reversed(self._legacy_detections) if t <= exposure), None)
                if before is not None and exposure < self._objects_ms and before[1] != objects:
                    owner_ms, owner = before
                    confirmations = tuple(d for t, d in self._legacy_detections if t > owner_ms)
            indices = corroborated_crops(owner, confirmations, sample["map"].shape, self._config.sustain_confidence)
            if not any(index is not None for index in indices):
                return
            pair = TargetObservation(owner, sample, None, self._pair_source, owner_ms,
                                     confirmed_by=objects, crop_indices=indices, confirmed_receipt_ms=self._objects_ms,
                                     visibility_receipt_tick_ms=self._objects_received_tick_ms, receipt_associated=True)
        elif previous.matches(objects):
            pair = previous
        else:
            indices = corroborated_crops(previous.detections, (objects,), sample["map"].shape,
                                         self._config.sustain_confidence)
            if previous.confirmed_by is not None:
                indices = tuple(index if index in previous.crop_indices else None for index in indices)
            if not any(index is not None for index in indices):
                # A missed crop, including an unrelated new object elsewhere,
                # does not disprove the previous metric fix. Stop reusing pixels,
                # while the established track may coast until its unchanged
                # measurement deadline. A conflicting visible crop still
                # invalidates the old association immediately.
                owner = previous.detections
                track = self._state.tracker.track
                fix = track.measured_point if track is not None else None
                if (fix is not None and fix.revision is previous.revision and fix.crop_index is not None):
                    # A different object's label/region change cannot revoke
                    # the one retained metric fix that belongs to this track.
                    owner = {"objects": (previous.detections["objects"][fix.crop_index],)}
                if conflicting_crops(owner, objects, sample["map"].shape, self._config.sustain_confidence):
                    self._superseded_pair_revisions.add(previous.revision)
                self._receipt_pair = None
                return
            pair = previous.corroborated_by(objects, indices, (), self._objects_ms, self._objects_received_tick_ms)
        detector_ns = objects.get("source_stamp_ns")
        if sample.get("body_mount_required"):
            # A legacy crop has no exposure pose. Use only the mount belonging
            # to its native depth pixels. Stamped detectors use the capture join.
            mount, start = self._receipt_target_mount(pair)
            matrix, validated = mount if mount is not None else (None, None)
            if (not np.array_equal(pair.depth.get("body_from_optical"), matrix)
                    or pair.depth.get("mount_accuracy_validated") != validated):
                self._superseded_pair_revisions.add(pair.revision)
                pair = replace(pair, depth=dict(sample, body_from_optical=matrix, mount_accuracy_validated=validated,
                                                receipt_mount_start_ns=start))
        self._receipt_pair = pair
        if (self._pair_stamps_comparable and type(detector_ns) is int and detector_ns > 0
                and sample.get("source_stamp_ns")):
            owned = self._target_observation
            if (owned is not None and not owned.receipt_associated
                    and owned.revision in self._superseded_pair_revisions):
                # Keep a revoked capture available for its geometry rebuild;
                # a receipt estimate must not hide a known registration change.
                return
            precise = self._usable_target_pair()
            if (precise is not None and not precise.receipt_associated and precise.matches(objects)
                    and paired_inputs(precise, self._config, now)[0] is not None):
                return
            if (self._target_mount_required or self._pair_source[1] == "registered"
                    and "target_pair_max_delta_ns" in self._cfg):
                return
            pending = self._pending_detections
            start = max((stamp for stamp in pending if stamp <= sample["source_stamp_ns"]), default=None)
            if start is not None and start < detector_ns:
                first = pending[start][0]
                later = tuple(frame for stamp, (frame, _) in sorted(pending.items()) if stamp > start)
                if not any(index is not None for index in corroborated_crops(
                        first, later, sample["map"].shape, self._config.sustain_confidence)):
                    # Missing timing evidence permits the old weak estimate;
                    # an observed crop/identity break on the same clock does not.
                    return
            # Optional source identifiers must not make a legacy stream less
            # usable while the exact acquisition or bracketing detector is
            # still in flight. This estimate keeps both source identities and
            # its receipt clock; a later exact pair can replace it normally.
        self._install_target_pair(pair)
        self._pair_diagnostics.append(dict(source_key=self._pair_source, source_stamp_ns=detector_ns,
            capture_ms=None, depth_stamp_ns=sample.get("source_stamp_ns"), depth_receipt_ms=sample["frame_id"],
            timing="receipt", detector_receipt_ms=pair.detector_receipt_ms, visibility_receipt_ms=self._objects_ms,
            detector_publication_s=objects.get("timestamp"), inference_latency_ms=objects.get("latency_ms")))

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
        if not self._pair_stamps_comparable or self._pair_source is None or ns not in pending:
            return
        owned = previous if previous is not None else self._target_observation
        receipt_owned = owned if owned is not None and owned.receipt_associated else None
        if previous is not None and previous.receipt_associated:
            previous = None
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
            if self._detector_high_ns - ns >= self._depth_history.retain_ns:
                return
            later = tuple(frame for stamp, (frame, _) in sorted(pending.items()) if stamp > ns)
            if self._target_mount_required or self._pair_compensation_mapped:
                indices, crops, registrations = self._project_target_crops(objects, later, sample)
            if not self._target_mount_required and not registrations:
                indices = corroborated_crops(objects, later, sample["map"].shape, self._config.sustain_confidence)
            if not any(index is not None for index in indices):
                return
        elif ns != sample["source_stamp_ns"] and self._pair_compensation_mapped:
            _, crops, registrations = self._project_target_crops(objects, (), sample)
        depth_ns = sample["source_stamp_ns"]
        capture_ms = min(ns, depth_ns) // 10**6 if self._pair_clock_mapped else None
        if (not 0 <= now - current_receipt < self._config.max_obs_age_ms
                or not 0 <= now - sample["frame_id"] < self._config.depth_age_limit_ms
                or (capture_ms is not None and capture_ms > now)
                or any(self._pair_optical_frame and frame and frame != self._pair_optical_frame
                       for frame in (objects.get("source_frame_id"), sample.get("source_frame_id")))
                or (objects.get("source_frame_id") and sample.get("source_frame_id")
                    and objects["source_frame_id"] != sample["source_frame_id"])):
            return
        receipt_pair = self._receipt_pair
        track = self._state.tracker.track
        fix = track.measured_point if track is not None else None
        if (fix is not None and receipt_owned is not None and receipt_pair is not None
                and fix.revision is receipt_owned.revision
                and receipt_owned.revision is receipt_pair.revision
                and receipt_pair.depth.get("source_stamp_ns") == depth_ns
                and receipt_pair.source_key == self._pair_source
                and any(index is not None for index in corroborated_crops(
                    receipt_pair.detections, (current,), sample["map"].shape, self._config.sustain_confidence))):
            # An acquisition consumed by the track as a receipt estimate keeps that
            # clock and revision. A later bracket may corroborate its crop,
            # but cannot apply the same pixels again or turn receipt timing
            # into capture timing. An unconsumed estimate or a different exact
            # acquisition can still gain the available capture registration.
            self._join_receipt_target(now)
            return
        if previous is not None and sample is previous.depth and not rebuild:
            self._install_target_pair(previous.corroborated_by(
                current, indices, registrations, current_receipt, self._objects_received_tick_ms))
            return
        self._paired_depth_high_ns = depth_ns
        self._install_target_pair(TargetObservation(objects, sample, capture_ms, self._pair_source, receipt,
                                                   current if current is not objects else None, indices,
                                                   crops, registrations, confirmed_receipt_ms=current_receipt if current is not objects else None,
                                                   visibility_receipt_tick_ms=self._objects_received_tick_ms))
        self._pair_diagnostics.append(dict(source_key=self._pair_source, source_stamp_ns=ns,
            capture_ms=capture_ms, depth_stamp_ns=depth_ns, depth_receipt_ms=sample["frame_id"],
            timing="capture" if capture_ms is not None else "receipt",
            confirmed_by_ns=self._detector_high_ns, detector_receipt_ms=receipt, visibility_receipt_ms=current_receipt,
            detector_publication_s=objects.get("timestamp"), inference_latency_ms=objects.get("latency_ms")))

    def _historical_depth(self, ns, frame_id, received, received_tick_ms, projection):
        if self._pair_source is None or not ns:
            return
        depth = dict(map=projection.frame, source_key=self._pair_source, source_stamp_ns=ns,
                     source_frame_id=frame_id, frame_id=received, received_tick_ms=received_tick_ms,
                     receipt_timed=not self._pair_clock_mapped)
        if projection.ground is not None:
            depth["ground"] = projection.ground
        if self._pair_clock_mapped:
            depth["capture_ms"] = ns // 10**6
            depth["obstacle_capture_pose"] = self._capture_pose_at(ns)
            if ns < self._pose_segment_start_ns:
                depth["pose_epoch_mismatch"] = True
        elif self._depth_vendor.get("timestamp_source") == "driver_receive" and 0 < ns // 10**6 <= received:
            depth["obstacle_driver_ms"] = ns // 10**6
            depth["obstacle_driver_pose"] = self._capture_pose_at(ns)
            if ns < self._pose_segment_start_ns:
                depth["pose_epoch_mismatch"] = True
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
        received_tick_ms = int(time.monotonic() * 1000)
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
            self._apply_string(role, payload, epoch, generation, received, received_tick_ms)
            return
        with self._detector_ready:
            self._detector_ready.wait_for(lambda: owner is not self._detector_order or ticket == owner.turn)
            if owner is not self._detector_order:
                return
        try:
            self._apply_string(role, payload, epoch, generation, received, received_tick_ms)
        finally:
            with self._detector_ready:
                if owner is self._detector_order:
                    owner.turn += 1
                    self._detector_ready.notify_all()

    def _apply_string(self, role, payload, epoch, generation, received, received_tick_ms):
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
                stamped = type(ns) is int and ns > 0
                publication = observation_source(payload) if not stamped else None
                if stamped and self._detector_high_ns is not None and ns <= self._detector_high_ns:
                    return
                if publication is not None and self._detector_publication is not None and publication <= self._detector_publication:
                    return
                if publication is not None:
                    self._detector_publication = publication
                objects = timing_mod.freeze(self._normalise_boxes(payload))
                self._objects, self._objects_ms = objects, received
                self._objects_received_tick_ms = received_tick_ms
                self._recent.append(objects)
                if self._target_mount_required and not stamped:
                    while self._legacy_detections and received - self._legacy_detections[0][0] >= self._config.max_obs_age_ms:
                        self._legacy_detections.popleft()
                    self._legacy_detections.append((received, objects))
                else:
                    self._legacy_detections.clear()
                previous, self._target_observation = self._target_observation, None
                expected = self._pair_optical_frame
                valid_frame = not (expected and objects.get("source_frame_id") and objects["source_frame_id"] != expected)
                if stamped and valid_frame:
                    self._detector_high_ns = ns
                if self._pair_source is not None and stamped and valid_frame:
                    pending = self._pending_detections
                    self._expire_target_inputs(now)
                    pending[ns] = objects, received
                    if len(pending) > (self._depth_history.max_frames or 1024):
                        del pending[min(pending)]
                    self._join_target(ns, now, previous)
                else:
                    self._pending_detections.clear()
                self._join_receipt_target(now)
            elif role == "depth_summary":
                if self._depth_map is not None:
                    return
                source = observation_source(payload)
                if source is not None:
                    kind = "source" if type(payload.get("source_stamp_ns")) is int and payload["source_stamp_ns"] > 0 else "publication"
                    if self._summary_source and self._summary_source[0] == kind and source <= self._summary_source[1]:
                        return
                    self._summary_source = kind, source
                self._depth_bands = depth_mod.bands_from_summary(payload)
                self._depth_ms = received
                self._depth_received_tick_ms = received_tick_ms
                self._receipt_depth_sequence += 1
                self._receipt_depth = timing_mod.freeze(dict(bands=self._depth_bands,
                    source_key=self._pair_source, frame_id=received, received_tick_ms=received_tick_ms,
                    receipt_timed=True, receipt_sequence=self._receipt_depth_sequence))
                self._receipt_pair = None
                self._receipt_depth_seen = False
                self._join_receipt_target(now)
            elif role == "body_mount":
                stamp = payload.get("stamp_ns")
                if type(stamp) is int and stamp > 0:
                    self._mounts[stamp] = camera_mod.capture_mount(self._depth_vendor, payload)
                    # Capture metadata must outlive each still-valid depth and
                    # detector frame, independently of the feedback sample rate.
                    retain_ms = max(self._config.max_obs_age_ms, self._config.depth_age_limit_ms, self._history_ms)
                    cutoff = (now - retain_ms) * 10**6
                    for old in tuple(self._mounts):
                        if old < cutoff:
                            del self._mounts[old]
                    # Tiny transforms have a separate hard bound for an input
                    # burst; normal high-rate cameras retain their full time window.
                    while len(self._mounts) > 1024:
                        del self._mounts[min(self._mounts)]
                    if (stamp == self._depth_source_ns and self._objects is not None
                            and not self._objects.get("source_stamp_ns")):
                        self._join_receipt_target(now)
            elif role == "odom":
                self._ingest_odom(payload, now, received, received_tick_ms)
            if role in ("body_mount", "odom"):
                self._retire_changed_target_captures(stamp if role == "body_mount" and type(stamp) is int else None)

        if role in ("body_mount", "odom"):
            self._refresh_paired_surface()
        elif role == "objects":
            self._refresh_target_geometry()

    def _capture_pose_at(self, ns):
        if ns is None or ns < self._pose_segment_start_ns:
            return None
        return odom_mod.capture_pose_at(self._obstacle_poses, self._velocity_timeline, ns)

    def _record_absolute_pose(self, sample, now):
        history = self._obstacle_poses
        if sample is None or not 0 <= now - sample[1].stamp_ms <= self._history_ms + self._config.depth_age_limit_ms:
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
        cutoff = ns - (self._history_ms + self._config.depth_age_limit_ms) * 10**6
        while len(history) > 1 and history[1][0] < cutoff:
            history.popleft()
        return True

    def _ingest_odom(self, payload, now, received, received_tick_ms):
        # One input message may supply both an absolute anchor and the
        # velocity needed to reach it. Compare the two complete registrations
        # under the observation lock, including when the knot arrives later.
        old_history = tuple(self._obstacle_poses)
        old_timeline, revision = self._velocity_timeline, self._motion_revision
        self._apply_odom(payload, now, received, received_tick_ms)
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
            if now - seen > self._history_ms:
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
            if (measured and stamp == self._depth_source_ns and before is None and after is not None
                    and old_history and old_history[-1][0] <= stamp
                    and old_history[-1][1].stamp_ms == stamp // 10**6):
                # The latest depth fell within the last pose's millisecond.
                # Completing its first bracket changes this frame's wire proof,
                # but does not correct any previously registered world cells.
                continue
            if before != after:
                self._motion_revision += 1
                break

    def _apply_odom(self, payload, now, received, received_tick_ms):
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
            # A pose-only source can supply a finite pose delta under its own
            # clock. It does not create an instantaneous speed knot.
            if timeline is None and not any(v is not None for v in axes.values()):
                if self._odom_source_ms is not None and source <= self._odom_source_ms:
                    return
                self._odom, self._odom_source_ms, self._odom_ms = axes, source, source
                self._odom_received_ms, self._odom_stamp_verified = received, True
                self._odom_received_tick_ms = received_tick_ms
                return
            if timeline is None:
                timeline = odom_mod.VelocityTimeline(epoch=epoch)
            row = received, source, odom_mod.planar_feedback(axes)
            updated = timeline.insert(row, gap_ms=self._config.max_feedback_gap_ms, bias=self._lateral_pose_bias,
                                      retain_ms=self._history_ms + self._config.depth_age_limit_ms)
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
            if source == latest and (timeline is None or not timeline.rows or latest > timeline.rows[-1][1]):
                self._odom_received_tick_ms = received_tick_ms
            self._odom_received_ms, self._odom_source_ms, self._odom_ms = receipt, latest, latest
            self._odom_stamp_verified = True
            return
        if self._velocity_timeline is not None:
            self._reset_velocity_timeline()
        self._ingest_receipt_odom(payload, sample, received, packet_basis, received_tick_ms)

    def _ingest_receipt_odom(self, payload, sample, now, packet_basis, received_tick_ms=None):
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
                received_tick_ms = self._odom_received_tick_ms
        self._odom_received_tick_ms = received_tick_ms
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
            odom_mod.trim_velocity_history(self._velocity_history, now - self._history_ms - self._config.depth_age_limit_ms)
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

    def _depth_capture_mapped(self):
        return (camera_mod.source_capture_clock(self._depth_vendor)
                and self._depth_vendor.get("timestamp_source") != "driver_receive")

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
        if not self._depth_capture_mapped() or source // 10**6 > received_ms:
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
            epoch_mismatch = ns < self._pose_segment_start_ns
            geometry_changed = (epoch_mismatch != bool(sample.get("pose_epoch_mismatch"))
                                or not np.array_equal(matrix, sample.get("body_from_optical"))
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
        updated = dict(sample, obstacle_capture_pose=pose, pose_epoch_mismatch=epoch_mismatch, body_from_optical=matrix,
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

    def _command_near_grid(self, projection, geometry, mount, source, receipt):
        if (not self._config.local_planning or self._config.local_controller != "dwa" or self._config.odom_expected
                or geometry is None or mount is None or not source or not self._depth_capture_mapped()
                or source // 10**6 > receipt):
            return None
        return projection.grid_for(geometry, require_valid_depth=True, check_free_space=True)

    def _update_command_near_cells(self, grid, geometry, source):
        if grid is not None:
            self._command_near_cells = policy_mod.command_near_cells(
                self._command_near_cells, grid, geometry, self._config, source // 10**6,
                self._published_commands.snapshot())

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
        near_grid = self._command_near_grid(projection, geometry, mount, stamp, self._depth_ms)
        with self._obs_lock:
            _, current_pose = self._surface_pose(self._config.scan_geometry or self._config.local_geometry,
                                                 stamp, self._depth_ms)
            if (self._depth_projection is before and revision == self._motion_revision and current_pose == pose
                    and self._mounts.get(stamp) is mount):
                self._depth_projection, self._depth_ground = projection, projection.ground
                self._update_command_near_cells(near_grid, geometry, stamp)
                self._surface_previous, self._surface_motion_revision = previous, revision
                self._classified_pose, self._surface_mount = pose, mount
                self._retire_changed_target_captures()

    def _on_image(self, message, *, epoch=None):
        """The raw camera frame, kept compressed until something draws it."""
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        sec, nano = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
        ns = sec * 10**9 + nano if type(sec) is int and sec >= 0 and type(nano) is int and 0 <= nano < 10**9 else None
        with self._obs_lock:
            if epoch is not None and epoch != self._input_epoch:
                return
            self._view_image_identity = (ns, getattr(header, "frame_id", None))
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
        received_ms = int(time.time() * 1000) if received_ms is None else received_ms
        received_tick_ms = int(time.monotonic() * 1000)
        with self._obs_lock:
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
            self._install_depth_map(depth, before, source, source_frame, received_ms, received_tick_ms, epoch, source_generation)
        finally:
            if source:
                with self._obs_lock:
                    self._depth_inflight.discard(owner)

    def _install_depth_map(self, depth, before, source, source_frame, received_ms, received_tick_ms, epoch, source_generation):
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
            near_grid = self._command_near_grid(projection, geometry, mount, source, received_ms)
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
                self._historical_depth(source, source_frame, received_ms, received_tick_ms, projection)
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
                self._update_command_near_cells(near_grid, geometry, source)
                observed = received_ms
                self._depth_front_flank_ms = tuple(observed if hit else stamp
                                                   for hit, stamp in zip(flanks, self._depth_front_flank_ms))
                self._depth_passing_flanks = tuple((observed if near else stamp, seen)
                                                   for near, seen, (stamp, _) in
                                                   zip(passing, visible, self._depth_passing_flanks))
                self._depth_bands = bands
                self._depth_ms = received_ms
                self._depth_received_tick_ms = received_tick_ms
                while self._registration_times and received_ms - self._registration_times[0][0] > self._history_ms:
                    self._registration_times.popleft()
                mapped = bool(source and self._depth_capture_mapped())
                self._registration_times.append((received_ms, source if mapped else received_ms * 10**6, mapped))
                if not mapped and source and self._depth_vendor.get("timestamp_source") == "driver_receive":
                    self._registration_times.append((received_ms, source, True))
                self._depth_coordinate_frame = source_frame or None
                self._depth_source_ns = source or None
                if source:
                    self._depth_high_ns = source
                self._receipt_depth_sequence += 1
                sample = dict(map=projection.frame, source_key=self._pair_source,
                    source_frame_id=source_frame, frame_id=received_ms, received_tick_ms=received_tick_ms,
                    receipt_timed=True, receipt_sequence=self._receipt_depth_sequence)
                if source:
                    sample["source_stamp_ns"] = source
                if projection.ground is not None:
                    sample["ground"] = projection.ground
                if self._target_mount_required:
                    sample["body_mount_required"] = True
                self._receipt_depth = timing_mod.freeze(sample)
                self._receipt_pair = None
                self._receipt_depth_seen = False
                self._join_receipt_target(int(time.time() * 1000))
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

    @staticmethod
    def _receipt_age(received, received_tick, now, now_tick):
        if not received or received > now or (received_tick is not None and received_tick > now_tick):
            return math.inf
        return max(now - received, now_tick - received_tick if received_tick is not None else 0)

    def _obstacle_observation_ms(self):
        return self._depth_ms

    def _compensated_capture(self, ns, receipt, now, *, ground=None):
        """Build a bounded registration candidate under the observation lock."""
        vendor = self._depth_vendor
        if (not ns or not receipt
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
        if self._receipt_age(odom_receipt, self._odom_received_tick_ms, now, int(time.monotonic() * 1000)) >= feedback_age:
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
        detector_receipt = pair.visibility_receipt_ms
        if pair.confirmed_by is not None and pair.registrations:
            confirmed_ns = pair.confirmed_by.get("source_stamp_ns")
            live = self._pending_detections.get(confirmed_ns)
            if live is None or live[0] is not pair.confirmed_by or pair.registrations[-1][0] != confirmed_ns:
                return None
            # A newly acquired, geometrically corroborating detector can
            # establish current target visibility. The native range retains
            # its original first receipt and its independent expiry.
            if detector_receipt != live[1]:
                return None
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
            now_tick = int(time.monotonic() * 1000)
            self._expire_target_inputs(now)
            objects_ms = self._objects_ms
            objects = self._objects if self._receipt_age(objects_ms, self._objects_received_tick_ms, now, now_tick) <= max_age else None
            observation = self._obstacle_observation_ms()
            candidate = (self._compensated_capture(self._depth_source_ns, self._depth_ms, now,
                                                   ground=self._depth_ground)
                         if with_capture_timing and self._depth_map is not None else None)
            fresh_depth = self._receipt_age(observation, self._depth_received_tick_ms, now, now_tick) <= depth_age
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
            if depth is not None and self._depth_source_ns is not None and self._depth_source_ns < self._pose_segment_start_ns and (
                    camera_mod.source_capture_clock(self._depth_vendor) or self._depth_vendor.get("timestamp_source") == "driver_receive"):
                depth["pose_epoch_mismatch"] = True
            if depth is not None and candidate is not None:
                depth["compensation"] = candidate
            if depth is not None and self._depth_map is not None:
                depth["receipt_timed"] = True
                if self._depth_source_ns and self._depth_capture_mapped():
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
                if any(self._command_near_cells):
                    depth["command_near_cells"] = self._command_near_cells
                if any(stamp is not None for stamp in self._depth_front_flank_ms):
                    depth["front_flank_ms"] = self._depth_front_flank_ms
                blind_flanks = tuple(None if seen else stamp for stamp, seen in self._depth_passing_flanks)
                if any(stamp is not None for stamp in blind_flanks):
                    depth["blind_passing_flank_ms"] = blind_flanks
                if with_capture_timing:
                    depth["control_ms"] = now
                    depth["received_tick_ms"] = self._depth_received_tick_ms
                    depth["objects_received_tick_ms"] = self._objects_received_tick_ms
                    depth["published_commands"] = self._published_commands.snapshot()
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
                    if (ns is not None and 0 < ns // 10**6 <= self._depth_ms
                            and self._depth_vendor.get("timestamp_source") == "driver_receive"):
                        depth["obstacle_driver_ms"] = ns // 10**6
                        depth["obstacle_driver_pose"] = self._capture_pose_at(ns)
                    if ns is not None and self._depth_capture_mapped():
                        depth["capture_ms"] = ns // 10**6
                        depth["receipt_timed"] = False
                        pose = self._capture_pose_at(ns)
                    else:
                        pose = odom_mod.obstacle_pose_at(self._obstacle_poses, self._depth_ms * 10**6)
                    if pose is not None and not depth.get("pose_epoch_mismatch"):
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
                if (pair is not None and pair.matches(objects)
                        and self._receipt_age(pair.metric_receipt_ms, pair.metric_receipt_tick_ms, now, now_tick) < depth_age
                        and self._receipt_age(pair.visibility_receipt_ms, pair.visibility_receipt_tick_ms, now, now_tick) < max_age):
                    qualified = self._compensated_pair(pair, now) if with_capture_timing else None
                    depth["target_observation"] = qualified or pair
            received_ms = self._odom_received_ms or self._odom_ms
            odom_age = now - self._odom_ms
            receipt_age = self._receipt_age(received_ms, self._odom_received_tick_ms, now, now_tick)
            odom = self._odom if self._odom_ms and receipt_age <= self._odom_max_age_ms else None
            source_fresh = 0 <= odom_age <= self._odom_max_age_ms
            if odom is not None and not source_fresh:
                # The packet is new, but these speeds were measured too long
                # ago to represent current feedback. Keep the source identity.
                odom = dict.fromkeys(("vx", "vy", "wz"))
                if self._odom_source_ms is not None:
                    odom["speed_observation_ms"] = self._odom_source_ms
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
                if receipt_age <= self._config.max_feedback_gap_ms:
                    odom = {**odom, "received_ms": received_ms, "received_tick_ms": self._odom_received_tick_ms}
                    if self._odom_source_ms is not None:
                        odom["source_sample_id"] = self._odom_source_ms
                    timeline = self._velocity_timeline
                    if timeline is not None:
                        odom["speed_observation_ms"] = self._odom_source_ms
                        odom["motion_revision"] = self._motion_revision
                        if source_fresh and timeline.rows[-1][2] is not None:
                            odom["velocity_timeline"] = timeline
                    if source_fresh and self._velocity_history and (timeline is None or timeline.rows[-1][2] is not None):
                        odom["velocity_history"] = tuple(self._velocity_history)
                    if self._lateral_pose_bias and pose is None:
                        odom["lateral_pose_bias"] = self._lateral_pose_bias
                if self._odom_stamp_verified and (self._velocity_timeline is not None or odom_age <= policy_mod.ODOM_GAP_MS):
                    odom = {**odom, "stamp_ms": self._odom_ms}
        depth, odom = policy_mod.camera_odometry_inputs(self._config, self._state, depth, odom)
        return objects, depth, odom, objects_ms

    def _forward_check(self, decision, previous_twist, depth, odom, objects_ms, *, renewable=True,
                       target_source=None, input_revision=None):
        """Retain a selected plan's target and route provenance for the next planning tick."""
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
            mount = depth.get("body_from_optical")
            if mount is None:
                return None
            geometry = replace(config.local_geometry.mounted(mount),
                               free_space_validated=depth.get("mount_accuracy_validated") is True)
            mount_frame = capture_pose.frame if capture_pose is not None else None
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
        mounted_arc = (state.use_body_mount and state.camera_arc_selected and scan.command_only
                       and route is not None and not route.geometry.camera_approx
                       and np.array_equal(route.geometry.base_from_optical, mount))
        if (mount_frame is None and scan.receipt_only and scan.views and
                (geometry is config.local_geometry or mounted_arc) and scan.views[-1][0] == depth["frame_id"]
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
            capture = depth_mod.geometry_ms(depth, depth_ms)
            previous_passage = state.published_camera_passage
            if (previous_passage is not None and previous_passage.corridor_corner
                    and state.dwa_trace.get("retained_route")):
                passage = previous_passage.advance(config, state.view_detour, occupied, capture,
                                                   corner_only=bool(state.dwa_trace.get("corner_only")))
            else:
                passage = policy_mod.CameraPassage(state.view_detour, occupied, capture,
                                                    track.generation if track else None, state.view_detour.corridor_corner)
        evidence = None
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
                             range_revision=fix.revision if fix is not None else None,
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
                self._last_wire_seq, self._paused, self._output_blocked, self._running,
                id(self._state.route_commitment), id(self._state.goal_anchor))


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


    def _published_acceleration(self, now_ms, history=None):
        """Last request change from successful writes, without crossing a watchdog gap."""
        history = history if history is not None else self._published_commands.snapshot()
        rows = history.rows
        if len(rows) < 2:
            return None
        stamp, command, until = rows[-1]
        if not stamp <= now_ms < until:
            return None
        for before, previous, held_until in reversed(rows[:-1]):
            if before < stamp:
                if held_until < stamp or before < history.unknown_until_ms:
                    return None
                dt = (stamp - before) / 1000
                return tuple((value - old) / dt for value, old in zip(command, previous))
        return None


    def next_command(self):
        """Plan a proposal while keeping execution state tied to the actual writer."""
        state = self._state
        previous = state.commanded
        try:
            return self._plan_next_command()
        finally:
            # Planning may propose a stop, time out, or be superseded. None
            # changes the chassis request until a write succeeds. This also
            # observes a newer timer write that happened during planning.
            with self._output_lock:
                if self._state is state:
                    state.commanded = self._wire_twist if self._wire_twist is not None else previous
                    state.commanded_vx = state.commanded[0]


    def _plan_next_command(self):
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
            if self._wire_twist is not None:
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
        snapshot_wall_ms = int(time.time() * 1000)
        snapshot_tick_ms = int(time.monotonic() * 1000)
        history = (depth or {}).get("published_commands") or self._published_commands.snapshot()
        if depth is not None:
            depth = dict(depth, previous_acceleration=self._published_acceleration(snapshot_wall_ms, history))
        planning_ms = (depth or {}).get("control_ms") or snapshot_wall_ms
        if odom is not None:
            # Startup response follows actual writes in every controller,
            # independently of depth and capture-timing availability.
            odom = dict(odom, control_ms=planning_ms, published_commands=history)
        admission_deadline = planning_ms + self._ttl_ms
        if self._config.local_planning and depth is not None and not self._state.active_scan.active:
            image_ms = depth_mod.observation_ms(depth)
            if image_ms is not None:
                image_end = image_ms + min(self._config.depth_age_limit_ms, self._config.max_obs_age_ms)
                if planning_ms < image_end:
                    # Source capture time places geometry; the first receipt
                    # supplies the legacy execution window. Metadata about an
                    # older exposure must not consume the packet's delivery
                    # budget before it has even been planned.
                    admission_deadline = min(admission_deadline, image_end)
        max_age = ((self._descriptor or {}).get("rate") or {}).get("max_obs_age_ms")
        bounded_age = type(max_age) in (int, float) and 0 < max_age < math.inf
        frame_ms = depth_mod.observation_ms(depth)
        if bounded_age and frame_ms is not None and depth.get("control_ms", frame_ms) >= self._visual_deadline(depth, frame_ms, max_age):
            depth["capture_invalid"] = True
        input_revision, selection_constraints = None, None
        dwa_time_left = None
        epoch, action_id = self._output_epoch, self._acp_action_id
        if self._config.local_controller == "dwa":
            input_revision = _motion_inputs(objects, depth, odom)
            selection_constraints = self._dwa_constraints()
            capture = frame_ms or planning_ms
            feedback = (odom or {}).get("received_ms") or planning_ms
            admission_deadline = min(admission_deadline, self._visual_deadline(depth, capture, self._config.depth_age_limit_ms))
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
        admission_tick_ms = snapshot_tick_ms + admission_deadline - snapshot_wall_ms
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
        target_independent = (decision.status == policy_mod.SEARCHING and not any(values[:2])
                              and values[5] and self._state.search_sweep_checked)
        obs_ms = (now_ms if target_independent or objects is None and self._state.goal_anchor is not None
                  else objects_ms or now_ms)
        pair = (depth or {}).get("target_observation")
        if not target_independent and pair is not None and pair.observation_ms is not None:
            obs_ms = min(obs_ms, pair.observation_ms)
        if (self._config.watchdog_ms > 300 or decision.status == policy_mod.BLIND or scan_guarded or scan.active
                or was_searching) and not any(values):
            # A hold applies now, even when the last input is about to expire.
            obs_ms = now_ms
        elif (self._config.local_planning and any(values)
                and depth is not None and depth.get("frame_id") is not None):
            obs_ms = min(obs_ms, depth_mod.observation_ms(depth, scan.single_depth_ms or depth["frame_id"]))
            if odom is not None and odom.get("received_ms") is not None:
                obs_ms = min(obs_ms, odom["received_ms"])
        camera_arc = self._state.camera_arc_selected
        if camera_arc and not bounded_age:
            max_age, bounded_age = self._config.max_obs_age_ms, True
        stale = (self._config.local_planning and any(values)
                 and bounded_age and now_ms >= self._visual_deadline(depth, obs_ms, max_age))
        prefix_deadline = None
        if self._state.checked_prefix and any(values):
            feedback_ms = (odom or {}).get("received_ms")
            depth_ms = depth_mod.observation_ms(depth, scan.current_frame)
            if feedback_ms is not None and depth_ms:
                prefix_deadline = min(feedback_ms + self._config.max_feedback_gap_ms,
                                      self._visual_deadline(depth, depth_ms, self._config.depth_age_limit_ms))
        # Only the actions consuming these measured inputs inherit their
        # original deadlines. A fresh protocol message cannot renew either.
        measured_deadlines = []
        if any(values) and self._config.local_planning and depth:
            measured_deadlines.append(depth_mod.observation_ms(depth) + self._config.depth_age_limit_ms)
        if any(values) and odom is not None and odom.get("received_ms") is not None:
            measured_deadlines.append(odom["received_ms"] + min(self._odom_max_age_ms, self._config.max_feedback_gap_ms))
        evidence_deadline = min(measured_deadlines, default=None)
        plan_deadline = None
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
        planning_blocked = False
        if (origin is None and not camera_arc and any(values) and self._config.local_planning
                and depth is not None and depth.get("map") is not None
                and (self._config.scan_geometry or self._config.local_geometry) is not None):
            direct_ms = admission_ms or self._ttl_ms
            track = self._state.tracker.track
            fix = track.measured_point if track is not None else None
            if (decision.status == policy_mod.APPROACHING and self._state.use_body_mount
                    and policy_mod.planar_feedback(odom) is not None and previous_twist[0] > 0 and values[0] > 0
                    and min(0., previous_twist[2]) <= values[5] <= max(0., previous_twist[2])
                    and fix is not None and fix.state_deadline_ms is not None):
                # Continued forward motion with steady or unwinding steering only needs
                # its publishable target window plus the full stopping sweep.
                admission_deadline = min(admission_deadline, fix.state_deadline_ms)
                admission_tick_ms = snapshot_tick_ms + admission_deadline - snapshot_wall_ms
                direct_ms = admission_deadline - planning_ms
            selected = policy_mod.select_direct_command(depth, odom, self._config, self._state,
                decision, values, previous_twist, admission_ms=direct_ms,
                shape=lambda command: self._shape_command(command, previous_twist))
            if selected is None:
                planning_blocked = True
                values = decision.values = [0.] * ACTION_DIM
                decision.status, decision.reason = policy_mod.AVOIDING, "当前可见空间不足以执行该运动"
                forward_check = None
                obs_ms = now_ms
            else:
                values = decision.values = selected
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
        # Planning owns geometry. A plan that used up its input window is
        # discarded; publication never regenerates it against a later scene.
        if (self._state.checked_prefix or camera_arc or straight_handoff) and any(values) and not stale and plan_deadline is None:
            plan_deadline = prefix_deadline
            if plan_deadline is None or now_ms >= plan_deadline:
                values = decision.values = [0.] * ACTION_DIM
                decision.reason = "局部规划：弧段所用深度或运动反馈已到期，停车"
                obs_ms = now_ms
                plan_deadline = None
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
        if expired_turn or stale:
            if scan is not previous_scan or not issued_yaw:
                scan.issued_yaw = False
            if expired_turn:
                scan.turn_until_ms = 0
                scan.turn_stop_ms = now_ms
                status, reason = policy_mod.AVOIDING, "主动观察：转向指令窗口已到期，停车等待新反馈"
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
            plan_deadline = None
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
        if not any(values) and (scan is not previous_scan or not issued_yaw):
            scan.issued_yaw = False
            scan.turn_until_ms = 0
            scan.turn_stop_ms = previous_turn_stop_ms if scan is previous_scan else None
        if decision.predicted_search and any(values):
            message["ttl_ms"] = min(message["ttl_ms"], self._config.max_feedback_gap_ms,
                                    depth_mod.observation_ms(depth) + self._config.depth_age_limit_ms - now_ms)
        if origin is not None and forward_check is not None and forward_check.motion_guard is not None:
            proof_end = forward_check.motion_guard.deadline_ms
            plan_deadline = min(proof_end, plan_deadline or proof_end)
        if plan_deadline is not None:
            message["ttl_ms"] = min(message["ttl_ms"], plan_deadline - now_ms)
        if values[5] and scan.turn_until_ms:
            message["ttl_ms"] = min(message["ttl_ms"], scan.turn_until_ms - now_ms)
            if buffered_turn:
                scan.turn_until_ms = now_ms + message["ttl_ms"]
        if any(values):
            fixed_ends = (plan_deadline, evidence_deadline,
                          scan.turn_until_ms if buffered_turn else None,
                          forward_check.coast_deadline_ms if forward_check is not None else None)
            window = self._plan_window(message, (objects, depth, odom, objects_ms),
                                       proof=forward_check, admission_end_ms=admission_deadline,
                                       admission_end_tick_ms=admission_tick_ms,
                                       fixed_ends=(*fixed_ends, prefix_deadline))
            if window is None:
                if origin is not None:
                    self._veto_dwa(origin, "publish_expired")
                self._state.commanded = self._wire_twist or previous_twist
                self._state.commanded_vx = self._state.commanded[0]
                if scan is not previous_scan or not issued_yaw:
                    scan.issued_yaw = False
                    scan.turn_until_ms = 0
                    scan.turn_stop_ms = previous_turn_stop_ms if scan is previous_scan else None
                return None
        if origin is not None and any(values):
            origin = replace(origin, forward_check=forward_check)
            # _plan_window dates the packet after planning and the forward checks.
            rejection = self._dwa_publish_rejection(message, origin, int(time.time() * 1000))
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
        expired_route = bool(publication_veto == "publish_expired" and origin is not None
                             and (origin.acceptance.route_points or origin.acceptance.motion_guard.probe_region)
                             and not expired_turn
                             and decision.status not in (policy_mod.ARRIVED, policy_mod.FAILED))
        self._remember_decision(
            message, epoch, action_id, publication_veto if origin is None else None,
            expired_route=expired_route,
            discarded_proposal=publication_veto in _DISCARD_WITHOUT_STOP and not expired_turn and not planning_blocked)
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

    def _plan_window(self, message, snapshot, *, proof=None, admission_end_ms=None,
                     admission_end_tick_ms=None, fixed_ends=()):
        """Date a planned command from the first receipts it actually consumed."""
        objects, depth, odom, objects_ms = snapshot
        now_ms, tick_ms = int(time.time() * 1000), int(time.monotonic() * 1000)
        config = self._config
        max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms")
        max_age = int(max_age) if type(max_age) in (int, float) and 0 < max_age < math.inf else config.max_obs_age_ms
        dependencies = []

        def depend(key, receipt, age, received_tick=None):
            if type(receipt) is not int or receipt <= 0:
                return
            # Legacy in-process scenes have wall receipts only. Once anchored,
            # the saved plan window is never rebuilt by the publisher.
            if received_tick is None:
                received_tick = tick_ms - (now_ms - receipt)
            dependencies.append(timing_mod.ReceiptDependency(key, receipt, int(received_tick), int(age)))

        if depth is not None:
            depend(("depth", depth.get("source_key"), depth.get("source_stamp_ns")),
                   depth_mod.observation_ms(depth), config.depth_age_limit_ms, depth.get("received_tick_ms"))
        pair = (depth or {}).get("target_observation")
        guard = self._last_decision.dwa_acceptance.motion_guard if self._last_decision and self._last_decision.dwa_acceptance else None
        coasting = proof is not None and proof.coast_deadline_ms is not None
        if coasting:
            pair = proof.range_pair
        anchor_only = (proof is not None and not proof.target_ms
                       and (guard is None or guard.measured_target is None and guard.association is None))
        goal_memory = bool(self._state.goal_anchor is not None and not coasting
                           and (anchor_only or guard is not None and guard.corner_only))
        target_independent = (self._last_decision is not None
                              and self._last_decision.status == policy_mod.SEARCHING
                              and not any(message["values"][:2]) and message["values"][5]
                              and self._state.search_sweep_checked)
        if not goal_memory and not target_independent:
            if pair is not None:
                depend(("range", pair.source_key, pair.revision), pair.depth.get("frame_id"),
                       config.depth_age_limit_ms, getattr(pair, "metric_receipt_tick_ms", None))
                visible = getattr(pair, "visibility_receipt_ms", None) or pair.detector_receipt_ms
                depend(("target", pair.source_key, observation_source(pair.confirmed_by or pair.detections)),
                       visible, config.max_obs_age_ms, getattr(pair, "visibility_receipt_tick_ms", None))
            elif objects is not None:
                depend(("target", observation_source(objects)), objects_ms, config.max_obs_age_ms,
                       (depth or {}).get("objects_received_tick_ms"))
            track = self._state.tracker.track
            fix = track.measured_point if track is not None else None
            expired_probe_range = (self._state.use_body_mount and guard is not None and guard.probe_region
                                   and guard.measured_target is None
                                   and not coasting and track is not None and track.observed and objects is not None
                                   and fix is not None and fix.state_deadline_ms is not None
                                   and fix.state_deadline_ms <= guard.checked_ms)
            if fix is not None and not expired_probe_range:
                # Bearing-only detector updates can keep the identity visible
                # while planning still consumes an older metric point.
                depend(("metric", track.generation, fix.revision),
                       fix.metric_receipt_ms or fix.received_ms, config.depth_age_limit_ms,
                       fix.metric_receipt_tick_ms)
                depend(("visibility", track.generation, fix.revision),
                       fix.visibility_receipt_ms or fix.received_ms, config.max_obs_age_ms,
                       fix.visibility_receipt_tick_ms)
                if fix.state_deadline_ms is not None:
                    fixed_ends = (*fixed_ends, fix.state_deadline_ms)
        if odom is not None:
            receipt = odom.get("received_ms")
            budget = min(self._odom_max_age_ms, config.max_feedback_gap_ms)
            speed_ms = odom.get("received_speed_ms")
            if type(speed_ms) is int and receipt is not None:
                # The transport delay counts toward the lifetime of this unique speed sample.
                budget = min(budget, policy_mod.SPEED_SAMPLE_MAX_AGE_MS) - max(0, receipt - speed_ms)
            depend(("motion", odom.get("source_sample_id")), receipt, budget, odom.get("received_tick_ms"))
        if not dependencies:
            depend(("observation", message["obs_stamp_ms"]), message["obs_stamp_ms"], max_age)
        end = min(message["stamp_ms"] + message["ttl_ms"],
                  admission_end_ms if admission_end_ms is not None else math.inf)
        ends = tuple((int(end_ms), tick_ms + int(end_ms - now_ms)) for end_ms in fixed_ends if end_ms is not None)
        end_tick = tick_ms + int(end - now_ms)
        if admission_end_tick_ms is not None:
            end_tick = min(end_tick, admission_end_tick_ms)
        window = timing_mod.legacy_wire_window(tuple(dependencies), now_ms=now_ms, now_tick_ms=tick_ms,
            driver_age_ms=max_age, admission_end_ms=int(end), admission_end_tick_ms=end_tick,
            ttl_cap_ms=int(self._ttl_ms), fixed_ends=ends)
        if window is not None:
            message.update(obs_stamp_ms=window.obs_stamp_ms, stamp_ms=window.stamp_ms, ttl_ms=window.ttl_ms)
            windows = self._plan_windows
            windows[message["seq"]] = window
            self._plan_owners[message["seq"]] = (self._output_epoch, id(self._state), self._state.target,
                                                 self._acp_action_id, tuple(message["values"]))
            while len(windows) > 128:
                oldest = next(iter(windows))
                del windows[oldest]
                self._plan_owners.pop(oldest, None)
                self._plan_diagnostics.pop(oldest, None)
        return window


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
            # The first receipt of the active observation. Original capture
            # clocks remain in Navi's geometry and target provenance.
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
            epoch = None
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
                message = self.next_command()
                decided = time.monotonic()
                with self._output_lock:
                    if epoch != self._output_epoch:
                        self._supersede_message(message)
                        return
                    if self._command_timer is not None:
                        if not self._stage_command(message, epoch):
                            return
                    elif message is not None:
                        publishing = True
                        self._publish_command(message)
                        publishing = False
                finished = time.monotonic()
                period = 1.0 / self._rate_hz
                interval = self._last_tick - previous if previous else 0.
                if self._config.local_planning and (interval > 2 * period or finished - entered > period):
                    log.info("navi slow tick: interval=%.1f ms lock=%.1f ms decision=%.1f ms publish=%.1f ms seq=%s",
                             interval * 1000, (started - entered) * 1000, (decided - started) * 1000,
                             (finished - decided) * 1000, message["seq"] if message is not None else None)
            except Exception as error:                        # noqa: BLE001
                with self._output_lock:
                    work = self._scheduled_command
                    retained = (not publishing and epoch == self._output_epoch
                                and not self._paused and not self._output_blocked and self._running
                                and self._wire_moving and work is not None and work.sent
                                and work is self._wire_work and work.stop_reason is None
                                and int(time.time() * 1000) < work.expires_ms
                                and time.monotonic() < work.expires_at)
                    if not retained:
                        if work is None or work.stop_reason is None:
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


    def _dwa_publish_rejection(self, message, origin, now_ms, *, sent=False):
        """Check plan ownership and the control contract, without inspecting a new scene."""
        if (origin.epoch != self._output_epoch or origin.state_id != id(self._state)
                or origin.target != self._state.target or origin.action_id != self._acp_action_id
                or self._output_blocked or self._paused or not self._running):
            return "superseded"
        acceptance = origin.acceptance
        if acceptance.repair_parent is not None and self._state.committed_route is not acceptance:
            basis = self._state.route_commitment
            if (basis is None or self._state.committed_route is None
                    or basis.route_id != acceptance.repair_parent
                    or basis.anchor is not self._state.goal_anchor or basis.generation != origin.generation):
                return "superseded"
        if message["values"] != self._dwa_values(origin):
            return self._note_dwa_veto_detail(origin, "publish_contract", "values_changed")
        if origin.constraints != self._dwa_constraints():
            return self._note_dwa_veto_detail(origin, "publish_contract", "constraints_changed")
        end = message["stamp_ms"] + message["ttl_ms"]
        max_age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms")
        if type(max_age) in (int, float) and 0 < max_age < math.inf:
            end = min(end, message["obs_stamp_ms"] + max_age)
        if not message["stamp_ms"] <= now_ms < end:
            return "publish_expired"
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
            self._plan_diagnostics[message["seq"]] = identity
            while len(self._plan_diagnostics) > 128:
                del self._plan_diagnostics[next(iter(self._plan_diagnostics))]
            if veto is not None:
                self._dwa_event(identity, "veto", veto)

    def _diagnostic_for(self, message):
        staged = self._staged_diagnostic
        return (staged[1] if staged is not None and staged[0] == message["seq"]
                else self._plan_diagnostics.get(message["seq"]))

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


    def _continuing_dwa_output(self, origin):
        return bool(origin is not None and self._wire_moving and self._wire_dwa_origin is not None
                    and self._wire_dwa_origin.identity == origin.identity
                    and self._dwa_last_published == origin.identity)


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
        state.commanded = self._wire_twist or (0., 0., 0.)
        state.commanded_vx = state.commanded[0]
        if self._last_decision is not None:
            self._last_decision.dwa_acceptance = None
            if self._last_decision.values and any(self._last_decision.values):
                self._last_decision.values = [0.] * ACTION_DIM
                action = "等待续接" if reason in _DISCARD_WITHOUT_STOP else "停车"
                self._last_decision.reason = f"局部规划：已检查的DWA指令失效，{action}（{reason}）"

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


    def _stage_command(self, message, epoch):
        """Transfer a selected plan; repeated sends consume its original window."""
        with self._output_lock:
            if epoch != self._output_epoch or self._output_blocked:
                self._supersede_message(message)
                return False
            previous = self._scheduled_command
            if previous is not None and previous.stop_reason is not None:
                return False
            if message is None:
                return True
            diagnostic = self._diagnostic_for(message)
            if not any(message["values"]):
                if diagnostic is not None and diagnostic.discarded_proposal:
                    return True
                self._scheduled_command = None
                return self._send_scheduled(message, int(time.time() * 1000), self._ttl_ms,
                                            diagnostic=diagnostic)
            now_ms, now_tick = int(time.time() * 1000), time.monotonic()
            origin = self._dwa_for_message(message)
            if origin is not None:
                reason = self._dwa_publish_rejection(message, origin, now_ms)
                if reason is not None:
                    self._veto_dwa(origin, reason)
                    return False
            end = message["stamp_ms"] + message["ttl_ms"]
            age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
            end = min(end, message["obs_stamp_ms"] + age)
            window = getattr(self, "_plan_windows", {}).get(message["seq"])
            end_tick = window.expires_tick_ms / 1000 if window is not None else now_tick + (end-now_ms)/1000
            if now_ms >= end or now_tick >= end_tick:
                return False
            staged = self._staged_forward_check
            check = origin.forward_check if origin is not None else (
                staged[1] if staged is not None and staged[0] == message["seq"] else None)
            scan = self._state.active_scan
            command_only = not self._config.odom_expected and self._state.motion_source == "command"
            turn = scan if scan.buffered_turn and scan.turn_until_ms and message["values"][5] else None
            leg = self._state.executing_leg
            work = _ScheduledCommand(dict(message, values=list(message["values"])), int(end), end_tick, turn,
                leg=leg, feedback=scan if leg is not None else None, forward_check=check,
                command_only=command_only, camera_arc_end_ms=int(end) if self._state.camera_arc_selected else None,
                dwa_origin=origin, diagnostic=diagnostic)
            self._pending_route = None
            # The scheduled slot serializes a takeover. Keep task ownership
            # unchanged until a successful write, so a failed candidate can
            # leave the original, still-live plan in place.
            self._scheduled_command = work
            self._dispatch_command()
            if (not work.sent and self._scheduled_command is work and previous is not None
                    and previous.sent and now_ms < previous.expires_ms and now_tick < previous.expires_at):
                self._scheduled_command = previous
            return True


    def _dispatch_command(self):
        """Publish the selected command; only the planner performs geometry work."""
        with self._output_lock:
            if self._publisher is None:
                return
            work = self._scheduled_command
            if work is None:
                return
            now_ms, tick = int(time.time() * 1000), time.monotonic()
            if work.stop_reason is not None:
                if self._send_scheduled(None, now_ms, self._ttl_ms, dwa_origin=work.dwa_origin,
                                        diagnostic=work.diagnostic, stop_reason=work.stop_reason):
                    if self._scheduled_command is work:
                        self._scheduled_command = None
                return
            if not self._running or self._paused or self._output_blocked:
                return
            remaining = min(work.expires_ms - now_ms, int(round((work.expires_at-tick)*1000)))
            if remaining <= 0 or now_ms < work.message["stamp_ms"]:
                self._scheduled_command = None
                timed_motion = (work.turn is not None or work.leg is not None
                                or work.dwa_origin is not None and work.dwa_origin.acceptance.angle_controlled)
                if timed_motion and work.sent:
                    self._output_stop = (now_ms, "速度指令窗口已到期", False)
                    self._send_scheduled(None, now_ms, self._ttl_ms, dwa_origin=work.dwa_origin,
                                         diagnostic=work.diagnostic, stop_reason="publish_expired")
                return
            if work.sent and now_ms <= getattr(self, "_wire_write_ms", -1):
                return
            if self._send_scheduled(work.message, now_ms, remaining, dwa_origin=work.dwa_origin,
                                    diagnostic=work.diagnostic):
                work.sent = True


    def _next_wire_seq(self, requested):
        """Allocate under the output lock, including attempts the transport may lose."""
        self._wire_seq = max(self._wire_seq + 1, requested)
        return self._wire_seq

    def _send_scheduled(self, message, now_ms, ttl_ms, *, dwa_origin=None, diagnostic=None, stop_reason=None,
                        repeat_feedback=None, prediction=None, direct_candidate=None):
        """Assign a new transport sequence without renewing the observation or plan."""
        seq = message["seq"] if message is not None else 0
        if message is None:
            packet = build_message(seq=seq, values=[0.] * ACTION_DIM, mode=CONTROL_MODE,
                dof=ACTION_DIM, source=f"mcp__actucore__{self.PREFIX}", stamp_ms=now_ms,
                obs_stamp_ms=now_ms, ttl_ms=ttl_ms, priority=int(self._cfg.get("priority", 50)))
        else:
            packet = dict(message, seq=seq, stamp_ms=now_ms, ttl_ms=ttl_ms)
        before = self._published
        try:
            self._publish_command(packet, dwa_origin=dwa_origin, diagnostic=diagnostic, stop_reason=stop_reason)
        except Exception as error:
            log.warning("navi velocity publish failed: %s", error)
            return False
        return self._published > before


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
        """Serialize a completed plan, checking only cancellation and transport deadlines."""
        from std_msgs.msg import String

        with self._output_lock:
            if self._publisher is None:
                return self._wire_moving
            message = dict(message)
            message.pop("state_evidence", None)
            moving = any(message["values"])
            origin = dwa_origin or self._dwa_for_message(message)
            diagnostic = origin.diagnostic if origin is not None else diagnostic or self._diagnostic_for(message)
            if moving and (not self._running or self._paused or self._output_blocked):
                return self._wire_moving
            now_ms, now_tick = int(time.time()*1000), time.monotonic()
            end = message["stamp_ms"] + message["ttl_ms"]
            end_tick = now_tick + (end-now_ms)/1000
            work = self._scheduled_command
            window = getattr(self, "_plan_windows", {}).get(message["seq"])
            if moving:
                plan_owner = self._plan_owners.get(message["seq"])
                current_owner = (self._output_epoch, id(self._state), self._state.target,
                                 self._acp_action_id, tuple(message["values"]))
                if origin is not None:
                    rejection = self._dwa_publish_rejection(message, origin, now_ms)
                    if rejection is not None:
                        self._veto_dwa(origin, rejection)
                        return self._wire_moving
                if plan_owner is not None and plan_owner != current_owner:
                    self._supersede_message(message)
                    return self._wire_moving
                if diagnostic is not None and (diagnostic.epoch, diagnostic.state_id, diagnostic.target,
                                                diagnostic.action_id) != current_owner[:4]:
                    self._dwa_event(diagnostic, "veto", "superseded")
                    return self._wire_moving
                age = (self._descriptor.get("rate") or {}).get("max_obs_age_ms") or self._config.max_obs_age_ms
                end = min(end, message["obs_stamp_ms"] + age)
                if window is not None:
                    end, end_tick = min(end, window.expires_ms), min(end_tick, window.expires_tick_ms/1000)
                if work is not None and work.stop_reason is None:
                    end, end_tick = min(end, work.expires_ms), min(end_tick, work.expires_at)
                if not message["stamp_ms"] <= now_ms < end or now_tick >= end_tick:
                    if origin is not None:
                        self._veto_dwa(origin, "publish_expired")
                    elif diagnostic is not None:
                        self._dwa_event(diagnostic, "veto", "publish_expired")
                    return self._wire_moving
                message["ttl_ms"] = min(message["ttl_ms"], int(end-message["stamp_ms"]))
            message["seq"] = self._next_wire_seq(message["seq"])
            owner = self._publication_owner()
            with self._output_lock.preparing():
                payload = String()
                payload.data = json.dumps(message, ensure_ascii=False)
            write_ms, write_tick = int(time.time()*1000), time.monotonic()
            if owner != self._publication_owner():
                return self._wire_moving
            if moving and (self._paused or self._output_blocked or not self._running
                           or not message["stamp_ms"] <= write_ms < end or write_tick >= end_tick):
                return self._wire_moving
            try:
                self._publisher.publish(payload)
            except Exception:
                if origin is not None:
                    self._veto_dwa(origin, "publish_error")
                elif diagnostic is not None:
                    self._dwa_event(diagnostic, "veto", "publish_error")
                if not moving:
                    self._scheduled_command = _ScheduledCommand(dict(message), 0, 0., None,
                        dwa_origin=origin, diagnostic=diagnostic, stop_reason=stop_reason or "publish_error")
                raise
            self._last_wire_seq = message["seq"]
            self._wire_seq = max(self._wire_seq, message["seq"])
            self._wire_write_ms = write_ms
            packet_end = message["stamp_ms"] + message["ttl_ms"]
            self._view_route_end = ((packet_end, min(end_tick, write_tick + min(
                self._config.watchdog_ms, packet_end - write_ms) / 1000)) if moving else None)
            route_id = self._wire_route_id
            if moving:
                if origin is None or not origin.acceptance.route_points:
                    route_id = None
                elif self._wire_dwa_origin is None or (
                        self._wire_dwa_origin.acceptance is not origin.acceptance and not origin.acceptance.followed_route):
                    route_id = message["seq"]
            self._wire_route_id = route_id if moving else None
            self._published += 1
            self._wire_moving = moving
            self._wire_twist = tuple(message["values"][i] for i in (0, 1, 5))
            self._wire_work = work if moving else None
            self._wire_plan_window = window if moving else None
            self._wire_dwa_origin = origin if moving else None
            self._wire_diagnostic = diagnostic if moving else None
            self._wire_forward_check = (origin.forward_check if moving and origin is not None else
                                        work.forward_check if moving and work is not None else None)
            self._command_window = ((write_tick, write_tick+self._config.watchdog_ms/1000)
                                    if moving else (0., 0.))
            with self._obs_lock:
                if hasattr(self, "_published_commands"):
                    self._published_commands.record(write_ms, self._wire_twist, write_ms+self._config.watchdog_ms)
            state = self._state
            state.commanded, state.commanded_vx = self._wire_twist, self._wire_twist[0]
            if not moving:
                state.moving_for_s = 0.
            if moving:
                if origin is not None and origin.acceptance.route_points:
                    geometry = origin.forward_check.geometry if origin.forward_check is not None else (
                        self._config.scan_geometry or self._config.local_geometry)
                    policy_mod.install_route_commitment(state, origin.acceptance,
                        (self._wire_session, self._last_wire_seq), geometry)
                    state.committed_route = origin.acceptance
                elif (work is not None and work.forward_check is not None and work.forward_check.camera_passage is None
                      and work.forward_check.straight_handoff is not None):
                    if work.forward_check.straight_handoff is state.committed_route:
                        state.goal_anchor = state.dwa_guidance = None
                    state.committed_route = state.route_commitment = None
            totals = state.dwa_totals
            if origin is not None and moving:
                if self._dwa_last_published != origin.identity:
                    totals["published_decisions"] = totals.get("published_decisions", 0)+1
                    self._dwa_last_published = origin.identity
                totals["published_packets"] = totals.get("published_packets", 0)+1
            if moving and diagnostic is not None:
                self._dwa_event(diagnostic, "published", packet=message, write_ms=write_ms)
            elif not moving and self._config.local_controller == "dwa":
                totals["stop_packets"] = totals.get("stop_packets", 0)+1
                reason = stop_reason or (diagnostic.veto_reason if diagnostic else None) or "policy_stop"
                reasons = totals.setdefault("stop_reasons", {})
                reasons[reason] = reasons.get(reason, 0)+1
                if diagnostic is not None:
                    self._dwa_event(diagnostic, "stopped", reason, packet=message, write_ms=write_ms)
            if log.isEnabledFor(logging.DEBUG):
                track = state.tracker.track
                basis = state.route_commitment
                record = {key: message[key] for key in
                          ("seq", "values", "stamp_ms", "ttl_ms", "obs_stamp_ms", "source", "mode")}
                record.update(session=self._wire_session, write_ms=write_ms, write_monotonic_s=write_tick,
                    reason=None if moving else stop_reason or (diagnostic and diagnostic.veto_reason) or "policy_stop",
                    epoch=self._output_epoch, action_id=diagnostic.action_id if diagnostic else self._acp_action_id,
                    target_generation=(origin.forward_check.motion_guard.generation if origin and origin.forward_check
                                       and origin.forward_check.motion_guard else getattr(track, "generation", None)),
                    route_id=route_id, decision_id=diagnostic.decision_id if diagnostic else None,
                    detour_lineage=basis.lineage if basis else None, logical_route_id=basis.route_id if basis else None)
                with self._output_lock.preparing():
                    log.debug("navi wire write: %s", json.dumps(record))
            return self._wire_moving


    def _publish_stop_if_moving(self):
        if self._scheduled_command is not None and self._scheduled_command.stop_reason is not None:
            return
        if (self._command_timer is not None or self._staged_dwa_command is not None
                or self._wire_dwa_origin is not None):
            self._cancel_scheduled_motion()
            self._state.commanded = self._wire_twist or (0., 0., 0.)
            self._state.commanded_vx = self._state.commanded[0]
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
        now_ms = int(time.time() * 1000)
        with self._output_lock:
            origin = self._wire_dwa_origin
            route_end = self._view_route_end
            active = self._view_route_live(origin, route_end)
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
            age = self._receipt_age(self._depth_ms, self._depth_received_tick_ms, now_ms, int(now * 1000))
            if self._depth_source_ns and self._depth_capture_mapped():
                age = max(age, self._receipt_age(self._depth_source_ns // 10**6, None, now_ms, 0))
            fresh = age < self._config.depth_age_limit_ms
            projection = self._depth_projection
            corridor_input = (dict(map=depth, ground=ground, grid_projection=projection,
                                   surface_evidence=projection.evidence if projection is not None else None)
                              if fresh and depth is not None else None)
            same_image = jpeg is None or (
                self._view_registered_frame and self._view_registered_frame == self._depth_coordinate_frame
                and self._view_image_identity == (self._depth_source_ns, self._depth_coordinate_frame))
            executing = self._registered_view_route(origin) if active and fresh and ground is not None and same_image else None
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
            "executing": executing,
            "route_origin": origin,
            "route_end": route_end,
            "objects": objects,
            "jpeg": jpeg,
            "decision": self._last_decision,
            "track": self._state.tracker.describe(),
            # The scalar, not the Track: that object is mutated in place by the
            # tick and reading it from another thread would tear.
            "bearing": track.bearing_rad if track is not None else None,
            "target": (self._state.target or "").strip().lower(),
            "corridor_input": corridor_input,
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

    def _view_route_live(self, origin, end):
        return bool(origin is not None and origin is self._wire_dwa_origin and self._wire_moving and self._wire_twist
                    and any(self._wire_twist[:2]) and origin.acceptance.route_points and origin.epoch == self._output_epoch
                    and origin.state_id == id(self._state) and origin.action_id == self._acp_action_id
                    and not self._paused and self._running and not self._output_blocked and end is not None
                    and int(time.time()*1000) < end[0] and time.monotonic() < end[1]
                    and self._last_decision is not None and self._last_decision.status not in
                    (policy_mod.IDLE, policy_mod.ARRIVED, policy_mod.FAILED))

    def _registered_view_route(self, origin):
        """Called with the observation lock. Express the published reference in this exposure's grid."""
        check = origin.forward_check
        ns = self._depth_source_ns
        if (not ns or check is None or check.frame_id != self._depth_ms or check.source_id != ns
                or not self._depth_capture_mapped() or not check.input_revision or self._pair_projection_distortion is None
                or any(self._pair_projection_distortion) or ns < self._pose_segment_start_ns):
            return None
        revision = check.input_revision[0]
        evidence = self._depth_projection.evidence if self._depth_projection is not None else None
        if (revision[-3] is not getattr(evidence, "revision", None)
                or (evidence is None and revision[1] != local_path.array_revision(self._depth_ground))
                or revision[-2] != self._pair_source
                or revision[-1] != self._motion_revision):
            return None
        if self._binding.get("body_mount") or self._target_mount_required:
            mount = self._mounts.get(ns)
            if mount is None or not mount[1] or local_path.array_revision(mount[0]) != revision[2]:
                return None
        guard = origin.acceptance.motion_guard
        if guard is None or guard.pose is None:
            return None
        points, geometry = origin.acceptance.route_points, check.geometry
        capture = self._capture_pose_at(ns)
        if capture != revision[3]:
            return None
        if capture is not None:
            if capture.frame != guard.pose.frame:
                return None
            camera = ActiveScan._footprint_origin(capture, geometry)
            forward, left, yaw = guard.pose.relative_to(camera)
            points = tuple(map(tuple, local_path.GridTransform(forward, -left, -yaw).points(points)))
        elif ns != guard.pose.stamp_ns or ns != guard.checked_ms * 10**6:
            return None
        return local_path.Detour(None, points, geometry)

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
                executing = snapshot["executing"]
                if executing is not None and not self._view_route_live(snapshot["route_origin"], snapshot["route_end"]):
                    executing = None
                clearance, coverage = policy_mod._clearance(snapshot["corridor_input"], self._config)
                frame = view_mod.render(
                    depth_m=snapshot["depth_m"],
                    decision=snapshot["decision"],
                    track=snapshot["track"],
                    box=box, measured=measured, box_last_seen=snapshot["box_last_seen"],
                    clearance=clearance, coverage=coverage,
                    rgb_jpeg=snapshot["jpeg"], blend=self._view_blend,
                    ground=snapshot["ground"], executing=executing,
                    config=self._config)
                message = CompressedImage()
                message.format = "jpeg"
                message.data = view_mod.encode(frame)
                if executing is not None and not self._view_route_live(snapshot["route_origin"], snapshot["route_end"]):
                    continue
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
