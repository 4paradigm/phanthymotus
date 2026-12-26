"""Navigate to a visible object or a named place on a localized saved map.

Detections supply visual goals. The saved occupancy grid and current map pose
supply route waypoints for place goals. Both use the same local depth policy,
chassis limits, command publisher and asynchronous action lifecycle.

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

import hashlib
import json
import logging
import math
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field, replace

from ..control_stream import build as build_message
from ..control_stream import negotiate
from . import camera as camera_mod
from . import depth as depth_mod
from . import lidar as lidar_mod
from . import odom as odom_mod
from . import policy as policy_mod
from . import reactive as reactive_mod
from .local_esdf import LocalEsdf
from .map_planner import NavigationMap

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/navi/cmd"
CONTROL_MODE = "twist"
ACTION_DIM = 6
REACTIVE_DEPTH_MAX_TRANSPORT_MS = 1200
_DEPTH_PAIR_HISTORY = 8
# Two possible initial limiter states and two short packets, each delivered or dropped.
_MAX_LIMITER_STATES = 8
_ACP_TIMEOUT_S = 300
_ACP_CALLBACK_TIMEOUT_S = 10
# Minimum remaining observation/packet freshness (ms) required before emitting
# non-zero place-navigation motion, leaving transport margin so downstream
# ControlSink does not silently drop near-expiry packets and trip watchdog.
_PLACE_MIN_FRESHNESS_MS = 50
# Maximum total reverse backoff (m) permitted under static-map-only guard (no LiDAR).
_PLACE_STATIC_REVERSE_MAX_M = 0.20

# The format the downstream port must speak. Only one, unlike the vla card:
# a body twist is the only thing this card knows how to produce.
TOPIC_FORMAT = "control/velocity"
HEAD_TOPIC_FORMAT = "control/head_velocity"

# How often the descriptor is echoed back into the stream. See next_command.
_DESCRIPTOR_EVERY = 50

# A direct hardware depth topic is allowed to come up after Navi.  Do not wait
# in ``start`` (that would turn an upstream loading delay into a canvas-wide
# timeout), but do not leave an untyped input retrying forever either.
_DEPTH_TYPE_WAIT_S = 5.0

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
                                    "slow_distance_m",
                                    "vx_max", "vy_max", "wz_max",
                                    "search_rate", "use_lateral"))
# Older saved canvases still send these keys on start. Nominal gains and gain
# scheduling modes belong to startup YAML, not runtime operator controls;
# arrival tolerance belongs to one navigate_to action.
_IGNORED_LEGACY_FIELDS = frozenset(("k_yaw", "k_fwd", "adaptive_k_yaw",
                                    "adaptive_k_fwd", "response_yaw_gain",
                                    "stop_tolerance_m", "align_full_stop"))


def _new_callback_group(node):
    """Allocate an isolated ROS2 callback group on real rclpy nodes."""
    if not hasattr(node, "default_callback_group"):
        return None
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    return MutuallyExclusiveCallbackGroup()


def _cb_kwargs(group):
    return {"callback_group": group} if group is not None else {}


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

    Latest-value inputs use depth 2. Capture mounts carry distinct frame stamps.
    """
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                           ReliabilityPolicy)

    return QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                      history=HistoryPolicy.KEEP_LAST,
                      depth=depth,
                      durability=DurabilityPolicy.VOLATILE)


@dataclass
class PlaceRoute:
    grid: NavigationMap
    path: list
    index: int = 1  # path[0] is the pose planning started from
    recovery: str = ""  # reconnect to the route after pose loss, or wait for a replacement plan
    goal_yaw: float | None = None
    align_s: float = 0.
    turn_sign: int = 0
    replan_failures: int = 0
    escape_target: tuple[float, float] | None = None
    escape_s: float = 0.
    near_goal_best_m: float | None = None
    near_goal_stall_s: float = 0.
    last_goal_dist_m: float | None = None
    last_yaw_err_rad: float | None = None
    goal_position_locked: bool = False
    final_approach_min_m: float | None = None
    escape_turn_sign: int = 0
    mppi_hold_s: float = 0.0
    blocked_zones: list = field(default_factory=list)
    route_block_s: float = 0.0
    route_block_anchor: tuple[float, float] | None = None
    blocked_replans: int = 0
    replanning: bool = False
    local_esdf: LocalEsdf = field(default_factory=LocalEsdf)


def _translates(descriptor: dict) -> bool:
    """Whether a twist action space has a non-zero vx or vy limit."""
    limits = descriptor.get("limits") or {}
    return any(abs(float(bound[i] or 0.0)) > 1e-6
               for bound in (limits.get("upper") or [], limits.get("lower") or [])
               for i in (0, 1) if i < len(bound))


class NaviPlugin:
    PREFIX = "navi"          # no underscore — dispatch routes on partition("_")

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._topic = self._cfg.get("topic") or DEFAULT_TOPIC
        # A second, human-only port. Derived from the command topic so a card
        # given a custom one keeps the pair together.
        self._view_topic = str(self._cfg.get("view_topic") or
                               (self._topic.rsplit("/", 1)[0] + "/view"))
        self._head_topic = str(self._cfg.get("head_topic") or
                               (self._topic.rsplit("/", 1)[0] + "/head_cmd"))
        self._view_hz = float(self._cfg.get("view_hz", 5.0))
        # How much of the depth colour is mixed over the camera frame, 0..1.
        self._view_blend = max(0.0, min(1.0, float(
            self._cfg.get("view_blend", 1.0))))

        # Guards bookkeeping only — never a node start/stop, or a stop would
        # queue behind the start it is meant to cancel. Same rule as every
        # other plugin here that holds per-instance state.
        self._lock = threading.RLock()
        self._descriptor: dict = {}
        self._head_descriptor: dict = {}
        self._node = None
        self._publisher = None
        self._head_publisher = None
        self._timer = None
        self._running = False
        self._starting = False
        self._stopping = False
        self._start_cancelled = False
        self._paused = False
        self._rate_hz = 10.0
        self._ttl_ms = 300
        self._head_ttl_ms = 300
        self._seq = 0
        self._head_seq = 0
        self._published = 0
        self._head_published = 0
        self._publish_failures = 0
        self._head_publish_failures = 0
        self._published_twist = (0., 0., 0.)
        self._limited_twists = ()
        self._uncertain_step = False
        self._published_until_s = 0.
        self._last_error = ""
        self._last_decision = None
        self._last_head_decision = None
        self._last_head_message = None
        self._last_tick = 0.0

        self._config = policy_mod.Config(**{
            k: v for k, v in self._cfg.items()
            if (k in policy_mod.Config.__dataclass_fields__
                and k != "stop_tolerance_m")
        })
        self._state = policy_mod.State()

        # Observations. A separate lock from `_lock`: these are written by ROS
        # executor threads and read by the timer thread, and sharing would put
        # a publish behind the decode of a depth frame.
        self._obs_lock = threading.RLock()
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
        from collections import deque
        self._recent = deque(maxlen=int(self._cfg.get("stable_frames", 10)))
        self._depth_map = None
        self._depth_raw = None
        self._view_depth_map = None
        self._depth_bands = {}
        self._depth_pending = None
        self._depth_decode_event = threading.Event()
        self._depth_decode_stop = threading.Event()
        self._depth_decode_thread = None
        self._depth_ms = 0
        self._depth_source_ms = None
        self._depth_header_host_time = False
        self._depth_mount_required = False
        self._depth_source_ns = None
        self._depth_capture_ms = None
        self._depth_frame_id = None
        self._depth_vendor = {}
        self._depth_mounts = {}
        self._latest_mount = None
        self._latest_mount_ms = 0
        self._latest_mount_recv_ms = 0
        self._static_depth_mount = None
        self._depth_mount_validated: bool | None = None
        self._depth_frames = {}
        self._paired_depth = None
        self._motion_samples = deque(maxlen=256)
        self._odom = None
        self._odom_ms = 0
        self._lidar_points = None
        self._lidar_ms = 0
        self._lidar_meta = {}
        self._lidar_scan_interface = {}
        self._odom_interface = {}
        self._odom_max_age_ms = int(self._config.max_obs_age_ms)
        self._binding = {}
        self._navigation_map = None
        self._map_pose = None
        self._map_pose_stamp_ms = 0
        self._min_map_match_ms = 0
        self._map_pose_received_ms = 0
        self._place_route = None

        self._acp_action_id = ""
        self._limit_notes: list = []
        self._head_limit_notes: list = []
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
                                "description": "期望停在目标前的距离，按相机到目标"
                                               "计算；到达距离阈值为此值加停止容差"},
        }
        stop_tolerance_spec = {
            "type": "number", "minimum": 0,
            "default": policy_mod.Config.__dataclass_fields__["stop_tolerance_m"].default,
            "title": "本次停止距离容差 stop_tolerance_m（m）",
            "description": "仅覆盖本次 navigate_to；不写入卡片配置。"
                           "未填时每次恢复 0.05m，用于容纳相机测距误差。"
                           "距离不大于停止距离加该容差时满足距离条件，"
                           "仍需有效观测及原有对正条件。",
        }
        for key, spec in tuning_properties.items():
            spec["default"] = self._cfg.get(
                key, policy_mod.Config.__dataclass_fields__[key].default)
        return [{
            "name": "navi",
            "type": "processor",
            "multiInstance": False,
            "description": ("导航：可以按已保存的地图标记前往地点，也可以朝视觉目标走过去。目标不在视野里时会**自行"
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
                                        "navigate_to", "navigate_to_place", "rotate_to", "stop_navigation",
                                        "pause", "resume", "info", "config"]},
                    "tag_name": {"type": "string", "description": "所选地图中的地点标记全名"},
                    "target": {"type": "string",
                               "description": "目标物体名称。用 list_visible_objects "
                                              "返回的 key（如 chair#azure）最准；"
                                              "也接受纯名字，但同名多个时挑哪一个不保证"},
                    "continuous": {"type": "boolean", "default": True,
                                   "description": "rotate_to 模式：true 持续跟随目标旋转直到 "
                                                  "stop_navigation；false 对准一次即完成回调"},
                    "search": {"type": "boolean",
                               "description": "rotate_to 丢失目标时是否原地旋转搜索。"
                                              "接 head_servo 时自动左右往复扫视"},
                    "actuator": {"type": "string",
                                 "enum": ["auto", "head", "base"],
                                 "default": "auto",
                                 "description": "rotate_to 执行器选择（同时接 loco_servo 与 head_servo 时生效）："
                                                "auto=底盘水平对准+头部上下俯仰；"
                                                "head=仅转头跟随（底盘静止）；"
                                                "base=仅转底盘（头部回正）。"},
                    **{key: dict(spec) for key, spec in tuning_properties.items()},
                    "stop_tolerance_m": dict(stop_tolerance_spec),
                    # Handed over by agent-core from the card wired downstream.
                    # Not operator-editable: it is a reading of another card,
                    # and a hand-typed copy is a copy that goes stale.
                    "control_interface": {"type": "object"},
                    "control_interfaces": {"type": "object"},
                    "scan_info": {"type": "object"},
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
                    "navigate_to_place": {
                        "params": ["tag_name"], "required": ["tag_name"],
                        "description": "前往当前所选地图的标记地点。需要地图、有效定位和新鲜深度图；"
                                       "返回 action_id，到达或失败时回调。",
                    },
                    "rotate_to": {
                        "params": ["target", "continuous", "search", "actuator"],
                        "required": ["target"],
                        "description":
                            "仅旋转对准或持续跟随视觉目标（不前进也不横移）。"
                            "单接 loco_servo 时输出 wz 控制机器人底盘旋转；"
                            "单接 head_servo 时输出 wy + wz 控制头部上下和左右旋转跟随；"
                            "同时接 loco_servo 与 head_servo 时可通过 actuator 选择 "
                            "auto（底盘水平+头部俯仰）/ head（仅转头，底盘不动）/ base（仅转底盘）。"
                            "默认 continuous=true 持续跟随直到调用 stop_navigation；"
                            "设为 continuous=false 时对准后即完成并回调。",
                    },
                    "stop_navigation": {"params": [],
                                        "description": "停止导航或旋转跟随，放弃当前目标"},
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
                "x-completion": {"actions": ["navigate_to", "navigate_to_place", "rotate_to"], "timeout": _ACP_TIMEOUT_S},
                "x-hooks": {"on_interrupt_all": {"action": "stop_navigation"},
                            "on_interrupt_motion": {"action": "stop_navigation"}},
                "x-input-bindings": True,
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
                    "obstacle_stop_m": {"type": "number",
                                        "default": self._cfg.get("obstacle_stop_m", 0.6),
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
                           "desc": "motus.control/1 twist 底盘主控速度流（接 loco_servo）"},
                          {"topic": self._view_topic, "format": "image/jpeg",
                           "desc": "这张卡片看到的与决定的：深度图、走廊、目标框与"
                                   "距离、三个轴的指令。只给人看"},
                          {"topic": self._head_topic, "format": HEAD_TOPIC_FORMAT,
                           "desc": "头部协调角速度流（可选，接 head_servo，与 loco_servo 联动实现先转头找目标及避障中安全盯目标；也可单独接线做纯转头 rotate_to）"}],
            "topic_in": [
                {"format": "data/json",
                 "desc": "VOP 检测结果（视觉目标导航必需），可同时接入 visual_depth 的深度摘要"},
                {"format": "image/jpeg",
                 "desc": "原始相机画面（可选）—— 只用于 view 叠加图：深度按"
                         "「机器人是否在对这里做反应」做透明度，压在真实画面上，"
                         "于是一眼能同时看到它看见了什么和它在反应什么"},
                {"format": "image/depth-zlib",
                 "desc": "zlib 压缩深度图 640x480 uint16 mm（与深度摘要二选一，两路都接时优先深度图）"},
                {"format": "state/odom",
                 "desc": "motus.odom/1（可选，接上才有卡死检测）"},
                {"format": "sensor/pointcloud",
                 "desc": "激光雷达点云（可选，接 laser_scan 的 sensor/pointcloud 输出；提供水平 360° 避障并解锁大角度转头盯目标）"},
                {"format": "data/navigation-map",
                 "desc": "地点导航所用的占据栅格地图、标点与实时地图定位（来自 pointcloud_slam）"},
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
        if action == "navigate_to_place":
            return self._navigate_to_place(args)
        if action == "rotate_to":
            return self._rotate_to(args)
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
            if self._stopping:
                return self._error("stop in progress")
            if self._running or self._starting:
                return self._error("already running")
            self._starting = True
            self._start_cancelled = False
        try:
            result = self._start_impl(args)
            with self._lock:
                if not self._start_cancelled:
                    self._starting = False
                    return result
            self._unwind()
        except BaseException:
            with self._lock:
                self._starting = False
            raise
        with self._lock:
            self._starting = False
        return {"state": "idle", "message": "启动已取消"}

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
        per_port = args.get("control_interfaces") or {}
        head_descriptor = {}
        if isinstance(per_port, dict) and per_port:
            descriptor = per_port.get("0") if isinstance(per_port.get("0"), dict) else {}
            if "2" in per_port and isinstance(per_port["2"], dict):
                head_descriptor = per_port["2"]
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

        if head_descriptor:
            head_problems = negotiate.check(capabilities, head_descriptor, label="头部协调策略")
            if head_problems:
                return self._error("头部协调输出与下游动作空间不匹配："
                                   + "；".join(head_problems))
            if head_descriptor.get("mode") != CONTROL_MODE:
                return self._error(
                    f"头部协调下游 mode 是 {head_descriptor.get('mode')!r}，只接受 {CONTROL_MODE!r}")
            # The canvas already keeps loco_servo off port 2 by format
            # (`control/head_velocity`); this guards descriptors that reach
            # start some other way, by what the action space can do.
            if _translates(head_descriptor):
                return self._error(
                    "head_cmd（port 2）只能接头部/云台旋转执行器，"
                    "检测到下游含底盘平动自由度（vx/vy），请改接到 cmd（port 0）")
            if descriptor:
                if not _translates(descriptor):
                    return self._error(
                        "同时连接 cmd（port 0）与 head_cmd（port 2）时，"
                        "cmd 必须接底盘执行器（含 vx/vy 平动自由度），请检查是否接反")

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
        self._config = policy_mod.Config(**{
            k: v for k, v in self._cfg.items()
            if (k in policy_mod.Config.__dataclass_fields__
                and k != "stop_tolerance_m")
        })
        self._limit_notes = policy_mod.adopt_limits(self._config, descriptor)
        self._head_limit_notes = policy_mod.adopt_head_limits(self._config, head_descriptor)
        self._response_notes = policy_mod.adopt_response(self._config, descriptor)

        rate = negotiate.effective_rate(capabilities, descriptor,
                                        self._cfg.get("rate_hz"))
        if head_descriptor:
            rate = min(rate, negotiate.effective_rate(capabilities, head_descriptor, rate))

        inputs = list(args.get("input_topics") or [])
        single = args.get("input_topic")
        if single and single not in inputs:
            inputs.insert(0, single)

        with self._lock:
            if self._running:
                return self._error("already running")
            self._descriptor = descriptor
            self._head_descriptor = head_descriptor
            self._rate_hz = rate
            self._ttl_ms = negotiate.ttl_ms(rate, descriptor)
            self._head_ttl_ms = (negotiate.ttl_ms(rate, head_descriptor)
                                 if head_descriptor else self._ttl_ms)
            self._seq = 0
            self._head_seq = 0
            self._published = 0
            self._head_published = 0
            self._publish_failures = 0
            self._head_publish_failures = 0
            self._last_decision = None
            self._last_head_decision = None
            self._last_head_message = None
            self._published_twist = (0., 0., 0.)
            self._limited_twists = ()
            self._uncertain_step = False
            self._published_until_s = 0.
            self._last_tick = 0.
            self._paused = False
            self._last_error = ""
            self._state = policy_mod.State()
            self._navigation_map = self._map_pose = self._place_route = None
            self._cached_nav_map = None
            self._map_pose_stamp_ms = self._map_pose_received_ms = self._min_map_match_ms = 0
            self._acp_action_id = ""

        with self._obs_lock:
            self._image_jpeg = None
            self._image_ms = 0
            self._objects = self._odom = self._depth_map = self._depth_raw = self._view_depth_map = None
            self._objects_ms = self._odom_ms = self._depth_ms = 0
            self._lidar_points = None
            self._lidar_ms = 0
            self._lidar_meta = {}
            self._lidar_scan_interface = {}
            self._latest_mount = None
            self._latest_mount_ms = 0
            self._latest_mount_recv_ms = 0
            self._depth_bands = {}
            self._recent.clear()
        try:
            self._open_publisher()
            binding, problem = self._bind_inputs(
                self._node, inputs, args.get("camera_info"),
                args.get("input_bindings"), args.get("scan_info"),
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
        watchdog = (descriptor.get("rate") or {}).get("watchdog_ms")
        if type(watchdog) in (int, float) and math.isfinite(watchdog) and watchdog > 0.:
            self._config.reactive_hold_s = (self._ttl_ms + watchdog + 50.) / 1000.
        else:
            self._config.reactive_hold_s = max(self._config.reactive_hold_s, self._ttl_ms / 1000.)
        length = (descriptor.get("footprint") or {}).get("half_length")
        if type(length) in (int, float) and math.isfinite(length) and length > 0.:
            self._config.reactive_rear_m = 2. * length
        camera_problem = self._adopt_camera(args.get("camera_info"), binding)
        if camera_problem:
            self._unwind()
            return self._error(camera_problem)

        source = camera_mod.for_topic(args.get("input_bindings"), binding.get("depth_map"))
        self._config.reactive_unregistered_depth = (
            source.get("registration_to_color") == "unknown"
            or self._depth_vendor.get("registration_to_color") == "unknown")
        self._binding = binding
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
        with self._lock:
            self._running = True
        self._activate_node()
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
        from .camera import camera_id, for_topic, horizontal_intrinsics

        depth_topic = binding.get("depth_map") or binding.get("depth_summary")
        depth_decl = for_topic(declarations, depth_topic) if depth_topic else {}
        objects_decl = for_topic(declarations, binding.get("objects"))
        # Rotation-only cards (e.g. head_servo) may run without depth; fall back
        # to the RGB camera declaration carried on VOP's objects topic.
        fov_decl = depth_decl if depth_topic else objects_decl
        self._camera_notes = policy_mod._adopt_camera(self._config, fov_decl)
        self._config.reactive_intrinsics = horizontal_intrinsics(depth_decl)
        vendor = depth_decl.get("vendor")
        vendor = vendor if isinstance(vendor, dict) else {}
        self._depth_vendor = vendor
        self._config.reactive_vertical_intrinsics = camera_mod.vertical_intrinsics(depth_decl)
        clock = vendor.get("clock_reference")
        self._depth_header_host_time = (
            (isinstance(clock, dict) and clock.get("timestamp_basis") == "host_realtime")
            or vendor.get("timestamp_source") == "driver_receive"
        )
        with self._obs_lock:
            self._depth_mount_required = bool(binding.get("depth_map") and (
                camera_mod.mount_topic(vendor) or vendor.get("body_mount_required") is True))
            self._motion_samples.clear()
            self._depth_source_ms = self._depth_source_ns = self._depth_capture_ms = None
            self._depth_frame_id = None
            self._depth_mounts.clear()
            self._latest_mount = None
            self._latest_mount_ms = 0
            self._latest_mount_recv_ms = 0
            self._static_depth_mount = None
            self._depth_mount_validated = None
            self._depth_frames.clear()
            self._paired_depth = None
            declared_mount = vendor.get("body_mount")
            if isinstance(declared_mount, dict) and declared_mount.get("mode") == "static" and "matrix" in declared_mount:
                static_sample = dict(declared_mount)
                static_sample.setdefault("status", "available")
                parsed = camera_mod.capture_mount(vendor, static_sample)
                if parsed is not None:
                    _, self._static_depth_mount, self._depth_mount_validated = parsed

        self._objects_frame = (objects_decl.get("width") or 0,
                               objects_decl.get("height") or 0)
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
        self._resolve_depth()
        with self._obs_lock:
            frames = list(self._recent)
            depth = ({"map": self._depth_map, "bands": dict(self._depth_bands)}
                     if self._depth_ms else None)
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

        # Same bar as the tracker's: something that would be *chased* after
        # `confirm_hits` of `confirm_window` frames should be *listed* on the
        # same evidence. The two used to disagree by an order of magnitude —
        # ten frames to appear in this list, one frame to start driving a
        # chassis — and the list was the strict one.
        need = self._stability_bar(len(frames))
        items = policy_mod.stable_objects(frames, min_frames=need,
                                          config=self._config)
        out = []
        for item in items:
            distance = policy_mod.target_distance(item["object"], depth,
                                                  self._config)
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
            if self._binding and not self._binding.get("objects"):
                return self._error("视觉目标导航需要 VOP 检测结果")
            if self._head_descriptor and not self._descriptor:
                return self._error("仅连接头部执行器，无法执行 navigate_to；请改用 rotate_to")
            if self._config.vx_max <= 0 and self._config.vy_max <= 0:
                return self._error(
                    "下游执行器没有平移自由度（vx/vy 均为 0），无法执行 navigate_to；"
                    "请改用 rotate_to")
            if self._binding and not (
                    self._binding.get("depth_map")
                    or self._binding.get("depth_summary")):
                return self._error(
                    "navigate_to 需要深度输入（深度图或深度摘要）；"
                    "若只需旋转跟随目标，请改用 rotate_to")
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
            pending = self._state.pending_stop if not self._state.target else None
            if self._place_route is not None:
                pending = self._brake_place("切换至视觉目标")
                self._cancel_acp("切换至视觉目标")
                self._place_route = None
            self._state = policy_mod.State(target=target, pending_stop=pending)
            self._last_tick = time.time()
            self._paused = False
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

    def _navigate_to_place(self, args):
        name = args.get("tag_name")
        if not isinstance(name, str) or not name.strip():
            return self._error("navigate_to_place 需要 tag_name")
        name = name.strip()
        with self._lock:
            if not self._running or self._starting:
                return self._error("请先在画布上启动导航卡片")
            snapshot = self._navigation_map
            if not snapshot:
                return self._error("等待所选地图")
            try:
                x, y, yaw = self._localized_xyyaw(snapshot, int(time.time() * 1000))
            except ValueError as error:
                return self._error(str(error))
            _, depth, _ = self.observation()
            if depth is None or depth.get("map") is None:
                return self._error("地点导航需要新鲜的完整深度图")
            previous_state, paused = self._state, self._paused
            half_length = (self._config.reactive_rear_m or 2. * self._config.half_width_m) / 2.
            half_width = self._config.half_width_m
            rect_radius = math.hypot(half_length, half_width)
            turn_radius = self._config.turn_radius_m
            # Only use the rounded disk-only envelope when no explicit chassis
            # length (`half_length`/`front`/`rear`) was declared; otherwise keep
            # the full rectangular swept-rear-corner check intact.
            if (self._config.reactive_rear_m is None
                    and turn_radius is not None
                    and half_width <= turn_radius < rect_radius):
                radius = turn_radius + .10 * half_width
                nav_half_length, nav_half_width = None, None
            else:
                radius = rect_radius + .10 * half_width
                nav_half_length, nav_half_width = half_length, half_width
            tracking_margin = self._config.clearance_margin_m
            cached = getattr(self, "_cached_nav_map", None)
        # Inflate and search outside the control lock. Cancellation and the
        # current action's command/stop timer remain responsive during A*.
        escape_target = None
        built_new_grid = False
        try:
            origin_d = snapshot.get("origin") if isinstance(snapshot.get("origin"), dict) else {}
            raw_cells = snapshot.get("cells")
            cells_digest = (
                hashlib.blake2b(raw_cells.encode("ascii"), digest_size=16).digest()
                if isinstance(raw_cells, str) else None
            )
            cache_key = (
                snapshot.get("map_id"), snapshot.get("revision"), snapshot.get("segment_id"),
                snapshot.get("frame_id"), snapshot.get("width"), snapshot.get("height"),
                snapshot.get("resolution_m"), origin_d.get("x"), origin_d.get("y"), origin_d.get("yaw"),
                cells_digest, radius, tracking_margin, nav_half_length, nav_half_width,
                json.dumps(snapshot.get("places"), sort_keys=True, ensure_ascii=False),
            )
            if cached is not None and cached[0] == cache_key:
                grid = cached[1]
            else:
                grid = NavigationMap(snapshot, radius, tracking_margin_m=tracking_margin,
                                     half_length_m=nav_half_length, half_width_m=nav_half_width)
                built_new_grid = True
            if name not in grid.places:
                available = ", ".join(repr(k) for k in sorted(grid.places))
                suffix = f"；当前可用地点：{available}" if available else "；当前地图暂无地点标记"
                raise ValueError(f"当前地图没有地点标记 {name!r}{suffix}")
            goal = grid.places[name]
            path, used_soft = grid.plan_reference((x, y), (goal["x"], goal["y"]), start_yaw=yaw)
            if used_soft:
                log.info("navi: using soft-guided reference trajectory to %r from (%.2f, %.2f) "
                         "under live sensor guard (%d waypoints)",
                         name, x, y, len(path))
        except ValueError as error:
            return self._error(str(error))
        with self._lock:
            if (not self._running or self._state is not previous_state or self._paused != paused
                    or self._navigation_map is not snapshot):
                return self._error("规划期间地图或导航动作已改变")
            if built_new_grid:
                self._cached_nav_map = (cache_key, grid)
            try:
                current = self._localized_xyyaw(snapshot, int(time.time() * 1000))
            except ValueError as error:
                return self._error(str(error))
            pending = self._state.pending_stop
            if self._acp_action_id:
                pending = self._brake_place("切换至地图地点")
                self._cancel_acp("切换至地图地点")
            self._state = policy_mod.State(target=name, pending_stop=pending)
            raw_yaw = goal.get("yaw")
            goal_yaw = float(raw_yaw) if type(raw_yaw) in (int, float) and math.isfinite(raw_yaw) else None
            self._place_route = PlaceRoute(
                grid, path, recovery="reconnect" if current != (x, y, yaw) else "",
                goal_yaw=goal_yaw, escape_target=escape_target,
            )
            self._last_decision = None
            self._last_tick = time.time()
            self._paused = False
            self._acp_action_id = f"navi_{uuid.uuid4().hex[:12]}"
            return {"state": "running", "action_id": self._acp_action_id,
                    "tag_name": name, "map_id": grid.map_id, "revision": grid.revision}

    def _map_pose_age_limits(self, *, monotonic_ages: bool = False):
        # Monotonic mode: pose_age <= 1500 ms ensures fresh live odometry propagation;
        # match_age <= 60000 ms aligns with Perception's _MAX_MATCH_BRIDGE_S (60 s) so
        # 180-deg U-turns and reverse-facing corridor segments bridge continuously on
        # odometry until the next RTAB-Map loop/proximity match.
        # Wall-clock fallback: 5000 ms pose budget absorbs cross-container clock skew.
        obs_ms = int(self._config.max_obs_age_ms)
        if monotonic_ages:
            return max(1500, obs_ms), max(60000, obs_ms)
        return max(5000, obs_ms), max(60000, obs_ms)

    def _localized_xyyaw(self, snapshot, now_ms):
        pose = self._map_pose
        if not snapshot or not pose or pose.get("status") != "localized":
            raise ValueError("等待有效地图定位")
        if (pose.get("schema") != "motus.map_pose/1" or type(pose.get("revision")) is not int
                or any(pose.get(k) != snapshot.get(k)
                       for k in ("map_id", "revision", "frame_id", "segment_id"))):
            raise ValueError("定位与当前地图版本或坐标系不一致")
        stamp = pose.get("stamp_ms")
        match = pose.get("last_match_stamp_ms")
        if (type(stamp) is not int or type(match) is not int or not 0 < match <= stamp
                or not self._map_pose_received_ms <= now_ms):
            raise ValueError("地图定位时间无效或已过期")
        recv_elapsed = now_ms - self._map_pose_received_ms
        pose_age = pose.get("pose_age_ms")
        match_age = pose.get("match_age_ms")
        if type(pose_age) is int and type(match_age) is int and pose_age >= 0 and match_age >= 0:
            pose_max_age_ms, match_max_age_ms = self._map_pose_age_limits(monotonic_ages=True)
            if (recv_elapsed > pose_max_age_ms
                    or pose_age + recv_elapsed > pose_max_age_ms
                    or match_age + recv_elapsed > match_max_age_ms):
                raise ValueError("地图定位时间无效或已过期")
        else:
            pose_max_age_ms, match_max_age_ms = self._map_pose_age_limits(monotonic_ages=False)
            if (recv_elapsed > self._config.max_obs_age_ms
                    or stamp > self._map_pose_received_ms + 100
                    or now_ms - stamp > pose_max_age_ms
                    or now_ms - match > match_max_age_ms):
                raise ValueError("地图定位时间无效或已过期")
        xyz = tuple(pose.get(k) for k in ("x", "y", "yaw"))
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in xyz):
            raise ValueError("地图定位坐标无效")
        return xyz

    def _on_map_input(self, role, message, node):
        try:
            data = json.loads(message.data)
        except (TypeError, ValueError):
            data = None
        if not isinstance(data, dict):
            data = None
        with self._lock:
            if node is not self._node:
                return
            schema = data.get("schema") if isinstance(data, dict) else None
            if schema == "motus.map_pose/1" or (schema is None and role == "map_pose"):
                now_ms = int(time.time() * 1000)
                stamp = data.get("stamp_ms") if data else None
                identity = ("map_id", "revision", "segment_id", "frame_id")
                matching = (data and self._navigation_map and data.get("schema") == "motus.map_pose/1"
                            and type(data.get("revision")) is int
                            and all(data.get(k) == self._navigation_map.get(k) for k in identity))
                if matching and data.get("status") in ("lost", "searching"):
                    # A rejected scan can follow newer extrapolated odometry.
                    # Order its veto against verified scans, independently of odometry.
                    if type(stamp) is int and 0 < stamp <= now_ms:
                        if stamp < self._min_map_match_ms:
                            return
                        self._min_map_match_ms = stamp + 1
                    else:
                        self._min_map_match_ms = max(now_ms, self._map_pose_stamp_ms + 1,
                                                     self._min_map_match_ms)
                elif matching and data.get("status") == "localized" and type(stamp) is int:
                    match = data.get("last_match_stamp_ms")
                    if (stamp < self._map_pose_stamp_ms
                            or type(match) is int and match < self._min_map_match_ms):
                        return
                self._map_pose = data
                self._map_pose_received_ms = now_ms
                status_val = data.get("status") if isinstance(data, dict) else None
                if status_val == "localized":
                    self._reloc_lost_since = None
                elif status_val in ("searching", "lost"):
                    if getattr(self, "_reloc_lost_since", None) is None:
                        self._reloc_lost_since = time.monotonic()
                try:
                    self._localized_xyyaw(self._navigation_map, now_ms)
                except ValueError as error:
                    self._place_lost()
                    if self._place_route and any(self._published_twist):
                        self._brake_place(str(error))
                else:
                    self._map_pose_stamp_ms = stamp
                    self._min_map_match_ms = data["last_match_stamp_ms"]
                return
            previous = self._navigation_map
            if data and (data.get("schema") != "motus.navigation_map/1" or data.get("available") is False):
                data = None
            if data == previous:
                return
            self._navigation_map = data
            if not previous or not data or any(previous.get(k) != data.get(k)
                                                for k in ("map_id", "revision", "frame_id", "segment_id")):
                self._map_pose = None
                self._map_pose_stamp_ms = self._min_map_match_ms = 0
            if self._place_route and not self._state.arrived:
                # Place edits can update the retained snapshot without changing
                # the SLAM revision. Only edits to this destination affect it.
                fields = ("map_id", "revision", "segment_id", "frame_id", "cells",
                          "width", "height", "origin", "resolution_m")
                goal = self._place_route.grid.places[self._state.target]
                places = data.get("places") if data else None
                if (not previous or not data or any(previous.get(k) != data.get(k) for k in fields)
                        or not isinstance(places, list)
                        or [p for p in places if isinstance(p, dict) and p.get("name") == self._state.target] != [goal]):
                    self._state.failed_reason = "所选地图、版本或目标标记已改变"
                    if any(self._published_twist):
                        self._brake_place(self._state.failed_reason)

    def _place_lost(self):
        route = self._place_route
        if route and not route.recovery:
            route.recovery = "reconnect"
        if route:
            route.near_goal_best_m = None
            route.near_goal_stall_s = 0.

    def _replan_place(self, route, pose):
        escape_target = None
        reason = None
        zones = tuple(route.blocked_zones)
        try:
            path, used_soft = route.grid.plan_reference(
                pose[:2], route.path[-1], start_yaw=pose[2], blocked_zones=zones,
            )
            if used_soft:
                log.info("navi: replan using soft-guided reference trajectory from (%.2f, %.2f) (%d waypoints)",
                         pose[0], pose[1], len(path))
        except ValueError as error:
            path, reason = None, str(error)
        with self._lock:
            route.replanning = False
            if self._place_route is not route or self._state.failed_reason:
                return
            try:
                current = self._localized_xyyaw(self._navigation_map, int(time.time() * 1000))
            except ValueError:
                route.recovery = "reconnect"
                return
            same_spot = (math.hypot(current[0] - pose[0], current[1] - pose[1]) < .05
                         and abs(math.remainder(current[2] - pose[2], 2. * math.pi)) < math.radians(5))
            route.recovery = "" if (path is not None and escape_target is None) else ("reconnect" if not same_spot else "")
            if path is not None:
                prev_escape = route.escape_target
                route.path, route.index, route.replan_failures = path, 1, 0
                route.escape_target = escape_target
                route.near_goal_best_m = None
                route.near_goal_stall_s = 0.
                route.goal_position_locked = False
                route.final_approach_min_m = None
                route.escape_turn_sign = 0
                route.mppi_hold_s = 0.0
                route.route_block_s = 0.0
                route.route_block_anchor = None
                if not zones or not route.grid.path_enters_blocked_zones(path, zones):
                    self._state.blocked_for_s = 0.0
                    self._state.idle_for_s = 0.0
                    self._state.reverse_stuck_s = 0.0
                    self._state.reverse_escape_m = 0.0
                    self._state.reverse_escaping = False
                    self._state.reverse_cooldown_s = 0.0
                else:
                    log.info(
                        "navi: replan found no alternate corridor bypassing %d blocked zone(s); "
                        "retaining blocked timer",
                        len(zones),
                    )
                if escape_target is None or escape_target != prev_escape:
                    route.escape_s = 0.
                if escape_target is not None:
                    log.info(
                        "navi: replan (%.2f, %.2f) outside static free space; "
                        "escaping %.2f m to clear entry (%.2f, %.2f) under live depth guard",
                        pose[0], pose[1],
                        math.hypot(escape_target[0] - pose[0], escape_target[1] - pose[1]),
                        escape_target[0], escape_target[1],
                    )
            else:
                route.replan_failures += 1
                if same_spot or route.replan_failures >= 3:
                    self._state.failed_reason = reason

    def _step_origins(self, now):
        """Return every driver limiter baseline still reachable at `now`.

        Invariant: includes every prior post-limiter twist the downstream driver
        could still hold after a dropped/short-delivered packet, plus `(0, 0, 0)`
        once a watchdog timeout could have reset the sink to rest.
        """
        rest = (0., 0., 0.)
        if not self._limited_twists:
            # A fresh sink can accept the first tuple directly, or have been
            # explicitly initialized to zero by the chassis driver.
            return (None, rest)
        watchdog = (self._descriptor.get("rate") or {}).get("watchdog_ms")
        since_send = int(now * 1000) - (round(self._published_until_s * 1000) - self._ttl_ms)
        if type(watchdog) in (int, float) and 0. < watchdog <= since_send:
            # Receipt may lag publication by up to the packet TTL. Once even
            # the latest admissible receipt expired, a watchdog-rebased sink
            # starts at rest; a sink that retains its baseline follows [0].
            retained = self._limited_twists
            if since_send >= watchdog + self._ttl_ms and not self._uncertain_step:
                retained = retained[:1]
            return (*retained, rest)
        return self._limited_twists

    def _limited_step(self, twist, previous):
        limits = self._descriptor.get("limits") or {}
        steps = limits.get("max_delta_per_step")
        if previous is None or not isinstance(steps, (list, tuple)) or len(steps) != ACTION_DIM:
            return twist
        result = []
        for axis, want, prior in zip((0, 1, 5), twist, previous):
            step = steps[axis]
            if ((want == 0. and limits.get("zero_immediate") is True)
                    or type(step) not in (int, float) or not math.isfinite(step) or step <= 0.):
                result.append(want)
            else:
                result.append(max(prior-step, min(prior+step, want)))
        return tuple(result)

    def _next_limiter_steps(self, twist, now, short_delivery):
        """Advance the reachable driver limiter states after publishing `twist`.

        Invariant: preserves every twist the sink could hold whether the packet
        was applied or dropped; if branching exceeds `_MAX_LIMITER_STATES`,
        returns `(), True` so the caller brakes rather than skipping sweep checks.
        """
        origins = self._step_origins(now)
        reached = tuple(dict.fromkeys(self._limited_step(twist, prior) for prior in origins))
        if self._place_route is None or not (self._descriptor.get("limits") or {}).get("max_delta_per_step"):
            return reached, False
        if short_delivery and any(twist):
            reached = tuple(dict.fromkeys((*reached, *origins)))
        uncertain = (short_delivery or self._uncertain_step) and len(reached) > 1
        if uncertain and any(twist) and len(reached) > _MAX_LIMITER_STATES:
            # Brake instead of omitting a possible curvature or letting sweep
            # checks grow without bound during a string of short deliveries.
            return (), True
        return reached, uncertain

    def _limiter_transition(self, twist, ref_time, ttl_ms):
        """Compute reachable limiter states for `twist` at `ref_time` and `ttl_ms`."""
        short_delivery = self._place_route is not None and ttl_ms < self._ttl_ms
        return self._next_limiter_steps(twist, ref_time, short_delivery)

    def _place_decision(self, depth, odom, now, dt):
        stop = [0.] * ACTION_DIM

        def wait_for_route(reason):
            # The base may coast or be pushed after a brake. Its remembered
            # jambs must keep following body motion while map guidance waits.
            policy_mod.observe_place_obstacles(depth, odom, self._config, self._state, dt)
            return policy_mod.Decision(stop, policy_mod.BLIND, reason)

        if self._state.arrived:
            return policy_mod.Decision(None, policy_mod.ARRIVED, "已到达地图标记地点")
        if self._state.failed_reason:
            sent = bool(self._last_decision and self._last_decision.status == policy_mod.FAILED)
            return policy_mod.Decision(None if sent else stop, policy_mod.FAILED, self._state.failed_reason)
        try:
            x, y, yaw = self._localized_xyyaw(self._navigation_map, int(now * 1000))
        except ValueError as error:
            self._place_lost()
            return wait_for_route(str(error))
        lidar_bridge = (
            depth is not None
            and bool(depth.get("depth_stale_lidar_guard"))
            and bool(depth.get("lidar_verified_mount"))
        )
        if depth is None or (depth.get("map") is None and not lidar_bridge):
            return wait_for_route("地点导航需要新鲜的完整深度图")
        route = self._place_route
        if route.recovery == "planning":
            return wait_for_route("正在从恢复的定位重新规划路径")
        base_lookahead = max(self._config.obstacle_stop_m, self._config.vx_max * self._config.reactive_hold_s,
                             2. * self._config.half_width_m)
        speed_frac = max(0.0, min(1.0, float(self._published_twist[0]) / max(0.25, self._config.vx_max)))
        lookahead_m = base_lookahead + (max(base_lookahead, 1.05) - base_lookahead) * speed_frac
        if route.escape_target is not None:
            # Check if the robot has reached clear free space and can hand over
            # to normal static-map-guided tracking. Require a small 5 cm margin
            # (or arrival within 6 cm of escape_target) so localization jitter
            # does not flip-flop across the static boundary into repeated replans.
            handed_over = False
            escape_dist = math.hypot(route.escape_target[0] - x, route.escape_target[1] - y)
            if escape_dist > 1.5:
                route.escape_target = None
                route.escape_s = 0.
                route.recovery = "planning"
                threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                                 daemon=True, name="navi_place_replan").start()
                return wait_for_route("脱困点偏离当前定位，正在重新规划路径")
            if escape_dist <= 0.06 or route.grid.has_margin((x, y), 0.05):
                for try_yaw in (yaw, None):
                    try:
                        target, route.index = route.grid.lookahead((x, y), route.path, route.index, lookahead_m, yaw=try_yaw)
                        route.escape_target = None
                        route.escape_s = 0.
                        handed_over = True
                        break
                    except ValueError:
                        pass
            if not handed_over:
                route.escape_s += dt
                ex, ey = route.escape_target
                dx, dy = ex - x, ey - y
                distance = math.hypot(dx, dy)
                aim_x, aim_y = ex, ey
                if distance < 0.15 and len(route.path) > route.index:
                    aim_x, aim_y = route.path[route.index]
                error = math.atan2(aim_y - y, aim_x - x) - yaw
                yaw_err = math.atan2(math.sin(error), math.cos(error))
                # Estimated (pending real-robot calibration): 15 s budget to pivot/step out
                # of a stale obstacle edge into static free space.
                if route.escape_s > 15.0:
                    last_reason = self._last_decision.reason if self._last_decision else ""
                    log.warning(
                        "navi: escape timeout after %.1fs at (%.2f, %.2f, yaw=%.2f) -> "
                        "entry=(%.2f, %.2f) dist=%.2fm yaw_err=%.2frad last=%r",
                        route.escape_s, x, y, yaw, ex, ey, distance, yaw_err, last_reason,
                    )
                    self._state.failed_reason = "未能从障碍边缘脱困至自由空间"
                    return policy_mod.Decision(stop, policy_mod.FAILED, self._state.failed_reason)
                # Escape target is a pass-through entry into free space, not a stop point:
                # keep drive distance >= lookahead_m so we do not brake to a crawl or disable
                # DWA 3-6 cm short of the static free-space handover boundary.
                drive_distance = max(distance, lookahead_m)
                waypoint = policy_mod.MapWaypoint(drive_distance, yaw_err, False)
                decision = policy_mod.decide_command(
                    detections=None, depth=depth, odom=odom, config=self._config,
                    state=self._state, dt=dt, control_limits=self._descriptor.get("limits"),
                    waypoint=waypoint,
                )
                if not decision.publishes:
                    decision.values = stop
                elif not any(decision.values) and abs(yaw_err) > math.radians(20) and decision.checked_pivot_wz:
                    # When facing a near obstacle while free space is to the side
                    # or behind, allow live-depth-checked in-place rotation toward
                    # the clear entry without static-map veto on the stale start cell.
                    turn = [0.] * ACTION_DIM
                    turn[5] = decision.checked_pivot_wz
                    decision = policy_mod.Decision(
                        turn, policy_mod.ALIGNING, "起步脱困：原地转向自由空间",
                        distance_m=distance, bearing=decision.bearing,
                    )
                return decision
        else:
            target, route.index, cross_track = route.grid.lookahead_geometric(
                (x, y), route.path, route.index, lookahead_m,
            )
            if cross_track > 1.5:
                if route.recovery or cross_track > 2.5:
                    # Post-loss recovery or large jump across a wall: pause briefly
                    # while refreshing the global reference trajectory.
                    route.replanning = True
                    route.recovery = "planning"
                    threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                                     daemon=True, name="navi_place_replan").start()
                    return wait_for_route("偏离参考轨迹较远，正在重新规划路径")
                if not route.replanning:
                    # Moderate local-avoidance detour (1.5..2.5 m): refresh reference
                    # trajectory in background without hard-braking.
                    route.replanning = True
                    threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                                     daemon=True, name="navi_place_replan").start()
        was_recovering = bool(route.recovery)
        if was_recovering:
            route.near_goal_best_m = None
            route.near_goal_stall_s = 0.
        route.recovery = ""
        dx, dy = target[0] - x, target[1] - y
        distance = math.hypot(dx, dy)
        error = math.atan2(dy, dx) - yaw
        yaw_err = math.atan2(math.sin(error), math.cos(error))
        on_final_leg = target == route.path[-1]
        goal_dist = math.hypot(route.path[-1][0] - x, route.path[-1][1] - y)
        tol = self._config.place_arrival_tolerance_m
        unlock_m = max(tol + 0.30, 0.50)
        if on_final_leg and goal_dist <= unlock_m:
            route.final_approach_min_m = (
                goal_dist if route.final_approach_min_m is None
                else min(route.final_approach_min_m, goal_dist)
            )
        elif goal_dist > max(tol + 0.45, 0.65):
            route.final_approach_min_m = None
        overshot_goal = (
            on_final_leg
            and route.final_approach_min_m is not None
            and route.final_approach_min_m <= tol + 0.15
            and goal_dist <= tol + 0.20
            and abs(yaw_err) > math.radians(105)
        )
        if (on_final_leg and distance <= tol) or overshot_goal:
            route.goal_position_locked = True
        elif route.goal_position_locked and goal_dist > unlock_m:
            route.goal_position_locked = False
        at_goal = bool(on_final_leg and route.goal_position_locked)
        route.last_goal_dist_m = goal_dist
        route.last_yaw_err_rad = yaw_err
        near_goal_zone_m = max(1.0, self._config.obstacle_stop_m + .45)
        # Estimated (pending real-robot calibration): 12 s cap on final goal_yaw alignment.
        align_timeout_s = 12.0
        need_goal_align = False
        yaw_diff = 0.
        if at_goal and route.goal_yaw is not None and route.align_s < align_timeout_s:
            yaw_diff = math.atan2(math.sin(route.goal_yaw - yaw), math.cos(route.goal_yaw - yaw))
            need_goal_align = abs(yaw_diff) > math.radians(15)
        # Always run decide_command first so live depth/mount pairing, BLIND veto
        # and live obstacle points (`place_body_points`) govern every branch,
        # including goal_yaw alignment and final-step creep.
        waypoint = policy_mod.MapWaypoint(distance, yaw_err, at_goal and not need_goal_align)
        decision = policy_mod.decide_command(detections=None, depth=depth, odom=odom, config=self._config,
                                             state=self._state, dt=dt, control_limits=self._descriptor.get("limits"),
                                             waypoint=waypoint)
        pose = (x, y, yaw)
        hold = self._config.reactive_hold_s
        origins = self._step_origins(now)
        if odom:
            origins += tuple(tuple(odom[axis] if odom.get(axis) is not None else base
                                   for axis, base in zip(("vx", "vy", "wz"), prior or (0., 0., 0.)))
                             for prior in origins)

        def clear(twist, onward=None, *, static_map=True, body_points=None):
            # The requested curvature and the driver's per-axis limited
            # curvature can differ, even in sign during a reversal.
            pts = decision.place_body_points if body_points is None else body_points
            candidates = dict.fromkeys([twist] + [self._limited_step(twist, prior) for prior in origins])
            return all(route.grid.motion_clear(pose, candidate, hold, waypoint=onward,
                                               body_points=pts,
                                               static_map=static_map)
                       for candidate in candidates)

        live_near_pts = decision.place_body_points
        if live_near_pts is not None and len(live_near_pts):
            import numpy as _np
            _arr = _np.asarray(live_near_pts, dtype=float)
            if _arr.ndim == 2 and _arr.shape[1] >= 2:
                _near = (_arr[:, 0] >= -0.8) & (_arr[:, 0] <= 2.2) & (_np.abs(_arr[:, 1]) <= 1.5)
                live_near_pts = _arr[_near] if _near.any() else _arr[:0]

        def clear_live(twist):
            # Fast live-sensor-only rear-corner/body-sweep guard (no static-map
            # veto). Crops to near-field points once per tick to keep 10 Hz fast.
            if live_near_pts is None or not len(live_near_pts):
                return True
            return clear(twist, onward=None, static_map=False, body_points=live_near_pts)

        if need_goal_align:
            if decision.status == policy_mod.BLIND:
                decision.values = stop
                return decision
            if abs(self._published_twist[0]) > .05 or abs(self._published_twist[1]) > .05:
                return policy_mod.Decision(stop, policy_mod.ALIGNING, "到达目标点，正在减速准备对齐朝向",
                                           distance_m=distance, bearing=0.)
            rate = min(self._config.wz_max, max(self._config.floor_wz, abs(yaw_diff)))
            pivot_wz = math.copysign(rate, yaw_diff)
            pivot_ok = clear_live((0., 0., pivot_wz))
            if pivot_ok:
                route.align_s += dt
                align_twist = [0.] * ACTION_DIM
                align_twist[5] = pivot_wz
                return policy_mod.Decision(align_twist, policy_mod.ALIGNING, "到达目标点，正在对齐标点朝向",
                                           distance_m=distance, bearing=0.)
            route.align_s += dt
            if route.align_s >= align_timeout_s:
                self._state.arrived = True
                return policy_mod.Decision(stop, policy_mod.ARRIVED, "已到达地图标记地点（终点朝向未完全对齐）",
                                           distance_m=distance, bearing=0.)
            return policy_mod.Decision(stop, policy_mod.AVOIDING, "终点朝向对齐受实时障碍限制，等待净空",
                                       distance_m=distance, bearing=0.)

        onward = route.path[route.index]
        # Update the 3 m x 3 m rolling local ESDF with live RGB-D (+ optional LiDAR)
        # points propagated by odometry so narrow-FOV robots retain side obstacles.
        ovx = float(odom.get("vx") or 0.0) if isinstance(odom, dict) else float(self._published_twist[0])
        ovy = float(odom.get("vy") or 0.0) if isinstance(odom, dict) else float(self._published_twist[1])
        owz = float(odom.get("wz") or 0.0) if isinstance(odom, dict) else float(self._published_twist[2])
        route.local_esdf.update(
            decision.place_body_points,
            odom_delta=(ovx * max(0.0, dt), ovy * max(0.0, dt), owz * max(0.0, dt)),
            now_s=now,
        )
        if not decision.publishes:
            # A missing mount or another local safety veto must brake the
            # previous packet on this tick too.
            decision.values = stop
        else:
            # Unified MPPI continuous obstacle avoidance over the rolling local ESDF:
            # engages both during normal forward approach when an obstacle is within
            # 1.35 m AND when reactive front-braking fired despite side clearance,
            # replacing abrupt stop-then-turn state flips with smooth curving motion.
            front_brake_avoidable = (
                decision.status == policy_mod.AVOIDING
                and self._state.reactive.front_blocked
                and not any(decision.values)
                and distance > 0.45
                and abs(yaw_err) <= math.radians(85)
                and decision.place_body_points is not None and len(decision.place_body_points) > 0
            )
            if (live_near_pts is not None and len(live_near_pts) > 0
                    and route.local_esdf.corridor_obstacle_near(
                        self._config.half_width_m, lookahead_m=1.05,
                        margin_m=max(0.08, self._config.clearance_margin_m),
                    )):
                route.mppi_hold_s = 0.4
            else:
                route.mppi_hold_s = max(0.0, route.mppi_hold_s - max(0.0, dt))
            forward_near_obs = (
                decision.status == policy_mod.APPROACHING
                and decision.values[0] > 0.0 and abs(decision.values[1]) < 1e-6
                and not self._state.reactive.front_blocked
                and distance > 0.45 and abs(yaw_err) <= math.radians(75)
                and decision.place_body_points is not None and len(decision.place_body_points) > 0
                and route.mppi_hold_s > 0.0
            )
            if (not on_final_leg and distance > 0.60
                    and math.radians(25) < abs(yaw_err) < math.radians(110)
                    and self._published_twist[0] > 0.05
                    and not self._state.reactive.front_blocked
                    and decision.place_body_points is not None and len(decision.place_body_points) > 0
                    and route.local_esdf.turn_side_blocked_ahead_clear(
                        yaw_err, self._config.half_width_m, max(0.08, self._config.clearance_margin_m)
                    )
                    and not route.grid.segment_hits_occupied(
                        (x, y), (x + 0.85 * math.cos(yaw), y + 0.85 * math.sin(yaw))
                    )):
                glide_vx = max(self._config.floor_vx, min(self._config.vx_max * 0.75, 0.35))
                if glide_vx > 0.0 and clear_live((glide_vx, 0.0, 0.0)):
                    decision.values = [0.] * ACTION_DIM
                    decision.values[0] = glide_vx
                    decision.status = policy_mod.APPROACHING
                    decision.reason = "实景转角未开：沿走廊直行待路口开启"
            elif (not on_final_leg
                    and not self._state.reactive.front_blocked
                    and decision.status == policy_mod.APPROACHING
                    and decision.values[0] > 0.0 and abs(decision.values[1]) < 1e-6
                    and abs(yaw_err) <= math.radians(35)
                    and live_near_pts is not None and len(live_near_pts) > 0
                    and (door := route.local_esdf.detect_doorway_center(
                        yaw_err, self._config.half_width_m,
                        max(0.08, self._config.clearance_margin_m),
                    )) is not None):
                # Dedicated doorway centering mode: align cleanly to the geometric
                # centerline of a narrow doorway (< 1.30 m) and traverse steadily
                # without lateral wall-repulsion veering or corridor oscillation.
                door_x, door_y, _ = door
                door_yaw = max(-0.25, min(0.25, math.atan2(door_y, max(0.70, door_x))))
                aligned = abs(door_y) <= 0.12 and abs(door_yaw) <= math.radians(10)
                door_vx = max(
                    self._config.floor_vx,
                    min(self._config.vx_max, 0.24 if aligned else 0.20),
                )
                door_wz = (
                    0.0 if aligned
                    else max(-0.18, min(0.18, 0.65 * door_yaw))
                )
                if 0.0 < abs(door_wz) < self._config.floor_wz_moving:
                    door_wz = (math.copysign(self._config.floor_wz_moving, door_wz)
                               if abs(door_wz) >= 0.5 * self._config.floor_wz_moving else 0.0)
                if clear_live((door_vx, 0.0, door_wz)):
                    decision.values = [0.] * ACTION_DIM
                    decision.values[0] = door_vx
                    decision.values[5] = door_wz
                    decision.status = policy_mod.APPROACHING
                    decision.reason = ("过门对准：沿门洞中心线平稳通过"
                                       if aligned else "过门对准：修正横向偏移对正门洞")
                    route.mppi_hold_s = 0.0
            elif forward_near_obs or front_brake_avoidable:
                mppi_vx_max = (
                    min(self._config.vx_max, float(decision.values[0]))
                    if forward_near_obs else self._config.vx_max * 0.55
                )
                mppi_cmd = route.local_esdf.mppi_step(
                    distance, yaw_err,
                    vx_max=mppi_vx_max,
                    wz_max=self._config.wz_max,
                    floor_vx=self._config.floor_vx,
                    floor_wz_moving=self._config.floor_wz_moving,
                    radius_m=self._config.half_width_m,
                    half_length_m=max(self._config.half_width_m, 0.5 * (self._config.reactive_rear_m or 0.0)),
                    safety_margin_m=max(0.08, self._config.clearance_margin_m),
                    prev_vx=float(self._published_twist[0]),
                    prev_wz=float(self._published_twist[2]),
                )
                applied_mppi = None
                if mppi_cmd is not None:
                    if clear_live((mppi_cmd[0], 0.0, mppi_cmd[1])):
                        applied_mppi = mppi_cmd
                    else:
                        slow_vx = max(self._config.floor_vx, mppi_cmd[0] * 0.6)
                        if slow_vx > 0.0 and clear_live((slow_vx, 0.0, mppi_cmd[1])):
                            applied_mppi = (slow_vx, mppi_cmd[1])
                if applied_mppi is not None:
                    if front_brake_avoidable:
                        decision.values = [0.] * ACTION_DIM
                        decision.status = policy_mod.APPROACHING
                        decision.reason = "局部 MPPI 平滑绕障"
                    decision.values[0], decision.values[5] = applied_mppi[0], applied_mppi[1]
                elif (front_brake_avoidable and not decision.static_reverse_candidate
                      and self._config.wz_max > 0.):
                    turn_dir = route.local_esdf.open_turn_sign(
                        self._config.half_width_m, max(0.08, self._config.clearance_margin_m),
                        prev_sign=route.escape_turn_sign, goal_yaw_rad=yaw_err,
                    )
                    if turn_dir is not None:
                        wz_esc = turn_dir * max(self._config.floor_wz, min(0.40, self._config.wz_max * 0.6))
                        if clear_live((0.0, 0.0, wz_esc)):
                            route.escape_turn_sign = 1 if turn_dir > 0 else -1
                            decision.values = [0.] * ACTION_DIM
                            decision.values[5] = wz_esc
                            decision.status = policy_mod.AVOIDING
                            decision.reason = "前向受阻：朝实时开阔侧转向脱困"
            elif (decision.status == policy_mod.AVOIDING
                  and self._state.reactive.front_blocked
                  and not any(decision.values)
                  and distance > 0.45
                  and abs(yaw_err) > math.radians(85)
                  and not decision.static_reverse_candidate
                  and self._config.wz_max > 0.
                  and decision.place_body_points is not None and len(decision.place_body_points) > 0):
                turn_dir = route.local_esdf.open_turn_sign(
                    self._config.half_width_m, max(0.08, self._config.clearance_margin_m),
                    prev_sign=route.escape_turn_sign, goal_yaw_rad=yaw_err,
                )
                if turn_dir is not None:
                    wz_esc = turn_dir * max(self._config.floor_wz, min(0.40, self._config.wz_max * 0.6))
                    if clear_live((0.0, 0.0, wz_esc)):
                        route.escape_turn_sign = 1 if turn_dir > 0 else -1
                        decision.values = [0.] * ACTION_DIM
                        decision.values[5] = wz_esc
                        decision.status = policy_mod.AVOIDING
                        decision.reason = "前向受阻：朝实时开阔侧转向脱困"
            if decision.values and decision.values[0] > 0.0:
                route.escape_turn_sign = 0
        if decision.publishes and any(decision.values):
            vx, vy, wz = decision.values[0], decision.values[1], decision.values[5]
            # Asymmetric cruise slew-rate smoother: never delay emergency braking
            # (vx <= 0), but smooth continuous forward speed and yaw transitions
            # across reactive/MPPI/doorway handoffs to eliminate step jerks.
            prev_vx = float(self._published_twist[0])
            prev_wz = float(self._published_twist[2])
            if (vx > 0.05 and prev_vx > 0.05
                    and not self._state.reactive.front_blocked
                    and decision.place_body_points is not None
                    and len(decision.place_body_points) > 0):
                max_dvx_up = max(0.06, 0.60 * max(0.0, dt))
                max_dvx_dn = max(0.08, 0.80 * max(0.0, dt))
                if vx - prev_vx > max_dvx_up:
                    cand_vx = prev_vx + max_dvx_up
                    if clear_live((cand_vx, vy, wz)):
                        vx = cand_vx
                        decision.values[0] = vx
                elif prev_vx - vx > max_dvx_dn:
                    cand_vx = max(self._config.floor_vx, prev_vx - max_dvx_dn)
                    if clear_live((cand_vx, vy, wz)):
                        vx = cand_vx
                        decision.values[0] = vx
                max_dwz = max(0.18, 1.8 * max(0.0, dt))
                if abs(wz - prev_wz) > max_dwz:
                    cand_wz = prev_wz + math.copysign(max_dwz, wz - prev_wz)
                    if clear_live((vx, vy, cand_wz)):
                        wz = cand_wz
                        decision.values[5] = wz
            # Heading hysteresis for high-deadband robots: prevent small yaw errors
            # from being silently zeroed out, and prevent chattering around 0 deg.
            # Live RGB-D (+ optional LiDAR) inside policy_mod.decide_command governs
            # real-time collision safety; do not veto open real-world motion on stale
            # static-map cells here.
            if vx > 0. and wz == 0. and self._config.floor_wz_moving > 0.:
                enter_rad = math.radians(10)
                exit_rad = math.radians(5)
                if abs(yaw_err) >= enter_rad or (route.turn_sign != 0 and abs(yaw_err) >= exit_rad
                                                 and (yaw_err > 0) == (route.turn_sign > 0)):
                    wz_boost = math.copysign(self._config.floor_wz_moving, yaw_err)
                    if clear_live((vx, vy, wz_boost)):
                        wz = wz_boost
                        decision.values[5] = wz_boost
                        route.turn_sign = 1 if wz_boost > 0 else -1
                elif abs(yaw_err) < exit_rad:
                    route.turn_sign = 0
            elif wz != 0.:
                route.turn_sign = 1 if wz > 0 else -1
            if not clear_live((vx, vy, wz)):
                if (vx == 0. and wz == 0. and vy != 0.
                        and decision.checked_alt_vy
                        and clear_live((0., decision.checked_alt_vy, 0.))):
                    alt_twist = [0.] * ACTION_DIM
                    alt_twist[1] = decision.checked_alt_vy
                    decision = policy_mod.Decision(
                        alt_twist, policy_mod.AVOIDING, "反应式避障：侧移绕障",
                        distance_m=decision.distance_m, bearing=decision.bearing,
                        place_body_points=decision.place_body_points,
                    )
                else:
                    pivot = decision.checked_pivot_wz
                    found_forward = False
                    if vx > 0.:
                        candidates = []
                        if wz and not vy:
                            candidates.append((vx, 0., 0.))
                        if wz:
                            candidates.extend([(vx, vy, wz * .5), (vx, vy, wz * .25)])
                        candidates.extend([(vx * scale, vy * scale, wz * scale) for scale in (.75, .6, .35)])
                        if wz:
                            candidates.append((vx * .6, vy * .6, wz * .25))
                        fvx = self._config.floor_vx
                        if fvx > 0. and vx > fvx:
                            ratio = fvx / vx
                            candidates.append((fvx, vy * ratio, wz * ratio))
                            if wz:
                                candidates.append((fvx, vy * ratio, wz * .25))
                            if not vy:
                                candidates.append((fvx, 0., 0.))
                        elif wz and not vy:
                            candidates.append((vx * .5, 0., 0.))
                        seen = set()
                        for svx, svy, swz in candidates:
                            if (svx, svy, swz) in seen:
                                continue
                            seen.add((svx, svy, swz))
                            if (svx < self._config.floor_vx
                                    or (svy and abs(svy) < self._config.floor_vy)
                                    or (swz and abs(swz) < self._config.floor_wz_moving)):
                                continue
                            if clear_live((svx, svy, swz)):
                                stop[0], stop[1], stop[5] = svx, svy, swz
                                found_forward = True
                                break
                    if not found_forward and pivot and clear_live((0., 0., pivot)):
                        stop[5] = pivot
                    elif (not found_forward and vx == 0. and wz != 0.
                          and not self._state.reactive.front_blocked
                          and self._config.vx_max > 0.):
                        # In-place pivot blocked by a side/rear wall: if forward space is clear,
                        # pull forward first to gain rotational clearance instead of stalling.
                        pull_vx = max(self._config.floor_vx, min(0.25, self._config.vx_max * 0.55))
                        pull_wz = max(self._config.floor_wz_moving, min(0.25, self._config.wz_max * 0.4))
                        pull_candidates = [(pull_vx, 0., 0.), (max(self._config.floor_vx, pull_vx * 0.65), 0., 0.)]
                        if pull_wz > 0. and pull_wz <= self._config.wz_max:
                            pull_candidates.extend([
                                (max(self._config.floor_vx, pull_vx * 0.75), 0., math.copysign(pull_wz, wz)),
                                (max(self._config.floor_vx, pull_vx * 0.75), 0., -math.copysign(pull_wz, wz)),
                            ])
                        for pvx, pvy, pwz in pull_candidates:
                            if pvx >= self._config.floor_vx and clear_live((pvx, pvy, pwz)):
                                stop[0], stop[1], stop[5] = pvx, pvy, pwz
                                found_forward = True
                                break
                    reason_text = ("贴墙避障：先向前拉出转向净空"
                                   if (found_forward and vx == 0. and wz != 0.)
                                   else "近场实时障碍限制车身扫掠")
                    decision = policy_mod.Decision(
                        stop, policy_mod.AVOIDING, reason_text,
                        distance_m=decision.distance_m, bearing=decision.bearing,
                        place_body_points=decision.place_body_points,
                        static_reverse_candidate=decision.static_reverse_candidate,
                    )
        if decision.values and abs(decision.values[1]) > 1e-6:
            self._state.reverse_stuck_s = 0.0
        # Wall-hugging pivot deadlock escape: when in-place rotation is blocked
        # by a wall beside/behind the chassis (`not front_blocked`, `cmd == (0,0)`),
        # pull straight forward slightly to open pivot clearance before resuming turn.
        if (decision.status == policy_mod.AVOIDING
                and (not decision.values or not any(decision.values))
                and not self._state.reactive.front_blocked
                and not on_final_leg
                and "原地转向净空不足" in (decision.reason or "")):
            pull_vx = max(self._config.floor_vx, min(self._config.vx_max * 0.6, 0.18))
            if pull_vx > 0.0 and clear_live((pull_vx, 0.0, 0.0)):
                pull_cmd = [0.] * ACTION_DIM
                pull_cmd[0] = pull_vx
                decision = policy_mod.Decision(
                    pull_cmd, policy_mod.AVOIDING, "贴墙避障：先向前拉出转向净空",
                    distance_m=decision.distance_m, bearing=decision.bearing,
                    place_body_points=decision.place_body_points,
                )
        # Static-map-guarded bounded short reverse escape for place_route
        # without LiDAR when trapped in front+pivot deadlock with no lateral
        # escape: requires both rear blind-zone memory clear (checked in
        # policy.py) and static NavigationMap + place_body_points clear().
        if (decision.status == policy_mod.AVOIDING
                and (not decision.values or not any(decision.values))
                and decision.static_reverse_candidate
                and (self._state.reverse_cooldown_s <= 0.0 or self._state.reverse_escaping)):
            rev_speed = max(self._config.reverse_escape_speed, self._config.floor_vx)
            rev_vx = max(self._config.vx_min, -rev_speed)
            has_live_lidar = bool(depth and depth.get("lidar_verified_mount"))
            max_static_rev_m = (
                self._config.reverse_escape_max_m
                if has_live_lidar
                else min(self._config.reverse_escape_max_m, _PLACE_STATIC_REVERSE_MAX_M)
            )
            rev_clear = (clear_live((rev_vx, 0., 0.)) if has_live_lidar
                         else clear((rev_vx, 0., 0.), onward))
            if (abs(rev_vx) >= self._config.floor_vx - 1e-6 and rev_clear):
                self._state.reverse_stuck_s += max(0.0, dt)
                if ((self._state.reverse_stuck_s >= self._config.reverse_escape_wait_s
                     or self._state.reverse_escaping)
                        and self._state.reverse_escape_m < max_static_rev_m):
                    self._state.reverse_escaping = True
                    odom_vx = odom.get("vx") if isinstance(odom, dict) else None
                    meas_rev = (abs(min(0.0, float(odom_vx)))
                                if isinstance(odom_vx, (int, float)) and math.isfinite(odom_vx)
                                else 0.0)
                    step_m = max(meas_rev, abs(rev_vx) * 0.5) * max(0.0, dt)
                    self._state.reverse_escape_m += step_m
                    rev_twist = [0.] * ACTION_DIM
                    rev_twist[0] = rev_vx
                    decision = policy_mod.Decision(
                        rev_twist, policy_mod.AVOIDING, "反应式避障：地图护航短距后退脱困",
                        distance_m=decision.distance_m, bearing=decision.bearing,
                        place_body_points=decision.place_body_points,
                    )
        # Final-step deadband unsticking when already close (<= 0.45 m) to the goal.
        if (on_final_leg and distance <= .45 and not at_goal
                and decision.status not in (policy_mod.ARRIVED, policy_mod.BLIND, policy_mod.FAILED)
                and (not self._depth_mount_required or decision.place_body_points is not None)):
            if not decision.values or not any(decision.values):
                fvx = self._config.floor_vx
                if (fvx > 0. and not self._state.reactive.front_blocked
                        and abs(yaw_err) <= math.radians(25)
                        and clear_live((fvx, 0., 0.))):
                    creep = [0.] * ACTION_DIM
                    creep[0] = fvx
                    decision = policy_mod.Decision(creep, policy_mod.APPROACHING, "末段低速逼近目标点",
                                                   distance_m=distance, bearing=decision.bearing)
        en_route = (
            not at_goal
            and not was_recovering
            and not route.recovery
            and decision.status not in (policy_mod.BLIND, policy_mod.ARRIVED, policy_mod.FAILED)
            and goal_dist > max(0.85, self._config.obstacle_stop_m + 0.25)
        )
        if not en_route:
            route.route_block_s = 0.0
            route.route_block_anchor = None
        else:
            if (route.route_block_anchor is None
                    or math.hypot(x - route.route_block_anchor[0], y - route.route_block_anchor[1]) >= 0.35):
                route.route_block_anchor = (x, y)
                route.route_block_s = 0.0
            turning_in_place = (
                not self._state.reactive.front_blocked
                and decision.values is not None
                and abs(decision.values[5]) >= max(0.05, self._config.floor_wz)
                and (decision.status == policy_mod.ALIGNING or abs(yaw_err) > math.radians(45))
            )
            blocked_tick = (
                not turning_in_place
                and (
                    decision.status == policy_mod.AVOIDING
                    or self._state.reactive.front_blocked
                    or not decision.values
                    or decision.values[0] <= 0.02
                )
            )
            if blocked_tick:
                route.route_block_s += max(0.0, dt)
                if route.route_block_s >= 5.5 and route.blocked_replans < 5 and not route.replanning:
                    stamp_dist = 0.75
                    pts = decision.place_body_points
                    if pts is not None and len(pts) > 0:
                        import numpy as np
                        arr = np.asarray(pts, dtype=float)
                        if arr.ndim == 2 and arr.shape[1] >= 2:
                            fx = arr[:, 0]
                            fy = arr[:, 1]
                            corridor = (
                                np.isfinite(fx) & np.isfinite(fy)
                                & (fx >= 0.15) & (fx <= 1.35)
                                & (np.abs(fy) <= self._config.half_width_m + 0.15)
                            )
                            if corridor.any():
                                cfx = fx[corridor]
                                near_front = cfx <= float(np.min(cfx)) + 0.30
                                stamp_dist = max(0.45, min(1.05, float(np.median(cfx[near_front]))))
                    if distance > 1e-3:
                        ux, uy = dx / distance, dy / distance
                    else:
                        ux, uy = math.cos(yaw), math.sin(yaw)
                    bx = x + stamp_dist * ux
                    by = y + stamp_dist * uy
                    zone_radius = max(
                        0.42,
                        self._config.half_width_m + max(0.08, self._config.clearance_margin_m),
                    )
                    duplicate = any(
                        math.hypot(bx - zx, by - zy) < max(0.45, zone_radius)
                        for zx, zy, _ in route.blocked_zones
                    )
                    if not duplicate:
                        route.blocked_zones.append((bx, by, zone_radius))
                        if len(route.blocked_zones) > 12:
                            route.blocked_zones.pop(0)
                    route.blocked_replans += 1
                    route.route_block_s = 0.0
                    route.route_block_anchor = None
                    log.info(
                        "navi: passage blocked for >=5.5s near (%.2f, %.2f) (r=%.2fm); "
                        "stamping blocked zone #%d and replanning alternate route",
                        bx, by, zone_radius, len(route.blocked_zones),
                    )
                    route.replanning = True
                    route.recovery = "planning"
                    threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                                     daemon=True, name="navi_place_replan").start()
                    return wait_for_route("前方通道受阻，正在重新规划绕行路线")
            else:
                route.route_block_s = max(0.0, route.route_block_s - max(0.0, dt))
        if not at_goal:
            if goal_dist > near_goal_zone_m + .15:
                route.near_goal_best_m = None
                route.near_goal_stall_s = 0.
            elif (goal_dist <= near_goal_zone_m
                  and not was_recovering and not route.recovery
                  and decision.status not in (policy_mod.BLIND, policy_mod.ARRIVED, policy_mod.FAILED)
                  and self._place_motion_fresh(depth, int(now * 1000))):
                if route.near_goal_best_m is None or goal_dist < route.near_goal_best_m - .08:
                    route.near_goal_best_m = goal_dist
                    route.near_goal_stall_s = 0.
                else:
                    route.near_goal_stall_s += dt
                    # Estimated (pending real-robot calibration): 10 s stall limit inside
                    # the near-goal zone before failing as goal occupied.
                    if route.near_goal_stall_s >= 10.0:
                        self._state.failed_reason = "目标点附近被障碍物占据，无法继续接近"
                        return policy_mod.Decision([0.] * ACTION_DIM, policy_mod.FAILED,
                                                   self._state.failed_reason,
                                                   distance_m=goal_dist, bearing=0.)
        return decision

    def _cancel_acp(self, reason):
        action_id, self._acp_action_id = self._acp_action_id, ""
        if action_id:
            result = {"status": "cancelled", "reason": reason, "target": self._state.target}
            threading.Thread(target=self._post_acp, args=(action_id, "failed", result),
                             daemon=True, name="navi_acp").start()

    def _brake_place(self, reason):
        if self._publisher is not None and (any(self._published_twist) or self._state.pending_stop):
            brake = policy_mod.Decision([0.] * ACTION_DIM, policy_mod.IDLE, reason)
            self._next_command(self._publisher, override=brake)
        return self._state.pending_stop

    def _rotate_to(self, args: dict):
        target = (args.get("target") or "").strip()
        if not target:
            return self._error("rotate_to 需要 target —— 一个 vop 认得的名字")
        continuous = args.get("continuous", True)
        if not isinstance(continuous, bool):
            return self._error("rotate_to 的 continuous 必须是布尔值")
        raw_search = args.get("search", None)
        if raw_search is not None and not isinstance(raw_search, bool):
            return self._error("rotate_to 的 search 必须是布尔值")
        actuator = str(args.get("actuator") or "auto").strip().lower()
        if actuator not in ("auto", "head", "base"):
            return self._error("rotate_to 的 actuator 必须是 auto / head / base 之一")
        with self._lock:
            if self._starting:
                return self._error("卡片正在启动，请稍后再试")
            if not self._running:
                return {"state": "idle",
                        "message": "卡片未在运行，请先在画布上启动"}
            if self._binding and not self._binding.get("objects"):
                return self._error("rotate_to 需要 VOP 检测结果")
            has_primary_head = (self._config.wy_max > 0 and self._config.vx_max <= 0
                                and self._config.vy_max <= 0)
            has_secondary_head = (self._config.head_wz_max > 0 or self._config.head_wy_max > 0)
            # If only port 2 (head_cmd) is wired with no primary chassis on port 0,
            # auto-route rotate_to to the secondary head actuator.
            if actuator == "auto" and has_secondary_head and not self._descriptor:
                actuator = "head"
            if actuator == "head" and not (has_primary_head or has_secondary_head):
                return self._error("未连接 head_servo，无法指定 actuator='head'")
            if actuator == "base" and (has_primary_head or self._config.wz_max <= 0
                                       or (self._head_descriptor and not self._descriptor)):
                return self._error("当前未连接支持旋转的底盘执行器，无法指定 actuator='base'")
            if self._config.wz_max <= 0 and self._config.wy_max <= 0 and not has_secondary_head:
                return self._error("下游执行器没有旋转自由度（wy/wz 均为 0），无法执行 rotate_to")
            if raw_search is None:
                # Default: actively search when target is absent — ping-pong
                # head scan on head_servo (wy_max > 0) or 360-degree turn on
                # loco_servo (wz_max > 0).
                if actuator == "head" and has_secondary_head:
                    search = self._config.head_wz_max > 0
                else:
                    search = self._config.wz_max > 0 and (
                        self._config.wy_max > 0 or self._config.search_rate > 0
                    )
            else:
                can_yaw = (self._config.head_wz_max > 0
                           if (actuator == "head" and has_secondary_head)
                           else self._config.wz_max > 0)
                search = raw_search and can_yaw
            old_action_id, self._acp_action_id = self._acp_action_id, ""
            old_target = self._state.target
            if old_action_id:
                result = {"status": "cancelled", "reason": "切换至旋转跟随目标", "target": old_target}
                threading.Thread(target=self._post_acp, args=(old_action_id, "failed", result),
                                 daemon=True, name="navi_acp").start()
            self._place_route = None
            self._state = policy_mod.State(
                target=target,
                mode="rotate",
                rotate_continuous=continuous,
                rotate_search=search,
                rotate_actuator=actuator,
            )
            self._last_tick = time.time()
            self._paused = False
            action_id = ""
            if not continuous:
                self._state.rotate_deadline = time.monotonic() + _ACP_TIMEOUT_S - _ACP_CALLBACK_TIMEOUT_S
                action_id = self._acp_action_id = f"navi_{uuid.uuid4().hex[:12]}"
            if actuator == "head" and has_secondary_head:
                axes = [axis for axis, cap in (("wy", self._config.head_wy_max),
                                               ("wz", self._config.head_wz_max)) if cap > 0]
            else:
                axes = [axis for axis, cap in (("wy", self._config.wy_max),
                                               ("wz", self._config.wz_max)) if cap > 0]
        log.info("navi rotate_to: target=%r continuous=%s search=%s actuator=%s axes=%s",
                 target, continuous, search, actuator, axes)
        out = {"state": "running", "mode": "rotate", "target": target,
               "continuous": continuous, "search": search, "actuator": actuator,
               "axes": axes, "topic": self._topic, "degraded": self._degradations()}
        if action_id:
            out["action_id"] = action_id
        visible = self._visible_keys()
        if visible and not self._matches_anything(target, visible):
            out["warning"] = (
                f"目标 {target!r} 不在当前可见列表里"
                + ("，将主动旋转搜索" if search else "，将等待目标进入视野")
                + "；若它其实就在眼前，多半是 key 抄错了")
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
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            pending = self._state.pending_stop
            if self._place_route:
                pending = self._brake_place("用户停止导航")
            self._cancel_acp("用户停止导航")
            self._place_route = None
            self._state = policy_mod.State(pending_stop=pending)
        return {"state": "running", "message": "已停止导航，卡片仍在运行"}

    def _halt(self, halted: bool):
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            # A paused policy does not tick, so it cannot clear its own gain
            # schedule before resume. Keep the track, but restart gain gently.
            self._state.adaptive_fwd_scale = 1.0
            if self._paused and not halted:
                self._last_tick = time.time()
            if halted and self._place_route:
                self._brake_place("暂停地点导航")
            self._paused = bool(halted)
        return {"state": "paused" if halted else "running",
                "target": self._state.target}

    def _stop(self, *, cancel_start=True):
        with self._lock:
            if self._stopping:
                return {"state": "stopping"}
            if self._starting and cancel_start:
                self._start_cancelled = True
                # The start owner will unwind once it has finished binding.
                return {"state": "stopped"}
            if not self._running and self._node is None and self._view_thread is None:
                return {"state": "idle"}
            self._running = False
            self._stopping = True
            self._paused = False
            self._view_stop.set()
            pending = None
            if self._place_route or self._state.pending_stop:
                pending = self._brake_place("停止卡片")
            if self._place_route:
                self._cancel_acp("停止卡片")
                self._place_route = None
            # Retry only within the remaining lifetime of the last movement.
            # A failed brake must never give that packet a fresh TTL.
            deadline = time.monotonic() + max(0., self._published_until_s - time.time())

        try:
            while pending is not None and any(self._published_twist):
                remaining = deadline - time.monotonic()
                if remaining <= 0.:
                    break
                time.sleep(min(1. / self._rate_hz, remaining))
                if time.monotonic() < deadline:
                    with self._lock:
                        pending = self._brake_place("停止卡片")
            with self._lock:
                node, self._node = self._node, None
                self._timer = None
                self._publisher = None
                self._head_publisher = None
                self._view_publisher = None
                self._cached_nav_map = None
            if node is not None and self._executor is not None:
                try:
                    self._executor.remove_node(node)
                except Exception as error:
                    log.warning("navi could not detach stopped node: %s", error)
            self._stop_view_thread()
            self._cancel_pending_depth_bind(node)
            if node is not None:
                # destroy_node also destroys the timer and all subscriptions.
                node.destroy_node()
        finally:
            with self._lock:
                self._stopping = False
        return {"state": "stopped"}

    def _unwind(self):
        self._stop(cancel_start=False)

    def _stop_view_thread(self):
        self._view_stop.set()
        thread, self._view_thread = self._view_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._view_queue = None
        self._depth_decode_stop.set()
        self._depth_decode_event.set()
        dthread, self._depth_decode_thread = self._depth_decode_thread, None
        if dthread is not None and dthread.is_alive():
            dthread.join(timeout=2.0)
        with self._obs_lock:
            self._depth_pending = None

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
            if self._starting and changed:
                return self._error("卡片正在启动，暂不能修改参数")
            # Stage a complete replacement so the policy never observes half
            # of a config request. Copy effective geometry adopted from the
            # camera/chassis; rebuilding from YAML would discard that reading.
            try:
                candidate = replace(self._config, **changed)
            except (TypeError, ValueError, OverflowError) as error:
                return self._error(f"配置无效：{error}")
            notes = self._limit_notes
            if self._running and changed:
                # Restore requested ceilings before adoption, including those
                # unchanged by this request. Otherwise an already-clamped
                # ceiling loses its explanatory note on the next gain change.
                for key in ("vx_max", "vy_max", "wz_max", "search_rate"):
                    setattr(candidate, key, changed.get(
                        key, self._cfg.get(
                            key, policy_mod.Config.__dataclass_fields__[key].default)))
                notes = policy_mod.adopt_limits(candidate, self._descriptor)
            if any(key in changed and getattr(candidate, key) != getattr(self._config, key)
                   for key in ("stop_distance_m",
                               "stop_tolerance_m", "slow_distance_m")):
                # A successful gain/boundary change starts a fresh schedule;
                # tracker state and unrelated navigation counters stay intact.
                self._state.adaptive_fwd_scale = 1.0
            self._config = candidate
            self._cfg.update(changed)
            self._limit_notes = notes
            result = {"status": "configured", "config": changed,
                      "effective_config": {key: getattr(candidate, key)
                                           for key in changed}}
            if ignored:
                result["ignored_parameters"] = ignored
            return result

    def _info(self):
        with self._lock:
            decision = self._last_decision
            return {
                "state": ("stopping" if self._stopping else
                          "running" if self._running and not self._paused else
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
                               "format": "image/jpeg"},
                              {"topic": self._head_topic, "format": HEAD_TOPIC_FORMAT}],
                "head_topic": self._head_topic,
                "head_active": bool(self._config.head_wz_max > 0 or self._config.head_wy_max > 0),
                "head_published": self._head_published,
                "last_head": (
                    {"mode": self._last_head_decision.mode,
                     "reason": self._last_head_decision.reason,
                     "values": self._last_head_decision.values,
                     "cam_yaw_rad": self._last_head_decision.cam_yaw_rad,
                     "cam_pitch_rad": self._last_head_decision.cam_pitch_rad,
                     "desired_yaw_rad": self._last_head_decision.desired_yaw_rad}
                    if self._last_head_decision else None
                ),
                "target": self._state.target,
                "mode": self._state.mode if self._state.target else None,
                "controller": "reactive" if self._running else None,
                "place_route": ({"tag_name": self._state.target,
                                 "map_id": self._place_route.grid.map_id,
                                 "revision": self._place_route.grid.revision,
                                 "waypoint_index": self._place_route.index,
                                 "waypoints": len(self._place_route.path)}
                                if self._place_route else None),
                "rate_hz": self._rate_hz,
                "config": {**{key: getattr(self._config, key)
                              for key in _TUNING_FIELDS},
                           "max_obs_age_ms": self._config.max_obs_age_ms,
                           "stop_tolerance_m": self._config.stop_tolerance_m,
                           "arrival_distance_m": self._config.arrival_distance_m,
                           "k_fwd": self._config.k_fwd,
                           "adaptive_k_fwd": self._config.adaptive_k_fwd,
                           "k_yaw": self._config.k_yaw,
                           "response_yaw_gain": self._config.response_yaw_gain,
                           "vx_max": self._config.vx_max,
                           "vy_max": self._config.vy_max,
                           "wy_max": self._config.wy_max,
                           "wz_max": self._config.wz_max,
                           "search_rate": self._config.search_rate,
                           "use_lateral": self._config.use_lateral,
                           "obstacle_stop_m": self._config.obstacle_stop_m,
                           "slow_distance_m": self._config.slow_distance_m},
                "published": self._published,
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
                "lidar_age_ms": (int(time.time() * 1000) - self._lidar_ms
                                 if self._lidar_ms else None),
                "lidar_points": (int(len(self._lidar_points))
                                 if self._lidar_points is not None else 0),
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
                          "values": decision.values,
                          "distance_m": decision.distance_m,
                          "bearing": decision.bearing,
                          "pitch": getattr(decision, "pitch", None),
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
        rotation_only_downstream = (
            self._config.vx_max <= 0 and self._config.vy_max <= 0
            and (self._config.wy_max > 0 or self._config.wz_max > 0)
        )
        if not rotation_only_downstream and self._config.obstacle_stop_m >= self._config.arrival_distance_m:
            out.append(
                f"障碍停车距离 obstacle_stop_m={self._config.obstacle_stop_m:g} m "
                f"达到或超过到达阈值 arrival_distance_m={self._config.arrival_distance_m:g} m；"
                "目标可能先触发避障停车而无法到达。请结合实际底盘外廓核对距离设置；"
                "自适应P不会降低避障停车距离")
        if not self._binding.get("depth_map") and self._binding.get("depth_summary"):
            out.append("仅接深度摘要，退化为三分区避障。距离按目标所在的三分之一画面估计，"
                       "避障依据左、中、右分区的最近距离，无法从摘要判断门框和车侧净距。")
        elif not self._binding.get("depth_map") and not rotation_only_downstream:
            out.append("未连接深度输入，仅支持 rotate_to（无法执行 navigate_to）。")
        elif self._binding.get("depth_map"):
            mount = (self._depth_vendor or {}).get("body_mount")
            if (isinstance(mount, dict) and mount.get("schema") == "motus.camera_mount/1"
                    and not camera_mod.ground_origin(mount)):
                out.append(
                    f"相机声明了 body_mount，但 parent_frame={mount.get('parent_frame')!r} "
                    "没有声明原点在地面（`origin: \"ground_projected\"`），"
                    "**未启用机身投影**，退回 2D 相机模式。"
                    "机身投影把外参的 z 当作相机离地高度来滤地面；若原点其实在骨盆或底盘平面，"
                    "地面不会被滤掉，会被当成正前方一堵墙。"
                    "请由该机型 Driver 把外参归一化到机身中心在地面的投影，并声明 origin。")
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
        out.extend(self._head_limit_notes)
        out.extend(self._response_notes)
        out.extend(self._odom_notes)
        out.extend(self._camera_notes)
        if self._depth_mount_validated is False:
            mount_mode = (self._depth_vendor.get("body_mount") or {}).get("mode")
            mount_kind = "静态外参" if mount_mode == "static" else "动态外参"
            out.append(f"相机{mount_kind}未经过精度标定验证（accuracy_validated=false），高度过滤结果仅供参考")
        if self._depth_vendor.get("reprojection_verified") is False or self._depth_vendor.get("calibration_warning"):
            warning = self._depth_vendor.get("calibration_warning")
            out.append(str(warning) if warning else "深度相机重投影标定未验证（reprojection_verified=false），测距与避障精度可能受限")
        if self._binding.get("objects") and not all(self._objects_frame):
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

        ("/pointcloud_slam/navigation_map", "navigation_map"),
        ("/pointcloud_slam/map_pose", "map_pose"),
        ("/objects", "objects"),
        ("/state/odom", "odom"),
        ("/state/laser_scan/points", "lidar"),
        ("/laser_scan/points", "lidar"),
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

    def _bind_inputs(self, node, topics, declarations=None, input_bindings=None, scan_info=None):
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

        还没有数据不是错误：`observation()` 的过期检查已经覆盖它，而那条路径的
        结论是「什么都不发，让下游 watchdog 停住底盘」，正是此时该做的事。
        """
        bound = {"objects": "", "depth_map": "", "depth_summary": "", "odom": "",
                 "image": "", "navigation_map": "", "map_pose": "", "lidar": ""}
        unknown = []

        for topic in topics:
            fmt = (self._declared_format(input_bindings, topic)
                   or self._declared_format(declarations, topic))
            role = {"data/navigation-map": "navigation_map", "state/map-pose": "map_pose",
                    "image/depth-zlib": "depth_map"}.get(fmt) or self._role_of(topic)
            if not role:
                # Older canvases only send topic names. VOP's /objects
                # output names its camera even before DDS discovers it.
                if fmt == "image/jpeg" or (
                        not fmt and topic + "/objects" in topics):
                    role = "image"
                elif fmt == "sensor/pointcloud":
                    t_low = topic.lower()
                    if ((isinstance(scan_info, dict) and topic in scan_info)
                            or ("camera" not in t_low and any(k in t_low for k in ("laser", "lidar", "scan")))):
                        role = "lidar"
            if not role:
                role, hint = self._role_from_graph(node, topic)
                if not role:
                    unknown.append(hint)
                    continue
            # First topic of a role wins. Two depth maps wired to one card is
            # a slip on the canvas, and silently switching to whichever came
            # last only makes "why is the distance wrong" harder to answer.
            if not bound[role]:
                bound[role] = topic

        rotation_only = (
            (bool(self._descriptor)
             and self._config.vx_max <= 0 and self._config.vy_max <= 0
             and (self._config.wy_max > 0 or self._config.wz_max > 0))
            or (not self._descriptor and bool(self._head_descriptor))
        )
        missing = []
        if not bound["objects"] and not (bound["navigation_map"] and bound["depth_map"]):
            missing.append("vop 的检测结果，或地点导航所需的地图与完整深度图")
        if not rotation_only and not bound["depth_map"] and not bound["depth_summary"]:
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

        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        qos = _sensor_qos()
        if bound["depth_map"]:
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
                node.create_subscription(
                    selected, topic, lambda msg: self._on_depth_map(msg, node=node), qos,
                    **_cb_kwargs(_new_callback_group(node)),
                )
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
        if bound["depth_map"]:
            vendor = camera_mod.for_topic(declarations, bound["depth_map"]).get("vendor")
            mount = camera_mod.mount_topic(vendor) if isinstance(vendor, dict) else None
            if mount:
                bound["body_mount"] = mount
                node.create_subscription(
                    String, mount, lambda m: self._on_string("body_mount", m, node=node),
                    _sensor_qos(depth=_DEPTH_PAIR_HISTORY),
                    **_cb_kwargs(_new_callback_group(node)),
                )
        if bound["image"]:
            # Kept as bytes and decoded only when a frame is drawn: the camera
            # runs at 15 fps and the overlay at 5, so decoding on arrival would
            # spend two thirds of the work on frames nobody looks at.
            node.create_subscription(
                CompressedImage, bound["image"], self._on_image, qos,
                **_cb_kwargs(_new_callback_group(node)),
            )
        obs_group = _new_callback_group(node)
        for role in ("objects", "depth_summary", "odom"):
            # A summary has its own receipt time and cannot refresh a wired depth map.
            if role == "depth_summary" and bound["depth_map"]:
                continue
            if bound[role]:
                node.create_subscription(
                    String, bound[role],
                    lambda message, r=role: self._on_string(r, message, node=node), qos,
                    **_cb_kwargs(obs_group),
                )
        for role in ("map_pose", "navigation_map"):
            if bound[role]:
                from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

                durability = (DurabilityPolicy.TRANSIENT_LOCAL if role == "navigation_map"
                              else DurabilityPolicy.VOLATILE)
                depth = 8 if role == "navigation_map" else 1
                profile = QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=durability, history=HistoryPolicy.KEEP_LAST)
                node.create_subscription(String, bound[role],
                                         lambda msg, r=role: self._on_map_input(r, msg, node), profile,
                                         **_cb_kwargs(obs_group))
        if bound["lidar"]:
            lidar_topic = bound["lidar"]
            if isinstance(scan_info, dict) and isinstance(scan_info.get(lidar_topic), dict):
                self._lidar_scan_interface = dict(scan_info[lidar_topic])
            from std_msgs.msg import UInt8MultiArray
            node.create_subscription(
                UInt8MultiArray, lidar_topic,
                lambda message: self._on_lidar_pointcloud(message, node=node), qos,
                **_cb_kwargs(obs_group),
            )
        return bound, ""

    def _role_of(self, topic: str) -> str:
        """角色，纯按话题名。认不出返回 ''。"""
        for suffix, role in self._ROLE_SUFFIXES:
            if topic.endswith(suffix):
                return role
        return ""

    def _role_from_graph(self, node, topic: str):
        """兜底：名字认不出时问 ROS 图。返回 (role, hint)。

        到这里才看发布者是合理的 —— 名字已经没能给出答案，图是仅剩的线索。
        """
        types = dict(node.get_topic_names_and_types()).get(topic) or []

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
        if any(n.endswith("UInt8MultiArray") for n in types):
            if any(k in topic_lower for k in ("laser", "lidar", "scan")):
                return "lidar", ""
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

    def _store_lidar_scan(self, pts, meta, now: int):
        """Store parsed LiDAR obstacles under `self._obs_lock`, without hiding close sparse returns."""
        far = meta.get("far_returns")
        total_pts = len(pts) + (len(far) if far is not None else 0)
        recent_prev = (
            self._lidar_points is not None
            and self._lidar_ms > 0
            and (now - self._lidar_ms) < min(self._config.max_lidar_age_ms, 500)
        )
        if total_pts < 6 and recent_prev:
            # Never suppress newly observed near-field obstacles on a sparse scan:
            # merge them conservatively with the retained scan while keeping the
            # previous scan's timestamp so a dead scanner still expires naturally.
            if len(pts):
                import numpy as np
                self._lidar_points = (
                    np.vstack((self._lidar_points, pts))
                    if len(self._lidar_points) else pts
                )
            return
        self._lidar_points = pts
        self._lidar_meta = meta
        self._lidar_ms = now

    def _on_lidar_pointcloud(self, message, *, node=None):
        """Receive Motus `sensor/pointcloud` UInt8MultiArray bytes from a LiDAR card."""
        try:
            raw = bytes(message.data)
        except Exception:                                     # noqa: BLE001
            return
        pts, meta = lidar_mod.parse_pointcloud(raw, scan_interface=self._lidar_scan_interface)
        now = int(time.time() * 1000)
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            self._store_lidar_scan(pts, meta, now)

    def _on_string(self, role, message, *, node=None):
        if role == "body_mount" and self._static_depth_mount is not None:
            return
        try:
            payload = json.loads(message.data)
        except Exception:                                     # noqa: BLE001
            return          # one bad frame must not take the stream down
        if not isinstance(payload, dict):
            return
        now = int(time.time() * 1000)
        paired_received = None
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            if role == "objects":
                self._objects = self._normalise_boxes(payload)
                self._objects_ms = now
                self._recent.append(payload)
            elif role == "depth_summary":
                self._depth_bands = depth_mod.bands_from_summary(payload)
                self._depth_ms = now
            elif role == "body_mount":
                measurement = camera_mod.capture_mount(self._depth_vendor, payload)
                if measurement is not None:
                    stamp_ns, mount, validated = measurement
                    is_static = (self._depth_vendor.get("body_mount") or {}).get("mode") == "static"
                    if is_static:
                        self._depth_mount_validated = validated
                        self._static_depth_mount = mount
                        if self._depth_source_ns is not None:
                            paired_received = self._pair_depth(self._depth_source_ns)
                    else:
                        if payload.get("status") == "unavailable" and (
                                stamp_ns in self._depth_mounts
                                or self._depth_source_ns is not None and stamp_ns < self._depth_source_ns
                                and stamp_ns not in self._depth_frames):
                            return
                        self._depth_mount_validated = validated
                        self._depth_mounts[stamp_ns] = mount
                        self._latest_mount = mount
                        self._latest_mount_recv_ms = now
                        self._latest_mount_ms = (
                            stamp_ns // 10**6
                            if (self._depth_header_host_time and type(stamp_ns) is int and 0 < stamp_ns // 10**6 <= now)
                            else now
                        )
                        paired_received = self._pair_depth(stamp_ns)
                        if len(self._depth_mounts) > 32:
                            # Retain transforms for the eight buffered depth frames.
                            oldest = next(stamp for stamp in self._depth_mounts if stamp not in self._depth_frames)
                            self._depth_mounts.pop(oldest)
            elif role == "odom":
                # All three axes the policy uses, not just `vx`. The stuck
                # detector only ever wanted forward speed, but the tracker
                # compensates its prediction for the robot's whole twist —
                # yaw most of all, since on a legged chassis turning is what
                # moves a target across the frame fastest.
                #
                # `axis_of` returns None for an unmeasured axis rather than
                # 0.0, and both consumers depend on the difference: a robot
                # that cannot answer "am I moving" must not look stopped, and
                # one that cannot answer "am I turning" must not have its own
                # rotation assumed to be zero.
                self._odom = {axis: odom_mod.axis_of(payload, axis)
                              for axis in ("vx", "vy", "wz")}
                stamp = payload.get("stamp_ms")
                if self._odom_interface:
                    # A declared interface makes stamp_ms authoritative. An
                    # absent/non-finite stamp is not silently upgraded to a
                    # fresh receipt-time sample, because the declared maximum
                    # measurement delay would then be meaningless.
                    if (isinstance(stamp, (int, float))
                            and not isinstance(stamp, bool)
                            and math.isfinite(stamp)):
                        self._odom_ms = int(stamp)
                    else:
                        self._odom_ms = 0
                else:
                    # Backwards compatibility for old producers whose timing
                    # contract predates stamp_source.
                    self._odom_ms = now
                if (0 < self._odom_ms <= now
                        and (not self._motion_samples or self._motion_samples[-1][0] < self._odom_ms)):
                    vx, vy, wz = (self._odom[k] for k in ("vx", "vy", "wz"))
                    # The experiment commands a differential body twist.
                    twist = (vx, vy if vy is not None else 0., wz)
                    if not all(v is not None and math.isfinite(v) for v in twist):
                        twist = None
                    self._motion_samples.append((self._odom_ms, twist))

        if paired_received is not None:
            self._resume_on_depth_pair(paired_received)

    def _on_image(self, message):
        """The raw camera frame, kept compressed until something draws it."""
        with self._obs_lock:
            self._image_jpeg = bytes(message.data)
            self._image_ms = int(time.time() * 1000)

    def _pair_depth(self, source_ns):
        frame = self._depth_frames.get(source_ns)
        mount = (self._static_depth_mount
                 if self._static_depth_mount is not None
                 else self._depth_mounts.get(source_ns))
        if frame is not None and mount is not None and (
                self._paired_depth is None or self._paired_depth[0] < source_ns):
            self._paired_depth = source_ns, *frame, mount
            if isinstance(frame[0], (bytes, bytearray)):
                self._depth_decode_event.set()
            return frame[1]  # First local receipt of this depth frame.
        return None

    def _resume_on_depth_pair(self, received_ms):
        # A delayed transform can complete a valid pair between timer ticks.
        # Re-run the normal decision once, including the newest raw-depth veto.
        with self._lock:
            if (self._timer is None or not self._running or self._paused
                    or self._last_decision is None
                    or self._last_decision.reason != policy_mod.WAITING_FOR_DEPTH_MOUNT):
                return
            # A due timer can already be queued on this callback group.
            if self._timer.is_ready():
                return
            now = time.time()
            last_send = self._published_until_s - self._ttl_ms / 1000.
            if now - last_send < 1. / self._rate_hz:
                return
            depth_age = self._config.max_depth_age_ms or self._config.max_obs_age_ms
            if not 0 <= int(now * 1000) - received_ms <= depth_age:
                return
            before = self._published
            self._tick()
            if self._published != before:
                self._timer.reset()

    def _set_depth_map(self, depth, *, received_ms=None, source_ms=None, source_ns=None,
                       capture_ms=None, frame_id=None, node=None):
        if received_ms is None:
            received_ms = int(time.time() * 1000)
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            if (source_ms is not None and self._depth_source_ms is not None
                    and source_ms <= self._depth_source_ms):
                return
            self._depth_map = depth
            self._view_depth_map = depth
            self._depth_raw = None
            self._depth_bands = depth_mod.nearest_by_band(depth)
            self._depth_ms = received_ms
            self._depth_source_ms = source_ms
            self._depth_source_ns = source_ns
            self._depth_capture_ms = capture_ms if capture_ms is not None else source_ms
            self._depth_frame_id = frame_id or self._depth_vendor.get("frame_id")
            if source_ns is not None and camera_mod.mount_topic(self._depth_vendor):
                self._depth_frames[source_ns] = (depth, received_ms, self._depth_frame_id)
                if len(self._depth_frames) > _DEPTH_PAIR_HISTORY:
                    self._depth_frames.pop(next(iter(self._depth_frames)))
                paired_received = self._pair_depth(source_ns)
            else:
                paired_received = None
        if paired_received is not None:
            self._resume_on_depth_pair(paired_received)

    def _resolve_depth(self):
        """Decode the latest compressed depth frame on demand, outside `_obs_lock`."""
        with self._obs_lock:
            raw = self._depth_raw if self._depth_map is None else None
            raw_ns = self._depth_source_ns
            paired = self._paired_depth
            paired_raw = (paired[1] if paired is not None
                          and isinstance(paired[1], (bytes, bytearray)) else None)
            paired_ns = paired[0] if paired_raw is not None else None
        if raw is not None:
            try:
                decoded = depth_mod.decode(raw)
                bands = depth_mod.nearest_by_band(decoded)
            except depth_mod.DepthError as error:
                with self._obs_lock:
                    if self._depth_raw is raw:
                        self._depth_raw = None
                        self._depth_ms = 0
                with self._lock:
                    self._last_error = f"深度图解码失败：{error}"
            else:
                with self._obs_lock:
                    if self._depth_raw is raw:
                        self._depth_map = decoded
                        self._view_depth_map = decoded
                        self._depth_bands = bands
                        self._depth_raw = None
                    if raw_ns is not None and raw_ns in self._depth_frames and self._depth_frames[raw_ns][0] is raw:
                        _, rec_ms, fid = self._depth_frames[raw_ns]
                        self._depth_frames[raw_ns] = (decoded, rec_ms, fid)
                    if self._paired_depth is not None and self._paired_depth[1] is raw:
                        p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                        self._paired_depth = (p_ns, decoded, p_rec, p_fid, p_mount)
                        if paired_raw is raw:
                            paired_raw = None
        if paired_raw is not None:
            try:
                decoded = depth_mod.decode(paired_raw)
            except depth_mod.DepthError:
                with self._obs_lock:
                    if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                        self._paired_depth = None
            else:
                with self._obs_lock:
                    if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                        p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                        self._paired_depth = (p_ns, decoded, p_rec, p_fid, p_mount)
                    if paired_ns is not None and paired_ns in self._depth_frames and self._depth_frames[paired_ns][0] is paired_raw:
                        _, rec_ms, fid = self._depth_frames[paired_ns]
                        self._depth_frames[paired_ns] = (decoded, rec_ms, fid)

    def _depth_decode_worker(self):
        """Decode compressed depth frames off the 10 Hz `_tick()` timer thread."""
        while not self._depth_decode_stop.is_set():
            self._depth_decode_event.wait(timeout=0.5)
            self._depth_decode_event.clear()
            if self._depth_decode_stop.is_set():
                break
            with self._obs_lock:
                pending = self._depth_pending
                self._depth_pending = None
                paired = self._paired_depth
                paired_raw = (paired[1] if paired is not None
                              and isinstance(paired[1], (bytes, bytearray)) else None)
                paired_ns = paired[0] if paired_raw is not None else None
            if pending is not None:
                data, received_ms, source_ms, source_ns, capture_ms, frame_id, node = pending
                try:
                    decoded = depth_mod.decode(data)
                    bands = depth_mod.nearest_by_band(decoded)
                except depth_mod.DepthError as error:
                    with self._lock:
                        self._last_error = f"深度图解码失败：{error}"
                else:
                    with self._obs_lock:
                        if node is None or node is self._node:
                            if not (source_ms is not None and self._depth_source_ms is not None
                                    and source_ms < self._depth_source_ms):
                                self._depth_map = decoded
                                self._view_depth_map = decoded
                                self._depth_bands = bands
                                self._depth_raw = None
                                self._depth_ms = received_ms
                                self._depth_source_ms = source_ms
                                self._depth_source_ns = source_ns
                                self._depth_capture_ms = capture_ms if capture_ms is not None else source_ms
                                self._depth_frame_id = frame_id
                            if source_ns is not None and source_ns in self._depth_frames and self._depth_frames[source_ns][0] is data:
                                _, rec_ms, fid = self._depth_frames[source_ns]
                                self._depth_frames[source_ns] = (decoded, rec_ms, fid)
                            if self._paired_depth is not None and self._paired_depth[1] is data:
                                p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                                self._paired_depth = (p_ns, decoded, p_rec, p_fid, p_mount)
                                if paired_raw is data:
                                    paired_raw = None
            if paired_raw is not None:
                try:
                    decoded_p = depth_mod.decode(paired_raw)
                except depth_mod.DepthError:
                    with self._obs_lock:
                        if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                            self._paired_depth = None
                else:
                    with self._obs_lock:
                        if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                            p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                            self._paired_depth = (p_ns, decoded_p, p_rec, p_fid, p_mount)
                        if paired_ns is not None and paired_ns in self._depth_frames and self._depth_frames[paired_ns][0] is paired_raw:
                            _, rec_ms, fid = self._depth_frames[paired_ns]
                            self._depth_frames[paired_ns] = (decoded_p, rec_ms, fid)

    def _on_depth_map(self, message, *, node=None):
        """Store compressed depth bytes in the ROS callback; decode asynchronously when worker is live."""
        received_ms = int(time.time() * 1000)
        data = bytes(getattr(message, "data", b"") or b"")
        if not data:
            return
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        sec, nsec = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
        source_ms = source_ns = capture_ms = None
        if type(sec) is int and sec >= 0 and type(nsec) is int and 0 <= nsec < 10**9 and (sec or nsec):
            ns = sec * 10**9 + nsec
            capture_ms = ns / 1e6
            if self._depth_header_host_time and 0 < ns // 10**6 <= received_ms:
                source_ms, source_ns = ns // 10**6, ns
        frame_id = getattr(header, "frame_id", None) or self._depth_vendor.get("frame_id")
        worker = self._depth_decode_thread
        if worker is not None and worker.is_alive():
            paired_received = None
            with self._obs_lock:
                if node is not None and node is not self._node:
                    return
                if (source_ms is not None and self._depth_source_ms is not None
                        and source_ms <= self._depth_source_ms):
                    return
                self._depth_pending = (data, received_ms, source_ms, source_ns, capture_ms, frame_id, node)
                # Always register every depth frame for body_mount timestamp pairing
                # so skipped intermediate frames never starve _paired_depth freshness.
                if source_ns is not None and camera_mod.mount_topic(self._depth_vendor):
                    self._depth_frames[source_ns] = (data, received_ms, frame_id)
                    if len(self._depth_frames) > _DEPTH_PAIR_HISTORY:
                        self._depth_frames.pop(next(iter(self._depth_frames)))
                    paired_received = self._pair_depth(source_ns)
            self._depth_decode_event.set()
            if paired_received is not None:
                self._resume_on_depth_pair(paired_received)
            return
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            if (source_ms is not None and self._depth_source_ms is not None
                    and source_ms <= self._depth_source_ms):
                return
            self._depth_raw = data
            self._depth_map = None
            self._depth_bands = {}
            self._depth_ms = received_ms
            self._depth_source_ms = source_ms
            self._depth_source_ns = source_ns
            self._depth_capture_ms = capture_ms if capture_ms is not None else source_ms
            self._depth_frame_id = frame_id
            if source_ns is not None and camera_mod.mount_topic(self._depth_vendor):
                self._depth_frames[source_ns] = (data, received_ms, self._depth_frame_id)
                if len(self._depth_frames) > _DEPTH_PAIR_HISTORY:
                    self._depth_frames.pop(next(iter(self._depth_frames)))
                paired_received = self._pair_depth(source_ns)
            else:
                paired_received = None
        if paired_received is not None:
            self._resume_on_depth_pair(paired_received)
    def _open_publisher(self):
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        node = Node(f"navi_{abs(hash(self._topic)) % 100000}")
        with self._lock:
            self._node = node
        self._publisher = node.create_publisher(String, self._topic, 10)
        self._head_publisher = node.create_publisher(String, self._head_topic, 10)
        self._depth_decode_stop = threading.Event()
        self._depth_decode_event.clear()
        self._depth_decode_thread = threading.Thread(
            target=self._depth_decode_worker, daemon=True, name="navi_depth_decode",
        )
        self._depth_decode_thread.start()
        if self._view_hz > 0:
            self._view_failed = False
            self._view_publisher = node.create_publisher(
                CompressedImage, self._view_topic, 2)
            self._view_queue = queue.Queue(maxsize=1)
            self._view_stop = threading.Event()
            self._view_thread = threading.Thread(
                target=self._view_worker, args=(self._view_queue, self._view_stop, self._view_publisher),
                daemon=True, name="navi_view")
            self._view_thread.start()

    def _activate_node(self):
        """Start the ROS timer and add the node to the executor after full setup."""
        if (self._node is None or self._executor is None
                or not hasattr(self._node, "create_timer")
                or not hasattr(self._executor, "add_node")):
            return
        if self._timer is None:
            self._timer = self._node.create_timer(
                1.0 / max(self._rate_hz, 0.1), self._tick,
                **_cb_kwargs(_new_callback_group(self._node)),
            )
        self._executor.add_node(self._node)

    # ── the loop ─────────────────────────────────────────────────────────────

    def _fresh_odom(self, now_ms):
        with self._obs_lock:
            max_age = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
            return self._odom if 0 <= now_ms - self._odom_ms <= max_age else None

    def observation(self):
        """The three inputs, with anything stale replaced by None.

        Staleness is checked here rather than in the policy so that "too old"
        and "never arrived" are the same thing to the decision — both mean the
        card cannot see, and both must stop the robot.
        """
        for attempt in range(3):
            self._resolve_depth()
            now = int(time.time() * 1000)
            max_age = self._config.max_obs_age_ms
            with self._obs_lock:
                if attempt < 2 and self._depth_map is None and self._depth_raw is not None:
                    continue
                objects = self._objects if now - self._objects_ms <= max_age else None
                feedback_age = self._odom_max_age_ms
                feedback_age = min(feedback_age, self._config.max_feedback_gap_ms)
                depth_age = self._config.max_depth_age_ms or max_age
                registered_age = max(depth_age, 1050) if self._config.max_depth_age_ms is None else depth_age
                fresh_verified_lidar = (
                    self._lidar_points is not None
                    and 0 <= now - self._lidar_ms <= self._config.max_lidar_age_ms
                    and bool(self._lidar_meta.get("verified_mount"))
                )
                bridge_age = max(registered_age, 1500) if fresh_verified_lidar else registered_age
                lidar_only_bridge_age = max(bridge_age, 5000) if fresh_verified_lidar else bridge_age
                fresh_depth = (self._depth_ms > 0 and self._depth_raw is None
                               and now - self._depth_ms <= bridge_age)
                depth = ({"map": self._depth_map, "bands": dict(self._depth_bands)}
                         if fresh_depth else None)
                if depth is not None:
                    stamp = self._depth_source_ms or self._depth_ms
                    # Receipt freshness is checked above. Check transport age
                    # when the frame arrived, and enforce total capture-to-now age
                    # when the depth header uses host wall-clock time so outgoing
                    # commands never exceed downstream staleness gates.
                    if self._depth_ms - stamp > REACTIVE_DEPTH_MAX_TRANSPORT_MS:
                        depth = None
                    else:
                        delta = odom_mod.planar_delta(self._motion_samples, stamp, now, feedback_age)
                        # Uncompensated depth and head-mounted RGB-D (body_mount)
                        # must satisfy total capture-to-now age <= registered_age
                        # so outgoing commands stay below downstream staleness gates.
                        # Estimated (pending real-robot calibration): when fresh verified
                        # 360-deg LiDAR is online, bridge brief depth drops up to 1000 ms
                        # while flagging depth_stale_lidar_guard so policy caps speed
                        # instead of triggering an abrupt BLIND brake.
                        host_aged = self._depth_header_host_time and (delta is None or self._depth_mount_required)
                        stale_beyond_normal = ((now - self._depth_ms > depth_age and delta is None)
                                               or (host_aged and now - stamp > registered_age))
                        stale_beyond_bridge = ((now - self._depth_ms > bridge_age and delta is None)
                                               or (host_aged and now - stamp > bridge_age))
                        if stale_beyond_bridge or (stale_beyond_normal and not fresh_verified_lidar):
                            depth = None
                        else:
                            if stale_beyond_normal or now - self._depth_ms > registered_age:
                                depth["depth_stale_lidar_guard"] = True
                            depth["frame_id"] = self._depth_frame_id
                            depth["capture_ms"] = self._depth_capture_ms
                            depth["received_ms"] = self._depth_ms
                            depth["age_ms"] = now - self._depth_ms
                            depth["source_ms"] = self._depth_source_ms
                            depth["body_mount_required"] = self._depth_mount_required
                            depth["body_from_optical"] = (
                                self._static_depth_mount
                                if self._static_depth_mount is not None
                                else self._depth_mounts.get(self._depth_source_ns)
                            )
                            depth["planar_delta"] = delta
                            if depth["body_from_optical"] is None and self._paired_depth is not None:
                                paired_ns, paired_map, paired_received, paired_frame_id, mount = self._paired_depth
                                paired_ms = paired_ns // 10**6
                                if (not isinstance(paired_map, (bytes, bytearray))
                                        and now - paired_received <= bridge_age
                                        and paired_received - paired_ms <= REACTIVE_DEPTH_MAX_TRANSPORT_MS):
                                    p_delta = odom_mod.planar_delta(self._motion_samples, paired_ms, now, feedback_age)
                                    if p_delta is not None:
                                        depth.update(paired_map=paired_map, body_from_optical=mount,
                                                     planar_delta=p_delta, paired_received_ms=paired_received,
                                                     paired_source_ms=paired_ms, paired_frame_id=paired_frame_id)
                odom_age = now - self._odom_ms
                odom = (self._odom
                        if 0 <= odom_age <= feedback_age else None)
                if (self._latest_mount is not None
                        and 0 <= now - self._latest_mount_recv_ms <= max_age):
                    if depth is None:
                        depth = {"map": None, "bands": {}}
                    depth["head_from_optical"] = self._latest_mount
                    depth["head_mount_ms"] = self._latest_mount_ms
                if (self._lidar_points is not None
                        and 0 <= now - self._lidar_ms <= self._config.max_lidar_age_ms):
                    lpts = self._lidar_points
                    ldelta = odom_mod.planar_delta(
                        self._motion_samples, self._lidar_ms, now, feedback_age)
                    if ldelta is not None and len(lpts):
                        lpts = reactive_mod.register_depth(lpts, ldelta)
                    if depth is None:
                        depth = {"map": None, "bands": {}}
                    depth["lidar_points"] = lpts
                    far = self._lidar_meta.get("far_returns")
                    if far is not None and len(far):
                        depth["lidar_far_returns"] = (
                            reactive_mod.register_depth(far, ldelta) if ldelta is not None else far
                        )
                    depth["lidar_verified_mount"] = bool(
                        self._lidar_meta.get("verified_mount"))
                    if (depth.get("map") is None and not depth.get("bands")
                            and fresh_verified_lidar
                            and self._depth_ms > 0
                            and 0 <= now - self._depth_ms <= lidar_only_bridge_age):
                        depth["depth_stale_lidar_guard"] = True
                        depth["age_ms"] = now - self._depth_ms
                return objects, depth, odom
        return None, None, None

    def next_command(self):
        """One tick of the policy, as a message or None.

        Public and ROS-free so the whole decision path — including the sequence
        numbers and the two timestamps — is testable without a node.
        """
        with self._lock:
            return self._next_command()

    def _next_command(self, publisher=None, *, override=None):
        now = time.time()
        dt = (now - self._last_tick) if self._last_tick else 1.0 / self._rate_hz
        self._last_tick = now
        live = publisher is not None
        inactive_s = dt
        if live:
            # The preceding packet can cover part of this tracker interval,
            # even when its replacement failed or depth went silent.
            if any(self._published_twist):
                inactive_s = min(max(0., dt), max(0., now - self._published_until_s))
            fraction = 1. - inactive_s / dt if dt > 0. else 0.
            self._state.commanded = tuple(v * fraction for v in self._published_twist)
        prev_near_goal = None
        if override is not None:
            # An explicit brake must work even when the sensor path has failed.
            objects, depth, odom = [], None, None
            decision = override
        else:
            objects, depth, odom = self.observation()
            if self._place_route:
                prev_near_goal = (self._place_route.near_goal_best_m,
                                  self._place_route.near_goal_stall_s)
                decision = self._place_decision(depth, odom, now, dt)
                if not live:
                    decision = policy_mod.account_command(decision, self._state, self._config,
                                                          0. if self._place_route.recovery else dt)
            elif (self._state.rotate_deadline is not None
                    and time.monotonic() >= self._state.rotate_deadline
                    and not self._state.failed_reason and not self._state.arrived):
                self._state.failed_reason = "单次对准超时"
                decision = policy_mod.Decision([0.0] * ACTION_DIM, policy_mod.FAILED, self._state.failed_reason)
            else:
                decide = policy_mod.decide_command if live else policy_mod.step
                decision = decide(detections=objects, depth=depth, odom=odom, config=self._config,
                                  state=self._state, dt=dt, control_limits=self._descriptor.get("limits"))
        pending = self._state.pending_stop
        if (live and pending is not None and override is None and decision.status != policy_mod.ARRIVED
                and (not self._place_route or decision.publishes and any(decision.values))):
            if self._place_route and pending.status == policy_mod.ARRIVED:
                decision = policy_mod.Decision([0.] * ACTION_DIM, policy_mod.BLIND, "重新确认到达地点")
            else:
                decision = pending
        message = None
        if decision.publishes:
            try:
                pre_status = decision.status
                message = self._message_for(decision, depth, now if self._place_route else time.time())
                if (self._place_route and prev_near_goal is not None
                        and pre_status != policy_mod.BLIND
                        and decision.status == policy_mod.BLIND
                        and not self._place_route.recovery):
                    # Freshness-guard brake waiting for fresh map_pose/depth:
                    # do not charge near_goal_stall_s on this tick.
                    (self._place_route.near_goal_best_m,
                     self._place_route.near_goal_stall_s) = prev_near_goal
                if publisher is not None:
                    from std_msgs.msg import String
                    payload = String()
                    payload.data = json.dumps(message, ensure_ascii=False)
                    publisher.publish(payload)
                    self._published += 1
            except Exception as error:
                if not live:
                    raise
                self._last_error = f"{type(error).__name__}: {error}"
                self._publish_failures += 1
                if self._publish_failures == 1 or self._publish_failures % 100 == 0:
                    log.warning("navi publish failed (count=%d): %s",
                                self._publish_failures, error)
                if not any(decision.values):
                    self._state.pending_stop = decision
                self._state.arrived = False
                decision = replace(decision, values=None, status="publish_failed",
                                   reason=f"ROS 发布失败：{self._last_error}")
                message = None
            else:
                if self._publish_failures:
                    log.info("navi publish recovered after %d consecutive failures",
                             self._publish_failures)
                    self._publish_failures = 0
                if live:
                    values = message["values"]
                    self._published_twist = (values[0], values[1], values[5])
                    sent_at = message["stamp_ms"] / 1000. if self._place_route is not None else now
                    self._limited_twists, self._uncertain_step = self._limiter_transition(
                        self._published_twist, sent_at, message["ttl_ms"])
                    # A shorter delivery TTL vetoes a late packet at the sink.
                    # An already-applied twist can keep moving until braked.
                    self._published_until_s = (message["stamp_ms"] + self._ttl_ms) / 1000.
                    self._state.pending_stop = None
                    self._state.arrived = decision.status == policy_mod.ARRIVED
        if override is not None and self._place_route:
            # An immediate brake splits the timer interval. Account for the
            # motion preceding it after the zero packet has been attempted.
            policy_mod.advance_avoidance(self._fresh_odom(int(now * 1000)), self._state,
                                         self._config, dt, place=True)
        rotating = self._state.mode == "rotate"
        if rotating:
            head_ok = self._step_head(decision=decision, detections=objects, depth=depth,
                                      odom=odom, now=time.time(), dt=dt, live=live)
            if not head_ok:
                if decision.status in (policy_mod.ARRIVED, policy_mod.FAILED):
                    self._state.pending_stop = decision
                    self._state.arrived = False
                decision = replace(decision, status="publish_failed", head_values=None,
                                   reason="头部指令发布失败")
        if live:
            # Waiting for map localization is recoverable on the same place action.
            elapsed = dt if message is not None else inactive_s
            if self._place_route and self._place_route.recovery:
                elapsed = 0.
            decision = policy_mod.account_command(decision, self._state, self._config, elapsed)
            if message is None and time.time() < self._published_until_s:
                self._state.commanded = self._published_twist
            if decision.status == policy_mod.FAILED:
                if self._place_route and message is None and self._state.pending_stop:
                    decision = replace(decision, status="publish_failed")
                else:
                    self._state.pending_stop = None
                if message is not None:
                    decision.values = message["values"]
        self._last_decision = decision
        if not rotating:
            self._step_head(decision=decision, detections=objects, depth=depth,
                            odom=odom, now=time.time(), dt=dt, live=live)
        return message

    def _step_head(self, *, decision, detections, depth, now: float, dt: float,
                   live: bool, odom=None) -> bool:
        if self._config.head_wz_max <= 0.0 and self._config.head_wy_max <= 0.0:
            self._last_head_decision = None
            self._last_head_message = None
            return True
        place_route = getattr(self, "_place_route", None)
        reloc_since = getattr(self, "_reloc_lost_since", None)
        relocalizing = (
            self._navigation_map is not None
            and isinstance(self._map_pose, dict)
            and self._map_pose.get("status") in ("searching", "lost")
            and reloc_since is not None
            and (time.monotonic() - reloc_since) >= 2.5
        )
        head_dec = policy_mod.head_command(
            decision=decision, detections=detections, depth=depth,
            config=self._config, state=self._state, dt=dt, odom=odom,
            place_mode=place_route is not None,
            goal_distance_m=place_route.last_goal_dist_m if place_route is not None else None,
            route_yaw_error_rad=place_route.last_yaw_err_rad if place_route is not None else None,
            relocalizing=relocalizing,
        )
        self._last_head_decision = head_dec
        if not head_dec.publishes:
            self._last_head_message = None
            return True
        now_ms = int(now * 1000)
        obs_ms = self._objects_ms or now_ms
        if not any(head_dec.values):
            obs_ms = now_ms
        elif head_dec.mode in ("recenter", "scan") and (depth or {}).get("head_mount_ms"):
            hms = int(depth["head_mount_ms"])
            obs_ms = hms if 0 <= now_ms - hms <= 250 else now_ms
        elif head_dec.mode == "recenter" and (depth or {}).get("body_from_optical") is not None:
            # Recentring uses the camera pose even when VOP has stopped.
            obs_ms = depth.get("paired_received_ms") or depth.get("received_ms") or obs_ms
            if self._depth_header_host_time:
                obs_ms = depth.get("paired_source_ms") or depth.get("source_ms") or obs_ms
        self._head_seq += 1
        head_msg = build_message(
            seq=self._head_seq,
            values=head_dec.values,
            mode=CONTROL_MODE,
            dof=ACTION_DIM,
            source=f"mcp__actucore__{self.PREFIX}_head",
            stamp_ms=now_ms,
            obs_stamp_ms=obs_ms,
            ttl_ms=self._head_ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
        )
        if self._head_seq % _DESCRIPTOR_EVERY == 1:
            head_msg["control_interface"] = self._head_descriptor or {
                "control_interface": negotiate.SCHEMA,
                "mode": CONTROL_MODE,
                "dof": ACTION_DIM,
                "joint_names": list(TWIST_AXES),
            }
        self._last_head_message = head_msg
        if live:
            if self._head_publisher is None:
                return False
            try:
                from std_msgs.msg import String
                payload = String()
                payload.data = json.dumps(head_msg, ensure_ascii=False)
                self._head_publisher.publish(payload)
                self._head_published += 1
                if self._head_publish_failures:
                    log.info("navi head_cmd publish recovered after %d consecutive failures",
                             self._head_publish_failures)
                    self._head_publish_failures = 0
            except Exception as error:                        # noqa: BLE001
                self._head_publish_failures += 1
                if self._head_publish_failures == 1 or self._head_publish_failures % 100 == 0:
                    log.warning("navi head_cmd publish failed (%d consecutive): %s",
                                self._head_publish_failures, error)
                return False
        return True

    def _safety_observation_ms(self, depth, now_ms, fallback_ms, *, place_route=None):
        lidar_fresh = (
            bool(depth.get("lidar_verified_mount"))
            and self._lidar_ms > 0
            and 0 <= now_ms - int(self._lidar_ms) <= self._config.max_lidar_age_ms
        )
        if depth.get("depth_stale_lidar_guard") and self._lidar_ms and (not place_route or depth.get("map") is None):
            depth_ms = int(self._lidar_ms)
        else:
            source_ms = depth.get("paired_source_ms") or depth.get("source_ms")
            recv_ms = depth.get("paired_received_ms", depth.get("received_ms", fallback_ms))
            if (self._depth_header_host_time
                    and isinstance(source_ms, (int, float))
                    and (depth.get("planar_delta") is None or self._depth_mount_required)):
                depth_ms = int(source_ms)
            else:
                depth_ms = recv_ms
        # Unified multi-sensor freshness contract: when verified 360-deg
        # LiDAR is actively guarding the chassis, use the freshest
        # collision-safety timestamp (max of depth and LiDAR) and do not
        # let a transient 600-900 ms visual/VOP socket-bridge hiccup trip
        # downstream loco_servo's 600 ms hard-brake watchdog.
        safety_ms = max(int(depth_ms), int(self._lidar_ms)) if lidar_fresh else int(depth_ms)
        return safety_ms, lidar_fresh

    def _place_freshness_deadlines(self, safety_ms, lidar_fresh):
        match_ms = self._map_pose["last_match_stamp_ms"]
        pose_ms = self._map_pose.get("stamp_ms") or match_ms
        obs_ms = (
            safety_ms
            if lidar_fresh
            else min(self._map_pose_received_ms, safety_ms)
        )
        pose_age = self._map_pose.get("pose_age_ms")
        match_age = self._map_pose.get("match_age_ms")
        if type(pose_age) is int and type(match_age) is int and pose_age >= 0 and match_age >= 0:
            pose_max_age_ms, match_max_age_ms = self._map_pose_age_limits(monotonic_ages=True)
            match_deadline = min(
                self._map_pose_received_ms + (match_max_age_ms - match_age),
                self._map_pose_received_ms + (pose_max_age_ms - pose_age),
                self._map_pose_received_ms + pose_max_age_ms,
            )
        else:
            pose_max_age_ms, match_max_age_ms = self._map_pose_age_limits(monotonic_ages=False)
            match_deadline = min(
                match_ms + match_max_age_ms,
                pose_ms + pose_max_age_ms,
                self._map_pose_received_ms + int(self._config.max_obs_age_ms),
            )
        # Downstream ControlSink drops non-zero motion packets whose
        # (now_ms - obs_stamp_ms) > max_obs_age_ms. Respect the downstream
        # descriptor's declared max_obs_age_ms (works both with and without LiDAR),
        # and also mirror navigate_to's +500 ms allowance when verified LiDAR is fresh.
        desc_max_age = ((self._descriptor or {}).get("rate") or {}).get("max_obs_age_ms")
        sink_budget = int(self._config.max_obs_age_ms)
        if (isinstance(desc_max_age, (int, float))
                and not isinstance(desc_max_age, bool) and desc_max_age > 0):
            sink_budget = max(sink_budget, min(int(desc_max_age), sink_budget + 500))
        elif lidar_fresh:
            sink_budget = sink_budget + 500
        depth_age = (
            int(self._config.max_depth_age_ms)
            if self._config.max_depth_age_ms
            else sink_budget
        ) + (500 if lidar_fresh else 0)
        sink_obs_deadline = obs_ms + sink_budget
        obs_deadline = min(match_deadline, sink_obs_deadline, safety_ms + int(depth_age))
        return obs_ms, match_deadline, obs_deadline

    def _place_min_freshness_ms(self):
        return min(_PLACE_MIN_FRESHNESS_MS, self._ttl_ms, max(1, int(self._config.max_obs_age_ms)))

    def _place_motion_fresh(self, depth, now_ms):
        if not depth or not self._map_pose:
            return False
        safety_ms, lidar_fresh = self._safety_observation_ms(
            depth, now_ms, now_ms, place_route=self._place_route,
        )
        _, _, obs_deadline = self._place_freshness_deadlines(safety_ms, lidar_fresh)
        return (obs_deadline - now_ms) >= self._place_min_freshness_ms()

    def _message_for(self, decision, depth, now):
        place_route = getattr(self, "_place_route", None)
        sent_at = time.time() if place_route else now
        sent_ms = int(sent_at * 1000)
        now_ms = int(now * 1000)
        ttl_ms = self._ttl_ms
        obs_ms = self._objects_ms or sent_ms
        if not any(decision.values):
            obs_ms = sent_ms
        elif self._state.mode != "rotate" and depth:
            safety_ms, lidar_fresh = self._safety_observation_ms(
                depth, now_ms, obs_ms, place_route=place_route,
            )
            track = self._state.tracker.track
            if place_route:
                obs_ms, match_deadline, obs_deadline = self._place_freshness_deadlines(
                    safety_ms, lidar_fresh,
                )
                # Mirror navigate_to: issue the full negotiated TTL from send time
                # as long as the observation remains within its freshness deadline,
                # so normal tick compute jitter never shrinks TTL below one 10 Hz
                # period and triggers spurious downstream watchdog brakes.
                remaining_ms = obs_deadline - sent_ms
                min_fresh_ms = self._place_min_freshness_ms()
                twist = tuple(decision.values[i] for i in (0, 1, 5))
                eff_ttl = min(ttl_ms, remaining_ms)
                steps, _ = self._limiter_transition(twist, now, eff_ttl)
                limiter_ready = steps and self._step_origins(sent_at) == self._step_origins(now)
                if remaining_ms >= min_fresh_ms and sent_at >= now and limiter_ready:
                    ttl_ms = eff_ttl
                else:
                    # Planning itself may consume the final observation budget, or
                    # map_pose may be in a brief >max_obs_age_ms pause within the
                    # 1500 ms lost hysteresis. Emit a clean zero brake with
                    # ordinary TTL and fresh obs_stamp_ms so ControlSink never
                    # drops a stale non-zero packet and triggers watchdog.
                    if sent_ms >= match_deadline or sent_at < now:
                        self._place_lost()
                    decision.values = [0.] * ACTION_DIM
                    decision.status = policy_mod.BLIND
                    decision.reason = ("地点导航的观测或运动指令已过期" if limiter_ready
                                       else "等待确认底盘限幅状态")
                    obs_ms = sent_ms
            elif (decision.status == policy_mod.SEARCHING
                    or self._state.reactive.target_heading is not None
                    or (self._state.reactive.remaining > 0. and (track is None or not track.observed))):
                obs_ms = safety_ms
            elif lidar_fresh and (now_ms - int(obs_ms)) <= self._config.max_obs_age_ms + 500:
                obs_ms = safety_ms
            else:
                obs_ms = min(obs_ms, safety_ms)
        elif self._state.mode != "rotate":
            obs_ms = sent_ms
        return self._command_message(decision.values, sent_at, obs_ms, ttl_ms)

    def _command_message(self, values, now, obs_ms, ttl_ms):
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
            ttl_ms=ttl_ms,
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
        # Every N commands rather than every one: the descriptor is a hundred
        # numbers and a constant — it cannot change after negotiation — so
        # carrying it at 10 Hz would multiply the command stream for nothing.
        # The first command always carries it, so a panel opened at any time has
        # names straight away instead of waiting out a cycle.
        if self._seq % _DESCRIPTOR_EVERY == 1:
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

    def _tick(self):
        with self._lock:
            publisher = self._publisher
            if publisher is None or not self._running or self._paused and self._state.pending_stop is None:
                return
            try:
                self._next_command(publisher, override=self._state.pending_stop if self._paused else None)
                self._maybe_complete()
            except Exception as error:                        # noqa: BLE001
                self._last_error = f"{type(error).__name__}: {error}"
                log.warning("navi tick failed: %s", error)
                return
        # **Before the early return, not after it.** The tick publishes nothing
        # when the decision is to publish nothing — blind, searching, arrived,
        # refused — and those are exactly the moments somebody wants the picture
        # for. Drawing only while commands flow would make the overlay go dark
        # precisely when the robot stops explaining itself.
        self._publish_view()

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
        view_queue = self._view_queue
        if view_queue is None or self._view_hz <= 0:
            return
        now = time.monotonic()
        if now < self._view_next_at:
            return
        self._view_next_at = now + 1.0 / self._view_hz

        track = self._state.tracker.track
        with self._obs_lock:
            age_ms = int(time.time() * 1000) - self._image_ms
            jpeg = (self._image_jpeg
                    if 0 <= age_ms <= self._config.max_obs_age_ms else None)
        snapshot = {
            # Arrays and payloads are *replaced* by their callbacks, never
            # mutated in place, so holding a reference is a safe snapshot.
            "depth_m": self._depth_map if self._depth_map is not None else self._view_depth_map,
            "objects": self._objects,
            "jpeg": jpeg,
            "decision": self._last_decision,
            "track": self._state.tracker.describe(),
            # The scalar, not the Track: that object is mutated in place by the
            # tick and reading it from another thread would tear.
            "bearing": (track.bearing_rad if track is not None
                        else (self._state.rotate_bearing * self._config.half_fov_rad
                              if self._state.rotate_bearing is not None else None)),
            "target": (self._state.target or "").strip().lower(),
            "clearance": self._state.last_clearance,
            "coverage": self._state.last_coverage,
        }
        try:
            view_queue.put_nowait(snapshot)
        except queue.Full:
            try:
                view_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                view_queue.put_nowait(snapshot)
            except queue.Full:
                pass

    def _view_worker(self, view_queue, stop, publisher):
        """Render and publish, off the command tick.

        A failure disables the port and is logged once: the command stream must
        carry on, and a log line per frame from a broken codec would bury it.
        """
        while not stop.is_set():
            try:
                snapshot = view_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                from sensor_msgs.msg import CompressedImage

                from . import view as view_mod

                box, measured = self._box_for(snapshot)
                frame = view_mod.render(
                    depth_m=snapshot["depth_m"],
                    decision=snapshot["decision"],
                    track=snapshot["track"],
                    box=box, measured=measured,
                    clearance=snapshot["clearance"],
                    coverage=snapshot["coverage"],
                    rgb_jpeg=snapshot["jpeg"], blend=self._view_blend,
                    config=self._config)
                message = CompressedImage()
                message.format = "jpeg"
                message.data = view_mod.encode(frame)
                if stop.is_set():
                    return
                publisher.publish(message)
            except Exception as error:                        # noqa: BLE001
                if stop.is_set():
                    return
                if not self._view_failed:
                    self._view_failed = True
                    log.warning("navi view render failed, disabling it: %s",
                                error, exc_info=True)
                return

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
        target = "" if getattr(self, "_place_route", None) is not None else (self._state.target or "").lower()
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
        detector is not seeing the target at all there is simply no box, which
        is itself the thing worth showing.
        """
        payload = snapshot["objects"] or {}
        if getattr(self, "_place_route", None) is not None:
            return None, None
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
            position = obj.get("position") or [0.0, 0.0]
            obj_bearing = float(position[0]) * self._config.half_fov_rad
            gap = abs(obj_bearing - bearing)
            if gap < best_gap:
                best, best_gap, best_obj = box, gap, obj
        if best_obj is None:
            return None, None
        depth_m = snapshot["depth_m"]
        source = ({"map": depth_m, "bands": dict(self._depth_bands)}
                  if depth_m is not None or self._depth_bands else None)
        try:
            measured = policy_mod.target_distance(best_obj, source, self._config)
        except Exception:                                     # noqa: BLE001
            measured = None
        return best, measured

    def _maybe_complete(self):
        """Report the outcome once, on arrival **or** failure.

        Both are answers the caller is owed. Reporting only success is how an
        action that failed sits open until the ACP timeout, holding the barrier
        and telling nobody why.
        """
        decision = self._last_decision
        if decision is None:
            return
        if decision.status == policy_mod.ARRIVED:
            status = "completed"
        elif decision.status == policy_mod.FAILED:
            status = "failed"
        else:
            return

        with self._lock:
            action_id, self._acp_action_id = self._acp_action_id, ""
        if not action_id:
            return

        result = {"status": decision.status, "reason": decision.reason,
                  "target": self._state.target,
                  "distance_m": decision.distance_m}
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
            _urllib.urlopen(request, timeout=_ACP_CALLBACK_TIMEOUT_S, context=context).read()
            log.info("navi ACP %s: %s", status, result.get("reason"))
        except Exception as error:                            # noqa: BLE001
            log.warning("navi ACP callback failed: %s", error)
