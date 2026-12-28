"""The `corridornavi` card — SLAM-free long-corridor and landmark navigation.

Two required inputs (3D LiDAR ``sensor/pointcloud`` and body-frame
``state/odom``), one optional input (``perception/aruco`` ``data/json``), and
two outputs: ``control/velocity`` (``motus.control/1`` twist stream) plus a
human-only 2D bird's-eye diagnostic ``image/jpeg`` view.

Follows the exact ActuCore contract established by ``plugins/navi/plugin.py``:
* ``PREFIX`` has no underscore (``main.py`` routes on ``partition("_")``).
* ``input_topic`` and ``input_topics`` are unioned; inputs are subscribed with
  ``BEST_EFFORT`` sensor QoS so they match every Motus driver publisher.
* Fail-closed startup: refuses to start if required ``sensor/pointcloud`` or
  ``state/odom`` inputs are missing, if upstream declares a 2D scan, if
  neither a verified 3D ``motus.scan/1`` (`scan_info`) nor an explicit
  ``cloud_frame_preset`` is configured, or if downstream ``control_interface``
  is incompatible with ``twist``. Starting without a downstream control card
  is permitted for dry observation of the 2D view and surfaces in ``degraded``.
* ``follow_corridor``, ``turn_in_place``, and ``run_route`` are finite async
  actions declared in ``x-completion`` that mint a unique ``action_id`` and
  deliver exactly one ACP completion callback via ``/api/acp/complete``.
* ``view`` rendering runs on an isolated drop-oldest worker thread so visual
  diagnostics can never stall or crash the 10 Hz control loop.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import ssl
import threading
import time
import urllib.request
import uuid
import zlib
from dataclasses import replace

from ..control_stream import build as build_message
from ..control_stream import negotiate
from . import odom as odom_mod
from . import pointcloud as pc_mod
from . import policy as policy_mod
from . import wall as wall_mod
from .route_store import RouteStore

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/corridornavi/cmd"
CONTROL_MODE = "twist"
ACTION_DIM = 6
TOPIC_FORMAT = "control/velocity"
TWIST_AXES = ["vx", "vy", "vz", "wx", "wy", "wz"]
_DESCRIPTOR_EVERY = 50
_ACP_TIMEOUT_S = 300

# Strictly aligned with `x-action-params.config.params` and `configSchema`.
_RUNTIME_CONFIG_FIELDS = frozenset((
    "cloud_frame_preset",
    "cruise_vx_mps",
    "obstacle_stop_m",
    "use_lateral",
    "default_wall_offset_m",
))


def _new_callback_group(node):
    if not hasattr(node, "default_callback_group"):
        return None
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    return MutuallyExclusiveCallbackGroup()


def _cb_kwargs(group):
    return {"callback_group": group} if group is not None else {}


def _sensor_qos(depth: int = 2):
    """BEST_EFFORT sensor QoS matching Motus driver pointcloud/odom publishers."""
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        durability=DurabilityPolicy.VOLATILE,
    )


def _declared_format(bindings, topic: str) -> str:
    """Extract explicit wire format for `topic` from Agent Core `input_bindings` or `input_formats`."""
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


class CorridorNaviPlugin:
    PREFIX = "corridornavi"  # no underscore — main.py dispatches on partition("_")

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._topic = str(self._cfg.get("topic") or DEFAULT_TOPIC)
        self._view_topic = str(
            self._cfg.get("view_topic") or (self._topic.rsplit("/", 1)[0] + "/view")
        )
        self._view_hz = float(self._cfg.get("view_hz", 5.0))
        self._routes = RouteStore(self._cfg.get("db_path"))

        self._lock = threading.RLock()
        self._obs_lock = threading.RLock()

        self._descriptor: dict = {}
        self._scan_interface: dict = {}
        self._odom_interface: dict = {}
        self._odom_max_age_ms: int = 500
        self._node = None
        self._publisher = None
        self._view_publisher = None
        self._timer = None
        self._running = False
        self._starting = False
        self._stopping = False
        self._start_cancelled = False
        self._paused = False
        self._rate_hz = float(self._cfg.get("rate_hz") or 10.0)
        self._ttl_ms = 200
        self._seq = 0
        self._published = 0
        self._publish_failures = 0
        self._last_error = ""
        self._last_decision: policy_mod.Decision | None = None
        self._last_tick = 0.0
        self._acp_action_id = ""
        self._binding: dict = {}
        self._limit_notes: list[str] = []
        self._odom_notes: list[str] = []

        self._config = self._build_config()
        self._odom_max_age_ms = int(self._config.max_obs_age_ms)
        self._state = policy_mod.State()

        # Latest observations (written on ROS executor thread, read on control tick)
        self._cloud_raw: bytes | None = None
        self._cloud_xyz = None
        self._cloud_ms = 0
        self._cloud_frames = 0
        self._cloud_decode_errors = 0
        self._odom: dict[str, float | None] | None = None
        self._odom_ms = 0
        self._odom_frames = 0
        self._aruco_markers: list[dict] = []
        self._aruco_ms = 0
        self._last_corridor: wall_mod.CorridorObservation | None = None

        # Off-thread diagnostic view worker
        self._view_next_at = 0.0
        self._view_failed = False
        self._view_queue: queue.Queue | None = None
        self._view_thread: threading.Thread | None = None
        self._view_stop = threading.Event()

    def _build_config(self, overrides: dict | None = None) -> policy_mod.Config:
        valid = policy_mod.Config.__dataclass_fields__
        merged = dict(self._cfg)
        if overrides:
            merged.update(overrides)
        kwargs = {k: v for k, v in merged.items() if k in valid}
        if "cloud_frame_preset" in kwargs and kwargs["cloud_frame_preset"] is None:
            kwargs["cloud_frame_preset"] = ""
        return policy_mod.Config(**kwargs)

    # ── MCP tool schema ──────────────────────────────────────────────────────

    def get_tools(self) -> list:
        presets = list(pc_mod.FRAME_PRESETS.keys())
        cfg_defaults = self._build_config()
        return [{
            "name": "corridornavi",
            "type": "processor",
            "multiInstance": False,
            "description": (
                "无 SLAM 长走廊与拓扑地标导航：直接消费 3D 激光点云（sensor/pointcloud）"
                "与机身里程计（state/odom），通过抗玻璃单/双墙实时拟合居中、躯干安全盒"
                "停障、窗口门控拐口/前方端墙与可选 ArUco 锚点执行长走廊多段导航，不依赖"
                "3D SLAM 建图与全局重定位。若上游未声明 motus.scan/1，启动前须显式选择"
                "cloud_frame_preset，并在下游 dry_run=true 下通过 2D 俯视诊断图确认左右"
                "朝向后再解锁运动。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start",
                            "stop",
                            "follow_corridor",
                            "turn_in_place",
                            "run_route",
                            "stop_navigation",
                            "pause",
                            "resume",
                            "save_route",
                            "list_routes",
                            "delete_route",
                            "config",
                            "info",
                        ],
                    },
                    "distance_m": {
                        "type": "number",
                        "minimum": 0.1,
                        "description": "沿走廊行进目标距离（米）",
                    },
                    "wall_mode": {
                        "type": "string",
                        "enum": list(policy_mod.WALL_MODES),
                        "default": "auto",
                        "description": "贴墙模式：auto（玻璃段自动锁实墙，双实墙居中）/ center / left / right",
                    },
                    "target_offset_m": {
                        "type": "number",
                        "minimum": 0.45,
                        "maximum": 2.2,
                        "description": "单侧贴墙目标距墙距离（米）；留空自动锁定起步舒适距墙",
                    },
                    "speed_mps": {
                        "type": "number",
                        "minimum": 0.05,
                        "description": "本段巡航线速度上限（m/s），自动受下游底盘限幅约束",
                    },
                    "stop_on_gap": {
                        "type": "string",
                        "enum": list(policy_mod.GAP_MODES),
                        "default": "none",
                        "description": "是否在侧向拐口提前结束本段：none / left / right",
                    },
                    "gap_window_m": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "拐口触发距离窗口 [min_m, max_m]，窗口外门洞忽略不误触",
                    },
                    "gap_threshold_m": {
                        "type": "number",
                        "default": 2.0,
                        "description": "判定侧向墙面消失/开口的距墙阈值（米）",
                    },
                    "stop_on_front_wall_m": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 3.0,
                        "description": "正前方垂直端墙天然停靠锚点距离（米），适合 T/L 型转角清零误差",
                    },
                    "stop_on_aruco_id": {
                        "type": "integer",
                        "description": "可选 ArUco 标签 ID，识别且距离小于 aruco_stop_m 时精停切段",
                    },
                    "aruco_stop_m": {
                        "type": "number",
                        "default": 1.2,
                        "description": "ArUco 触发距离阈值（米）",
                    },
                    "turn_deg": {
                        "type": "number",
                        "description": "原地转向角度（度，左正右负，范围 ±1°..±360°）",
                    },
                    "turn_rate_rad_s": {
                        "type": "number",
                        "minimum": 0.1,
                        "description": "原地转向最大角速度（rad/s）",
                    },
                    "route_name": {
                        "type": "string",
                        "description": "已保存或待保存的命名走廊路线名称",
                    },
                    "description": {
                        "type": "string",
                        "description": "路线说明（save_route 可选）",
                    },
                    "segments": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "分段列表（每段含 action: follow_corridor|turn_in_place 及对应参数）",
                    },
                    "cloud_frame_preset": {
                        "type": "string",
                        "enum": presets,
                        "description": "点云坐标系预设（G1 选 g1_inverted，Go2 选 go2_renderer，As2W 选 as2w_renderer）",
                    },
                    "cruise_vx_mps": {"type": "number", "minimum": 0.05},
                    "obstacle_stop_m": {"type": "number", "minimum": 0.4},
                    "use_lateral": {"type": "boolean"},
                    "default_wall_offset_m": {"type": "number", "minimum": 0.5, "maximum": 1.8},
                    # Forwarded by agent-core at `start` (not operator-edited).
                    "control_interface": {"type": "object"},
                    "scan_info": {"type": "object"},
                    "odom_interfaces": {"type": "object"},
                },
                "required": ["action"],
                "x-action-params": {
                    "follow_corridor": {
                        "params": [
                            "distance_m",
                            "wall_mode",
                            "target_offset_m",
                            "speed_mps",
                            "stop_on_gap",
                            "gap_window_m",
                            "gap_threshold_m",
                            "stop_on_front_wall_m",
                            "stop_on_aruco_id",
                            "aruco_stop_m",
                        ],
                        "description": (
                            "沿单段走廊无 SLAM 稳步前行。按实时点云贴墙/居中控制航向，"
                            "遇前方障碍三帧防抖停等、清空恢复，绝不倒车。异步返回 action_id。"
                        ),
                    },
                    "turn_in_place": {
                        "params": ["turn_deg", "turn_rate_rad_s"],
                        "description": "按机身里程计 wz 闭环原地转向（左正右负，单位度）。异步返回 action_id。",
                    },
                    "run_route": {
                        "params": ["route_name", "segments"],
                        "description": (
                            "连续执行多段走廊与转向路线（可传已保存的 route_name 或内联 segments 列表）。"
                            "异步返回 action_id（单次 ACP 超时上限 300 s）。"
                        ),
                    },
                    "stop_navigation": {
                        "params": [],
                        "description": "立即停止当前走廊导航并下发一帧显式零速，取消进行中的动作。",
                    },
                    "pause": {"params": [], "description": "暂停当前走廊导航（保留分段与里程进度）"},
                    "resume": {"params": [], "description": "恢复已暂停的走廊导航"},
                    "save_route": {
                        "params": ["route_name", "segments", "description"],
                        "description": "校验并持久化保存命名走廊路线到本机 SQLite。",
                    },
                    "list_routes": {"params": [], "description": "列出所有已保存的走廊路线"},
                    "delete_route": {"params": ["route_name"], "description": "删除指定名称的走廊路线"},
                    "config": {
                        "params": sorted(_RUNTIME_CONFIG_FIELDS),
                        "description": "更新运行时导航参数（仅修改传入字段）。",
                    },
                },
                "x-completion": {
                    "actions": ["follow_corridor", "turn_in_place", "run_route"],
                    "timeout": _ACP_TIMEOUT_S,
                },
                "x-hooks": {
                    "on_interrupt_all": {"action": "stop_navigation"},
                    "on_interrupt_motion": {"action": "stop_navigation"},
                },
                "x-is-dangerous": True,
                "x-resource": ["base"],
            },
            "configSchema": {
                "type": "object",
                "properties": {
                    "cloud_frame_preset": {
                        "type": "string",
                        "enum": ["", *presets],
                        "default": cfg_defaults.cloud_frame_preset,
                        "title": "点云坐标系预设 cloud_frame_preset",
                        "description": (
                            "留空时仅接受带 motus.scan/1 声明的上游；否则须按机型显式选择"
                            "（G1 选 g1_inverted，Go2 选 go2_renderer，As2W 选 as2w_renderer）"
                        ),
                        "scope": "instance",
                    },
                    "rate_hz": {
                        "type": "number",
                        "default": int(self._cfg.get("rate_hz", 10)),
                        "title": "控制频率 rate_hz（Hz）",
                        "description": "指令发布频率，自动受下游底盘 max_hz 夹持",
                        "scope": "instance",
                    },
                    "cruise_vx_mps": {
                        "type": "number",
                        "default": cfg_defaults.cruise_vx_mps,
                        "title": "巡航速度 cruise_vx_mps（m/s）",
                        "description": "走廊直行目标速度，受底盘上下限与死区自动协商",
                        "scope": "instance",
                    },
                    "obstacle_stop_m": {
                        "type": "number",
                        "default": cfg_defaults.obstacle_stop_m,
                        "title": "停障距离 obstacle_stop_m（m）",
                        "description": "正前方躯干安全盒触发停等的距离阈值",
                        "scope": "instance",
                    },
                    "use_lateral": {
                        "type": "boolean",
                        "default": cfg_defaults.use_lateral,
                        "title": "允许横移纠偏 use_lateral",
                        "description": "是否启用 vy 侧移纠偏；人形默认关闭以保持自然直行步态",
                        "scope": "instance",
                    },
                    "default_wall_offset_m": {
                        "type": "number",
                        "default": cfg_defaults.default_wall_offset_m,
                        "title": "默认单侧距墙 default_wall_offset_m（m）",
                        "description": "单侧贴墙未指定 target_offset_m 时的兜底距墙距离",
                        "scope": "instance",
                    },
                },
                "required": [],
            },
            "topic_out": [
                {
                    "topic": self._topic,
                    "format": TOPIC_FORMAT,
                    "desc": "motus.control/1 twist 底盘速度指令流",
                },
                {
                    "topic": self._view_topic,
                    "format": "image/jpeg",
                    "desc": "2D 走廊俯视诊断图（点云、拟合墙线、安全盒、速度矢量，只给人看）",
                },
            ],
            "topic_in": [
                {
                    "format": "sensor/pointcloud",
                    "desc": "3D 激光点云流（必需，如 G1 lidar_cloud /ubuntu/lidar/cloud）",
                },
                {
                    "format": "state/odom",
                    "desc": "motus.odom/1 机身里程计（必需，如 G1 loco_state /ubuntu/state/odom）",
                },
                {
                    "format": "data/json",
                    "desc": "可选 perception/aruco 检测流（用于 stop_on_aruco_id 精停）",
                },
            ],
        }]

    def dispatch(self, name: str, args: dict):
        action = (args or {}).get("action") or name
        if action == "start":
            return self._start(args or {})
        if action == "stop":
            return self._stop()
        if action == "follow_corridor":
            return self._follow_corridor(args or {})
        if action == "turn_in_place":
            return self._turn_in_place(args or {})
        if action == "run_route":
            return self._run_route(args or {})
        if action == "stop_navigation":
            return self._stop_navigation()
        if action == "pause":
            return self._halt(True)
        if action == "resume":
            return self._halt(False)
        if action == "save_route":
            return self._save_route(args or {})
        if action == "list_routes":
            return {"routes": self._routes.list_routes()}
        if action == "delete_route":
            return self._delete_route(args or {})
        if action == "config":
            return self._config_action(args or {})
        if action == "info":
            return self._info()
        return None

    # ── bundle lifecycle (inert on container start) ──────────────────────────

    def start(self):
        """Container startup must never resume a stale navigation task."""

    def stop(self):
        self._stop()

    # ── actions ──────────────────────────────────────────────────────────────

    def _capabilities(self) -> dict:
        return {
            "control_mode": CONTROL_MODE,
            "action_dim": ACTION_DIM,
            "control_hz": float(self._cfg.get("rate_hz") or 10.0),
            "chunk_size": 1,
            "model": "corridor-wall-follower/1",
        }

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
            self._stop(cancel_start=False)
        except BaseException:
            with self._lock:
                self._starting = False
            raise
        with self._lock:
            self._starting = False
        return {"state": "idle", "message": "启动已取消"}

    def _start_impl(self, args: dict):
        # Stage start-time overrides on a copy so a refused `start` never leaks
        # config mutations into subsequent starts.
        start_overrides = {
            key: args[key]
            for key in (_RUNTIME_CONFIG_FIELDS | {"rate_hz"})
            if key in args and args[key] is not None
        }

        descriptor = args.get("control_interface") or {}
        capabilities = self._capabilities()
        if descriptor:
            problems = negotiate.check(capabilities, descriptor, label="走廊导航")
            if problems:
                return self._error("走廊导航与下游动作空间不匹配：" + "；".join(problems))
            mode = descriptor.get("mode")
            if mode != CONTROL_MODE:
                return self._error(
                    f"下游 mode 是 {mode!r}，corridornavi 仅输出 {CONTROL_MODE!r} 底盘速度"
                )

        try:
            cfg = self._build_config(start_overrides)
            if cfg.cloud_frame_preset and cfg.cloud_frame_preset not in pc_mod.FRAME_PRESETS:
                return self._error(
                    f"未知的 cloud_frame_preset={cfg.cloud_frame_preset!r}，"
                    f"可选：{', '.join(pc_mod.FRAME_PRESETS)}"
                )
        except (TypeError, ValueError) as err:
            return self._error(f"配置参数无效：{err}")

        limit_notes = policy_mod.adopt_limits(cfg, descriptor)
        requested_rate = start_overrides.get("rate_hz", self._cfg.get("rate_hz"))
        rate = negotiate.effective_rate(capabilities, descriptor, requested_rate)

        inputs = list(args.get("input_topics") or [])
        single = args.get("input_topic")
        if single and single not in inputs:
            inputs.insert(0, single)

        input_bindings = args.get("input_bindings")
        input_formats = args.get("input_formats")
        # Agent Core forwards LiDAR declarations under `scan_info` (keyed by topic).
        scan_info = args.get("scan_info") or {}
        odom_interfaces = args.get("odom_interfaces") or {}

        with self._lock:
            self._config = cfg
            self._limit_notes = limit_notes
            self._odom_notes = []
            self._descriptor = descriptor
            self._scan_interface = {}
            self._odom_interface = {}
            self._odom_max_age_ms = int(cfg.max_obs_age_ms)
            self._rate_hz = rate
            self._ttl_ms = negotiate.ttl_ms(rate, descriptor)
            self._seq = 0
            self._published = 0
            self._publish_failures = 0
            self._last_decision = None
            self._last_tick = 0.0
            self._paused = False
            self._last_error = ""
            self._acp_action_id = ""
            self._state = policy_mod.State()

        with self._obs_lock:
            self._cloud_raw = None
            self._cloud_xyz = None
            self._cloud_ms = 0
            self._cloud_frames = 0
            self._cloud_decode_errors = 0
            self._odom = None
            self._odom_ms = 0
            self._odom_frames = 0
            self._aruco_markers = []
            self._aruco_ms = 0
            self._last_corridor = None

        self._open_node()
        bound, bind_err = self._bind_inputs(
            inputs,
            input_bindings=input_bindings,
            input_formats=input_formats,
            scan_info=scan_info,
            odom_interfaces=odom_interfaces,
        )
        if bind_err:
            self._stop(cancel_start=False)
            return self._error(bind_err)

        # Fail closed when neither a verified 3D `motus.scan/1` declaration nor
        # an explicit `cloud_frame_preset` was configured.
        if not pc_mod.has_verified_scan_frame(self._scan_interface) and not cfg.cloud_frame_preset:
            self._stop(cancel_start=False)
            return self._error(
                "未收到经过校验的 3D motus.scan/1（scan_info）声明，且未显式配置 "
                "cloud_frame_preset —— 为防跨机型静默反轴，拒绝启动。请在画布配置中选择 "
                f"cloud_frame_preset（可选：{', '.join(pc_mod.FRAME_PRESETS)}；G1 选 g1_inverted）"
                "或接入声明 motus.scan/1 的 3D 雷达卡片"
            )

        with self._lock:
            self._cfg.update(start_overrides)
            self._binding = bound
            self._running = True
        self._activate_node()

        log.info(
            "corridornavi started: rate=%.1fHz frame=%s inputs=%s",
            self._rate_hz,
            "motus.scan/1" if pc_mod.has_verified_scan_frame(self._scan_interface) else cfg.cloud_frame_preset,
            bound,
        )
        return {
            "state": "running",
            "topic": self._topic,
            "view_topic": self._view_topic,
            "rate_hz": self._rate_hz,
            "inputs": bound,
            "degraded": self._degradations(),
        }

    def _adopt_odom_interface(self, interface, *, bound_topic: str = "") -> None:
        """Validate `motus.odom/1` timing declaration before trusting producer `stamp_ms`."""
        self._odom_interface = dict(interface) if isinstance(interface, dict) else {}
        self._odom_notes = []
        fallback = int(self._config.max_obs_age_ms)
        max_age = fallback
        try:
            if not self._odom_interface:
                if bound_topic:
                    self._odom_notes.append(
                        f"state/odom 未声明 timing，已使用本地接收时间与 {fallback} ms 观测有效期"
                    )
                self._odom_max_age_ms = fallback
                return
            if self._odom_interface.get("schema") != odom_mod.SCHEMA:
                raise ValueError("schema must be motus.odom/1")
            declared_topic = self._odom_interface.get("topic")
            if declared_topic is not None and bound_topic and declared_topic != bound_topic:
                raise ValueError("declared topic does not match bound odom topic")
            rate = self._odom_interface.get("rate_hz")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise TypeError("rate_hz must be a number")
            rate = float(rate)
            timing = self._odom_interface.get("timing")
            if not isinstance(timing, dict):
                raise TypeError("timing must be an object")
            stamp_source = timing.get("stamp_source")
            delay = timing.get("max_measurement_delay_ms")
            if "max_measurement_delay_ms" in timing and (
                delay is None or isinstance(delay, bool)
            ):
                raise ValueError("invalid measurement delay")
            delay_ms = float(delay) if delay is not None else 0.0
            if (
                stamp_source not in {"robot", "received"}
                or not math.isfinite(rate)
                or rate <= 0.0
                or not math.isfinite(delay_ms)
                or delay_ms < 0.0
            ):
                raise ValueError("invalid rate or timing")
            max_age = math.ceil(3000.0 / rate + delay_ms)
            if delay is None:
                max_age = max(max_age, fallback)
                self._odom_notes.append(
                    f"state/odom 未声明测量延迟，已使用 {max_age} ms 里程计有效期"
                )
        except (KeyError, TypeError, ValueError, OverflowError):
            if bound_topic:
                self._odom_notes.append(
                    "odom_interface 的 schema/topic/timing 声明无效，"
                    f"已回退本地接收时间与 {fallback} ms 观测有效期"
                )
            self._odom_interface = {}
            max_age = fallback
        self._odom_max_age_ms = max(100, max_age)

    def _stop(self, *, cancel_start: bool = True):
        cancel_id = ""
        with self._lock:
            if self._starting and cancel_start:
                self._start_cancelled = True
                return {"state": "stopped"}
            if not self._running and self._node is None and self._view_thread is None:
                return {"state": "idle"}
            self._running = False
            self._stopping = True
            self._paused = False
            cancel_id, self._acp_action_id = self._acp_action_id, ""
            if self._state.active and self._publisher is not None:
                self._publish_zero_best_effort()
            self._state.clear()
            self._view_stop.set()
            node, self._node = self._node, None
            self._timer = None
            self._publisher = None
            self._view_publisher = None

        if cancel_id:
            self._emit_acp_async(
                cancel_id,
                "failed",
                {"status": "cancelled", "reason": "卡片停止运行"},
            )

        try:
            if node is not None and self._executor is not None:
                try:
                    self._executor.remove_node(node)
                except Exception as err:  # noqa: BLE001
                    log.warning("corridornavi detach node failed: %s", err)
            self._stop_view_thread()
            if node is not None:
                node.destroy_node()
        finally:
            with self._lock:
                self._stopping = False
        return {"state": "stopped"}

    def _start_navigation_segments(
        self,
        segments: list[policy_mod.SegmentSpec],
        *,
        route_name: str = "",
    ):
        prev_action_id = ""
        with self._lock:
            if self._starting:
                return self._error("卡片正在启动，请稍后再试")
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行，请先在画布上启动项目"}
            prev_action_id = self._acp_action_id
            self._state.start_segments(segments, route_name=route_name, config=self._config)
            self._last_tick = time.time()
            self._paused = False
            action_id = f"corridornavi_{uuid.uuid4().hex[:12]}"
            self._acp_action_id = action_id
            est_s = policy_mod.estimate_route_duration_s(segments, self._config)

        if prev_action_id:
            self._emit_acp_async(
                prev_action_id,
                "failed",
                {"status": "cancelled", "reason": "被新走廊导航任务替换"},
            )

        out = {
            "state": "running",
            "action_id": action_id,
            "route_name": route_name,
            "segment_count": len(segments),
            "estimated_duration_s": est_s,
            "topic": self._topic,
            "degraded": self._degradations(),
        }
        if est_s > _ACP_TIMEOUT_S - 30:
            out["warning"] = (
                f"预计行程约 {est_s:.0f} s，接近或超过单次 ACP 完成超时上限 "
                f"{_ACP_TIMEOUT_S} s；超长路线建议拆分为多段依次调用"
            )
        return out

    def _follow_corridor(self, args: dict):
        try:
            seg = policy_mod.SegmentSpec.from_dict({**args, "action": "follow_corridor"})
        except (TypeError, ValueError) as err:
            return self._error(f"follow_corridor 参数无效：{err}")
        return self._start_navigation_segments([seg], route_name=seg.name or "follow_corridor")

    def _turn_in_place(self, args: dict):
        try:
            seg = policy_mod.SegmentSpec.from_dict({**args, "action": "turn_in_place"})
        except (TypeError, ValueError) as err:
            return self._error(f"turn_in_place 参数无效：{err}")
        return self._start_navigation_segments([seg], route_name=seg.name or f"turn_{seg.turn_deg:+.0f}deg")

    def _run_route(self, args: dict):
        route_name = str(args.get("route_name") or "").strip()
        raw_segments = args.get("segments")
        if raw_segments is not None:
            if not isinstance(raw_segments, list) or not raw_segments:
                return self._error("segments 必须是非空列表")
            try:
                segments = [policy_mod.SegmentSpec.from_dict(s) for s in raw_segments]
            except (TypeError, ValueError) as err:
                return self._error(f"segments 参数无效：{err}")
            return self._start_navigation_segments(segments, route_name=route_name or "inline_route")

        if not route_name:
            return self._error("run_route 需要提供 route_name 或 segments")
        stored = self._routes.get_route(route_name)
        if stored is None:
            return self._error(f"未找到路线 {route_name!r}")
        return self._start_navigation_segments(stored["segments"], route_name=stored["name"])

    def _stop_navigation(self):
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            action_id, self._acp_action_id = self._acp_action_id, ""
            route_name = self._state.route_name
            self._state.clear()
            self._paused = False
            if self._publisher is not None:
                self._publish_zero_best_effort()
            self._last_decision = policy_mod.Decision(
                policy_mod.CANCELLED,
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "用户停止走廊导航",
            )
        if action_id:
            self._emit_acp_async(
                action_id,
                "failed",
                {"status": "cancelled", "reason": "用户停止走廊导航", "route_name": route_name},
            )
        return {"state": "running", "message": "已停止走廊导航并发送显式零速，卡片仍在运行"}

    def _halt(self, halted: bool):
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            if halted and not self._paused and self._publisher is not None:
                self._publish_zero_best_effort()
            if self._paused and not halted:
                self._last_tick = time.time()
            self._paused = bool(halted)
            return {
                "state": "paused" if self._paused else "running",
                "route_name": self._state.route_name,
                "segment_index": self._state.segment_index,
            }

    def _save_route(self, args: dict):
        try:
            saved = self._routes.save_route(
                args.get("route_name") or "",
                args.get("segments") or [],
                description=args.get("description") or "",
            )
        except (TypeError, ValueError) as err:
            return self._error(f"保存路线失败：{err}")
        return {"status": "saved", **saved}

    def _delete_route(self, args: dict):
        name = str(args.get("route_name") or "").strip()
        if not name:
            return self._error("delete_route 需要 route_name")
        deleted = self._routes.delete_route(name)
        if not deleted:
            return self._error(f"未找到路线 {name!r}")
        return {"status": "deleted", "route_name": name}

    def _config_action(self, args: dict):
        changed = {}
        for key in _RUNTIME_CONFIG_FIELDS:
            if key not in args or args[key] is None:
                continue
            val = args[key]
            if key == "cloud_frame_preset":
                if str(val) not in pc_mod.FRAME_PRESETS:
                    return self._error(
                        f"无效 cloud_frame_preset={val!r}，可选：{', '.join(pc_mod.FRAME_PRESETS)}"
                    )
                changed[key] = str(val)
            elif key == "use_lateral":
                if not isinstance(val, bool):
                    return self._error("use_lateral 必须是布尔值")
                changed[key] = val
            else:
                if isinstance(val, bool):
                    return self._error(f"{key} 必须是有限正数")
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    return self._error(f"{key} 必须是有限正数")
                if not math.isfinite(fval) or fval <= 0.0:
                    return self._error(f"{key} 必须是有限正数")
                changed[key] = fval

        with self._lock:
            if self._starting and changed:
                return self._error("卡片正在启动，暂不能修改参数")
            self._cfg.update(changed)
            candidate = replace(self._config, **changed)
            if candidate.obstacle_slow_m <= candidate.obstacle_stop_m:
                candidate.obstacle_slow_m = candidate.obstacle_stop_m + 0.30
            notes = policy_mod.adopt_limits(candidate, self._descriptor) if self._running else []
            self._config = candidate
            self._limit_notes = notes
            return {
                "status": "configured",
                "config": changed,
                "effective_config": {k: getattr(candidate, k) for k in changed},
            }

    def _info(self):
        now_ms = int(time.time() * 1000)
        with self._lock:
            decision = self._last_decision
            seg = self._state.current_segment
            with self._obs_lock:
                cloud_age = now_ms - self._cloud_ms if self._cloud_ms else None
                odom_age = now_ms - self._odom_ms if self._odom_ms else None
                aruco_age = now_ms - self._aruco_ms if self._aruco_ms else None
                cloud_frames = self._cloud_frames
                odom_frames = self._odom_frames
                decode_errors = self._cloud_decode_errors
            return {
                "state": (
                    "running" if self._running and not self._paused
                    else "paused" if self._running
                    else "idle"
                ),
                "topic": self._topic,
                # Report BOTH ports so agent-core registers them for canvas data-flow panel.
                "topic_out": [
                    {"topic": self._topic, "format": TOPIC_FORMAT},
                    {"topic": self._view_topic, "format": "image/jpeg"},
                ],
                "route_name": self._state.route_name,
                "active": self._state.active,
                "segment": (
                    {
                        "index": self._state.segment_index,
                        "count": len(self._state.segments),
                        "spec": seg.to_dict(),
                        "distance_m": round(self._state.odom.distance_m, 3),
                        "yaw_deg": round(math.degrees(self._state.odom.yaw_rad), 2),
                    }
                    if seg is not None else None
                ),
                "rate_hz": self._rate_hz,
                "config": {
                    "cloud_frame_preset": self._config.cloud_frame_preset,
                    "cruise_vx_mps": self._config.cruise_vx_mps,
                    "vx_max": self._config.vx_max,
                    "vy_max": self._config.vy_max,
                    "wz_max": self._config.wz_max,
                    "turn_rate_rad_s": self._config.turn_rate_rad_s,
                    "use_lateral": self._config.use_lateral,
                    "obstacle_stop_m": self._config.obstacle_stop_m,
                    "obstacle_slow_m": self._config.obstacle_slow_m,
                    "obstacle_half_width_m": self._config.obstacle_half_width_m,
                    "default_wall_offset_m": self._config.default_wall_offset_m,
                    "max_obs_age_ms": self._config.max_obs_age_ms,
                    "odom_scale": self._config.odom_scale,
                },
                "odom_timing": {
                    "max_age_ms": self._odom_max_age_ms,
                    "interface": dict(self._odom_interface),
                },
                "scan_interface": dict(self._scan_interface),
                "sensors": {
                    "cloud_frames": cloud_frames,
                    "cloud_age_ms": cloud_age,
                    "cloud_decode_errors": decode_errors,
                    "odom_frames": odom_frames,
                    "odom_age_ms": odom_age,
                    "aruco_age_ms": aruco_age,
                },
                "published": self._published,
                "inputs": dict(self._binding),
                "degraded": self._degradations(),
                "last": (
                    {
                        "status": decision.status,
                        "reason": decision.reason,
                        "values": decision.values,
                        "distance_m": round(decision.distance_m, 3),
                        "target_distance_m": round(decision.target_distance_m, 3),
                        "yaw_deg": round(decision.yaw_deg, 2),
                        "target_yaw_deg": round(decision.target_yaw_deg, 2),
                        "left_dist_m": round(decision.left_dist_m, 3) if decision.left_dist_m is not None else None,
                        "right_dist_m": round(decision.right_dist_m, 3) if decision.right_dist_m is not None else None,
                        "front_wall_m": round(decision.front_wall_m, 3) if decision.front_wall_m is not None else None,
                        "obstacle_pts": decision.obstacle_pts,
                        "trigger": decision.trigger,
                    }
                    if decision is not None else None
                ),
                "error": self._last_error,
            }

    def _degradations(self) -> list[str]:
        if not self._running:
            return []
        out: list[str] = []
        if not pc_mod.has_verified_scan_frame(self._scan_interface):
            out.append(
                f"上游未声明 motus.scan/1，正使用手动坐标系预设 "
                f"cloud_frame_preset={self._config.cloud_frame_preset!r} —— "
                "首次上新机型请务必在 dry_run=true 下目视 2D 视图核对左右朝向"
            )
        if self._descriptor.get("dry_run"):
            out.append("下游底盘处于 dry_run=true —— 指令将被接收检查但不驱动电机（适合首次 2D 视图核对）")
        if not self._descriptor:
            out.append("未连接下游底盘控制卡片 —— 仅输出指令与 2D 诊断图，不会驱动任何硬件")
        out.extend(self._limit_notes)
        out.extend(self._odom_notes)
        for hint in (self._binding.get("unknown") or []):
            out.append(f"有一路未识别的输入被忽略：{hint}")
        return out

    def _error(self, message: str):
        with self._lock:
            self._last_error = message
        log.warning("corridornavi: %s", message)
        return {"state": "error", "message": message}

    # ── ROS 2 wiring & observation callbacks ─────────────────────────────────

    def _open_node(self):
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        # Stable deterministic node name across restarts (independent of PYTHONHASHSEED).
        suffix = zlib.crc32(self._topic.encode("utf-8")) % 100000
        node = Node(f"corridornavi_{suffix:05d}")
        with self._lock:
            self._node = node
        self._publisher = node.create_publisher(String, self._topic, 10)
        if self._view_hz > 0:
            self._view_failed = False
            self._view_publisher = node.create_publisher(CompressedImage, self._view_topic, 2)
            self._view_queue = queue.Queue(maxsize=1)
            self._view_stop = threading.Event()
            self._view_thread = threading.Thread(
                target=self._view_worker,
                args=(self._view_queue, self._view_stop, self._view_publisher),
                daemon=True,
                name="corridornavi_view",
            )
            self._view_thread.start()

    def _activate_node(self):
        if (
            self._node is None
            or self._executor is None
            or not hasattr(self._node, "create_timer")
            or not hasattr(self._executor, "add_node")
        ):
            return
        if self._timer is None:
            self._timer = self._node.create_timer(
                1.0 / max(self._rate_hz, 0.1),
                self._tick,
                **_cb_kwargs(_new_callback_group(self._node)),
            )
        self._executor.add_node(self._node)

    def _bind_inputs(
        self,
        inputs: list[str],
        *,
        input_bindings,
        input_formats,
        scan_info: dict,
        odom_interfaces: dict,
    ) -> tuple[dict, str]:
        from std_msgs.msg import String, UInt8MultiArray

        node = self._node
        bound: dict = {"pointcloud": "", "odom": "", "aruco": "", "unknown": []}
        rejected_2d: list[str] = []

        for topic in inputs:
            if not topic:
                continue
            fmt = (
                _declared_format(input_bindings, topic)
                or _declared_format(input_formats, topic)
            )
            scan_decl = scan_info.get(topic) if isinstance(scan_info, dict) else None
            if pc_mod.is_2d_scan_interface(scan_decl):
                rejected_2d.append(topic)
                continue
            role = self._classify_topic(topic, fmt, scan_decl, node)
            if role == "pointcloud" and not bound["pointcloud"]:
                bound["pointcloud"] = topic
                self._scan_interface = dict(scan_decl) if isinstance(scan_decl, dict) else {}
            elif role == "odom" and not bound["odom"]:
                bound["odom"] = topic
            elif role == "aruco" and not bound["aruco"]:
                bound["aruco"] = topic
            else:
                bound["unknown"].append(f"{topic}({fmt or 'unknown'})")

        missing: list[str] = []
        if not bound["pointcloud"]:
            missing.append("3D 激光点云（sensor/pointcloud）")
        if not bound["odom"]:
            missing.append("机身里程计（state/odom）")
        if missing:
            extra = ""
            if rejected_2d:
                extra += f"；已拒绝 2D 平面扫描话题：{', '.join(rejected_2d)}"
            if bound["unknown"]:
                extra += f"；未识别输入：{', '.join(bound['unknown'])}"
            return bound, (
                "走廊导航缺少必需输入：" + "、".join(missing)
                + "。请在画布上将 3D 雷达卡片和里程计卡片连到本卡片输入端口" + extra
            )

        self._adopt_odom_interface(
            (odom_interfaces or {}).get(bound["odom"]),
            bound_topic=bound["odom"],
        )

        qos = _sensor_qos(depth=2)
        obs_group = _new_callback_group(node)
        if node is not None and hasattr(node, "create_subscription"):
            node.create_subscription(
                UInt8MultiArray,
                bound["pointcloud"],
                lambda msg, n=node: self._on_cloud(msg, node=n),
                qos,
                **_cb_kwargs(obs_group),
            )
            node.create_subscription(
                String,
                bound["odom"],
                lambda msg, n=node: self._on_odom(msg, node=n),
                qos,
                **_cb_kwargs(obs_group),
            )
            if bound["aruco"]:
                node.create_subscription(
                    String,
                    bound["aruco"],
                    lambda msg, n=node: self._on_aruco(msg, node=n),
                    qos,
                    **_cb_kwargs(obs_group),
                )

        return bound, ""

    @staticmethod
    def _classify_topic(topic: str, declared_format: str, scan_decl, node) -> str:
        low = topic.lower()
        # Reject well-known 2D laser scan topic suffixes unless a 3D `motus.scan/1`
        # declaration explicitly identifies the stream as 3D.
        if low.endswith(("/laser_scan", "/scan")) and not pc_mod.has_verified_scan_frame(scan_decl):
            return ""

        if declared_format == "sensor/pointcloud":
            return "pointcloud"
        if declared_format == "state/odom":
            return "odom"
        if declared_format == "data/json":
            if low.endswith(("/state/odom", "/odom")):
                return "odom"
            return "aruco"

        # Without a declared format, accept only exact standard suffixes — never
        # match loose substrings like "lidar" that could bind a 2D scan or info topic.
        if low.endswith(("/lidar/cloud", "/pointcloud")):
            return "pointcloud"
        if low.endswith(("/state/odom", "/odom")):
            return "odom"
        if low.endswith("/aruco") or "/aruco/" in low:
            return "aruco"

        if node is not None and hasattr(node, "get_topic_names_and_types"):
            try:
                for tname, ttypes in node.get_topic_names_and_types():
                    if (
                        tname == topic
                        and any(t.endswith("UInt8MultiArray") for t in ttypes)
                        and not low.endswith(("/laser_scan", "/scan"))
                    ):
                        return "pointcloud"
            except Exception as err:  # noqa: BLE001
                log.debug("corridornavi topic graph query failed for %s: %s", topic, err)
        return ""

    def _on_cloud(self, message, *, node=None):
        """Store raw binary bytes on ROS callback; decode lazily on 10 Hz tick."""
        data = bytes(getattr(message, "data", b"") or b"")
        if not data:
            return
        now_ms = int(time.time() * 1000)
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            self._cloud_raw = data
            self._cloud_xyz = None
            self._cloud_ms = now_ms
            self._cloud_frames += 1

    def _on_odom(self, message, *, node=None):
        try:
            payload = json.loads(getattr(message, "data", "") or "")
        except Exception:  # noqa: BLE001
            return
        twist = odom_mod.parse_twist(payload)
        if twist is None:
            return
        now_ms = int(time.time() * 1000)
        stamp = payload.get("stamp_ms")
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            self._odom = twist
            if self._odom_interface:
                # Validated interface makes producer stamp authoritative; absent/invalid
                # stamp must not silently upgrade to receipt time.
                if (
                    isinstance(stamp, (int, float))
                    and not isinstance(stamp, bool)
                    and math.isfinite(stamp)
                    and stamp > 0
                ):
                    self._odom_ms = int(stamp)
                else:
                    self._odom_ms = 0
            else:
                self._odom_ms = now_ms
            self._odom_frames += 1

    def _on_aruco(self, message, *, node=None):
        try:
            payload = json.loads(getattr(message, "data", "") or "")
        except Exception:  # noqa: BLE001
            return
        if not isinstance(payload, dict):
            return
        markers = payload.get("markers") or payload.get("detections") or []
        if not isinstance(markers, list):
            return
        now_ms = int(time.time() * 1000)
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            self._aruco_markers = markers
            self._aruco_ms = now_ms

    # ── control loop ─────────────────────────────────────────────────────────

    def observation(
        self,
    ) -> tuple[wall_mod.CorridorObservation | None, dict | None, int | None, list[dict] | None]:
        """Decode newest fresh cloud and collect fresh odom/aruco readings."""
        now_ms = int(time.time() * 1000)
        max_age = self._config.max_obs_age_ms
        odom_max_age = self._odom_max_age_ms

        with self._obs_lock:
            raw = self._cloud_raw
            xyz = self._cloud_xyz
            cloud_ms = self._cloud_ms
            odom = (
                dict(self._odom)
                if self._odom is not None and self._odom_ms > 0 and 0 <= now_ms - self._odom_ms <= odom_max_age
                else None
            )
            odom_ms = self._odom_ms if odom is not None else None
            aruco = (
                list(self._aruco_markers)
                if self._aruco_ms and 0 <= now_ms - self._aruco_ms <= max_age
                else None
            )

        corridor = None
        if cloud_ms > 0 and 0 <= now_ms - cloud_ms <= max_age:
            if xyz is None and raw is not None:
                decoded, info = pc_mod.decode_pointcloud(
                    raw,
                    frame_preset=self._config.cloud_frame_preset,
                    scan_interface=self._scan_interface or None,
                )
                if decoded is None:
                    with self._obs_lock:
                        self._cloud_decode_errors += 1
                    with self._lock:
                        self._last_error = f"点云解码失败：{info.get('error')}"
                else:
                    xyz = decoded
                    with self._obs_lock:
                        if self._cloud_raw is raw:
                            self._cloud_xyz = decoded
            if xyz is not None:
                corridor = wall_mod.analyze_corridor(
                    xyz,
                    wall_z_min_m=self._config.wall_z_min_m,
                    wall_z_max_m=self._config.wall_z_max_m,
                    self_radius_m=self._config.self_radius_m,
                    obs_z_min_m=self._config.obs_z_min_m,
                    obs_z_max_m=self._config.obs_z_max_m,
                    obstacle_stop_m=self._config.obstacle_stop_m,
                    obstacle_slow_m=self._config.obstacle_slow_m,
                    obstacle_half_width_m=self._config.obstacle_half_width_m,
                    wall_exclusion_m=self._config.wall_exclusion_m,
                    obstacle_min_points=self._config.obstacle_min_points,
                )
                with self._obs_lock:
                    self._last_corridor = corridor

        return corridor, odom, odom_ms, aruco

    def next_command(self):
        """Run one ROS-free decision tick and return the control message or None."""
        with self._lock:
            return self._next_command(publisher=None)

    def _next_command(self, publisher=None):
        now = time.time()
        dt = (now - self._last_tick) if self._last_tick else 1.0 / max(self._rate_hz, 0.1)
        self._last_tick = now

        corridor, odom, odom_ms, aruco = self.observation()
        decision = policy_mod.step(
            corridor=corridor,
            odom=odom,
            odom_stamp_ms=odom_ms,
            aruco_markers=aruco,
            config=self._config,
            state=self._state,
            dt=dt,
        )

        message = None
        if decision.publishes:
            obs_ms = self._cloud_ms or self._odom_ms or int(now * 1000)
            message = self._command_message(decision.values, now, obs_ms)
            if publisher is not None:
                try:
                    from std_msgs.msg import String

                    payload = String()
                    payload.data = json.dumps(message, ensure_ascii=False)
                    publisher.publish(payload)
                    self._published += 1
                    self._publish_failures = 0
                except Exception as err:  # noqa: BLE001
                    self._last_error = f"{type(err).__name__}: {err}"
                    self._publish_failures += 1
                    if self._publish_failures == 1 or self._publish_failures % 100 == 0:
                        log.warning("corridornavi publish failed (%d): %s", self._publish_failures, err)
                    message = None

        self._last_decision = decision
        return message

    def _command_message(self, values, now: float, obs_ms: int) -> dict:
        self._seq += 1
        message = build_message(
            seq=self._seq,
            values=values,
            mode=CONTROL_MODE,
            dof=ACTION_DIM,
            source=f"mcp__actucore__{self.PREFIX}",
            stamp_ms=int(now * 1000),
            obs_stamp_ms=int(obs_ms),
            ttl_ms=self._ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
        )
        if self._seq % _DESCRIPTOR_EVERY == 1:
            message["control_interface"] = self._descriptor or {
                "control_interface": negotiate.SCHEMA,
                "mode": CONTROL_MODE,
                "dof": ACTION_DIM,
                "joint_names": list(TWIST_AXES),
            }
        return message

    def _publish_zero_best_effort(self):
        try:
            from std_msgs.msg import String

            now = time.time()
            msg = self._command_message([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], now, int(now * 1000))
            payload = String()
            payload.data = json.dumps(msg, ensure_ascii=False)
            self._publisher.publish(payload)
            self._published += 1
        except Exception as err:  # noqa: BLE001
            log.warning("corridornavi zero-stop publish failed: %s", err)

    def _tick(self):
        with self._lock:
            publisher = self._publisher
            if publisher is None or not self._running:
                return
            if self._paused:
                self.observation()
            else:
                try:
                    self._next_command(publisher)
                    self._maybe_complete()
                except Exception as err:  # noqa: BLE001
                    self._last_error = f"{type(err).__name__}: {err}"
                    log.warning("corridornavi tick failed: %s", err)
                    return
        self._publish_view()

    # ── off-thread 2D view publisher ─────────────────────────────────────────

    def _publish_view(self):
        view_queue = self._view_queue
        if view_queue is None or self._view_hz <= 0 or self._view_failed:
            return
        now = time.monotonic()
        if now < self._view_next_at:
            return
        self._view_next_at = now + 1.0 / self._view_hz

        with self._obs_lock:
            corridor = self._last_corridor
        with self._lock:
            snapshot = {
                "corridor": corridor,
                "decision": self._last_decision,
                "config": replace(self._config),
                "dry_run": bool(self._descriptor.get("dry_run")),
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

    def _view_worker(self, view_queue: queue.Queue, stop: threading.Event, publisher):
        from . import view as view_mod

        while not stop.is_set():
            try:
                snapshot = view_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                from sensor_msgs.msg import CompressedImage

                frame = view_mod.render(
                    corridor=snapshot["corridor"],
                    decision=snapshot["decision"],
                    config=snapshot["config"],
                    dry_run=snapshot["dry_run"],
                )
                msg = CompressedImage()
                msg.format = "jpeg"
                msg.data = view_mod.encode(frame)
                if stop.is_set():
                    return
                publisher.publish(msg)
            except Exception as err:
                if stop.is_set():
                    return
                if not self._view_failed:
                    self._view_failed = True
                    log.warning("corridornavi view render failed, disabling: %s", err, exc_info=True)
                return

    def _stop_view_thread(self):
        self._view_stop.set()
        thread, self._view_thread = self._view_thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._view_queue = None

    # ── ACP completion ───────────────────────────────────────────────────────

    def _maybe_complete(self):
        decision = self._last_decision
        if decision is None:
            return
        if decision.status == policy_mod.ARRIVED:
            acp_status = "completed"
        elif decision.status == policy_mod.FAILED:
            acp_status = "failed"
        else:
            return

        with self._lock:
            action_id, self._acp_action_id = self._acp_action_id, ""
        if not action_id:
            return

        result = {
            "status": decision.status,
            "reason": decision.reason,
            "trigger": decision.trigger,
            "segment_index": decision.segment_index,
            "segment_count": decision.segment_count,
            "distance_m": round(decision.distance_m, 3),
        }
        self._emit_acp_async(action_id, acp_status, result)

    def _emit_acp_async(self, action_id: str, status: str, result: dict):
        threading.Thread(
            target=self._post_acp,
            args=(action_id, status, result),
            daemon=True,
            name="corridornavi_acp",
        ).start()

    def _post_acp(self, action_id: str, status: str, result: dict):
        """POST completion event to Agent Core off the 10 Hz timer thread (matches `navi`)."""
        url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        payload = json.dumps(
            {
                "action_id": action_id,
                "status": status,
                "result": result,
                "tool": self.PREFIX,
                "ts": time.time(),
            },
            ensure_ascii=False,
        ).encode()
        req = urllib.request.Request(
            f"{url}/api/acp/complete",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=10, context=context).read()
            log.info("corridornavi ACP %s: %s", status, result.get("reason"))
        except Exception as err:  # noqa: BLE001
            log.warning("corridornavi ACP callback failed: %s", err)
