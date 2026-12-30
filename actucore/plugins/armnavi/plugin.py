"""The `armnavi` card — generic 3D visual arm approach, alignment & retreat.

Architecture:
    camera (motus.camera/1: intrinsics + extrinsics)
      ├─→ vop (data/json) ───────────────┐
      └─→ depth (image/depth-zlib) ──────┼─→ armnavi ──(control/eef)──→ ik (PR #544) ──(control/joint)──→ arm servo
                                         │      │        (or directly → servo_eef)
    ik/eef_pose (or state/joint eef) ────┘      └─(image/jpeg)──→ debug overlay
    hand/gripper driver (declares eef_profile; owns model-specific grasp/hold)

Why this split works across arbitrary (arm × hand) combinations:
- `armnavi` never solves joint IK and never imports a robot SDK. It emits
  standard `motus.control/1` (`mode: "eef_pose"`) flange targets to downstream
  `ik` (or `servo_eef`), which handles URDF kinematics, self-collision, and
  driver `ControlSink` limits.
- Different hands/grippers have different approach offsets and directions; they
  express that difference declaratively through `motus.eef_profile/1`
  (`tcp_offset`, `approach_mode`, `standoff_m`, `insert_depth_m`,
  `envelope_radius_m`). `armnavi` brings every hand's functional grasp centre
  (TCP) to the same semantic pre-grasp state, then transforms TCP -> flange.
- Hand-specific fine alignment offsets can be fed into `align_and_insert` on
  the exact same `control/eef` stream (never fighting `servo`'s `motion_gate`),
  while closing/tactile hold/release stay in the standalone hand/gripper driver.
"""

from __future__ import annotations

from collections import deque
import json
import logging
import math
import queue
import threading
import time
import uuid

from ..control_stream import build as build_message
from ..control_stream import negotiate
from . import camera as camera_mod
from . import depth as depth_mod
from . import geometry as geom_mod
from . import policy as policy_mod
from . import profile as profile_mod
from . import scene as scene_mod
from . import view as view_mod
from .track import Observation3D, TargetTracker3D

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/armnavi/cmd"
DEFAULT_GRASP_TOPIC = "/actucore/armnavi/grasp_cmd"
CONTROL_MODE = "eef_pose"
ACTION_DIM = 7
TOPIC_FORMAT = "control/eef"
GRASP_TOPIC_FORMAT = "control/grasp"
GRASP_STATE_FORMAT = "state/grasp"
GRASP_SCHEMA = "motus.grasp/1"
_GRASP_OP_TIMEOUT_S = 10.0

_ACP_CALLBACK_TIMEOUT_S = 5.0


def _sensor_qos():
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=2,
        durability=DurabilityPolicy.VOLATILE,
    )


def _grasp_pub_qos():
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        durability=DurabilityPolicy.VOLATILE,
    )


def _grasp_sub_qos():
    """BEST_EFFORT subscriber is compatible with BOTH RELIABLE and BEST_EFFORT
    publishers in ROS2 DDS (required for socket-bridged drivers like Tianyi 2.0
    whose outbound bridge publishes BEST_EFFORT)."""
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        durability=DurabilityPolicy.VOLATILE,
    )


class ArmNaviPlugin:
    PREFIX = "armnavi"  # no underscore — ActuCore dispatch routes on partition("_")

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._topic = str(self._cfg.get("topic") or DEFAULT_TOPIC)
        self._grasp_topic = str(
            self._cfg.get("grasp_topic")
            or (self._topic.rsplit("/", 1)[0] + "/grasp_cmd")
        )
        self._view_topic = str(
            self._cfg.get("view_topic")
            or (self._topic.rsplit("/", 1)[0] + "/view")
        )
        self._view_hz = float(self._cfg.get("view_hz", 5.0))
        self._view_blend = max(0.0, min(1.0, float(self._cfg.get("view_blend", 0.35))))

        self._lock = threading.RLock()
        self._obs_lock = threading.RLock()

        self._descriptor: dict = {}
        self._node = None
        self._publisher = None
        self._grasp_publisher = None
        self._view_publisher = None
        self._timer = None
        self._running = False
        self._paused = False
        self._rate_hz = float(self._cfg.get("rate_hz") or 15.0)
        self._ttl_ms = 200
        self._seq = 0
        self._published = 0
        self._last_error = ""
        self._last_decision: policy_mod.Decision | None = None
        self._last_tick = 0.0
        self._acp_action_id = ""
        self._acp_action_name = ""
        self._acp_failures: int = 0

        # Config + End-effector profile
        self._config = self._build_policy_config()
        self._profile = self._initial_profile()
        self._active_profile_base: profile_mod.EEFProfile | None = None
        self._state = policy_mod.State(
            profile=self._profile,
            tracker=TargetTracker3D(policy_mod.tracker_config_from(self._config)),
        )

        # Camera geometry & degradations
        self._intrinsics: camera_mod.Intrinsics | None = None
        self._extrinsics: camera_mod.Extrinsics | None = None
        self._extrinsics_ms: int = 0
        self._extrinsics_recv_ms: int = 0
        self._dynamic_mount_topic: str = ""
        self._expected_frame: str = "base_link"
        self._objects_frame: tuple[int, int] = (0, 0)
        self._limit_notes: list[str] = []
        self._camera_notes: list[str] = []
        self._profile_notes: list[str] = []
        self._explicit_min_table_z: bool = False
        self._state_gen: int = 0
        self._binding: dict = {}
        self._approach_profile_base: profile_mod.EEFProfile | None = None
        self._approach_overrides: dict = {}

        # Live observations (guarded by _obs_lock)
        self._objects: dict | None = None
        self._objects_ms: int = 0
        self._objects_recv_ms: int = 0
        self._recent: deque[dict] = deque(maxlen=int(self._cfg.get("stable_frames", 8)))
        self._depth_map = None
        self._depth_ms: int = 0
        self._depth_format: str = "image/depth-zlib"
        self._image_jpeg: bytes | None = None
        self._image_ms: int = 0
        self._eef_poses: dict[str, tuple[float, ...]] = {}
        self._default_eef_pose: tuple[float, ...] | None = None
        self._eef_frame: str = ""
        self._eef_ms: int = 0
        self._eef_recv_ms: int = 0

        # Depth scene perception (auto tabletop + above-table obstacles with short-term memory)
        self._scene_estimator = scene_mod.SceneEstimator(
            stride=int(self._cfg.get("scene_stride", 12)),
            min_depth_m=float(self._cfg.get("min_depth_m", 0.15)),
            max_depth_m=float(self._cfg.get("max_depth_m", 2.2)),
        )
        self._last_scene: scene_mod.SceneSnapshot | None = None
        self._last_scene_depth_ms: int = 0

        # End-to-end `pick` orchestration over optional `control/grasp` <-> `state/grasp` wire
        self._pick_active: bool = False
        self._pick_stage: str = ""
        self._pick_req_id: str = ""
        self._pick_req_sent_mono: float = 0.0
        self._pick_req_retry_mono: float = 0.0
        self._pick_req_payload: dict | None = None
        self._pick_opts: dict = {}
        self._pick_handoff: dict | None = None
        self._pick_grasp_result: dict | None = None
        self._last_pick_acp_meta: dict | None = None
        self._place_active: bool = False
        self._place_stage: str = ""
        self._place_opts: dict = {}
        self._place_summary: dict | None = None
        self._place_release_result: dict | None = None
        self._last_place_acp_meta: dict | None = None
        self._held_payload: policy_mod.HeldPayload | None = None
        self._pending_grasp_cmds: deque[dict] = deque(maxlen=8)
        self._grasp_events: dict[str, dict] = {}
        self._last_grasp_state: dict | None = None

        # Background view renderer (never blocks control tick)
        self._view_next_at = 0.0
        self._view_failed = False
        self._view_queue: queue.Queue | None = None
        self._view_thread: threading.Thread | None = None
        self._view_stop = threading.Event()

    def _build_policy_config(self) -> policy_mod.Config:
        cfg = policy_mod.Config(
            **{
                k: v
                for k, v in self._cfg.items()
                if k in policy_mod.Config.__dataclass_fields__ and v is not None
            }
        )
        if self._cfg.get("min_table_z_m") is not None:
            cfg.explicit_min_table_z = True
        return cfg

    def _initial_profile(self) -> profile_mod.EEFProfile:
        raw_profile = self._cfg.get("eef_profile")
        preset = str(self._cfg.get("profile_preset") or "parallel_gripper").strip().lower()
        base = profile_mod.PRESETS.get(preset, profile_mod.PRESETS["parallel_gripper"])
        overrides: dict = {}
        if self._cfg.get("standoff_m") is not None:
            overrides["standoff_m"] = self._cfg["standoff_m"]
        if isinstance(raw_profile, dict) and raw_profile:
            merged = {**overrides, **raw_profile}
            return profile_mod.parse_profile(merged, base=base, default_source="config")
        if overrides:
            return profile_mod.parse_profile(overrides, base=base, default_source="preset")
        return base

    def _resources(self) -> list[str]:
        desc = self._descriptor or {}
        groups = desc.get("groups")
        if isinstance(groups, list) and groups:
            res = []
            for g in groups:
                if isinstance(g, dict) and g.get("mode", desc.get("mode")) == CONTROL_MODE:
                    r = str(g.get("resource") or "").strip()
                    if r and r not in res:
                        res.append(r)
            if res:
                return res
        return [str(self._cfg.get("resource") or "arm")]

    # ── Tool schema ──────────────────────────────────────────────────────────

    def get_tools(self) -> list:
        return [{
            "name": "armnavi",
            "type": "processor",
            "multiInstance": False,
            "description": (
                "通用机械臂 3D 视觉抵近与抓取/放置编排卡片：消费目标检测（vop）与对齐深度图，"
                "自动识别桌面高度/桌沿、物体 3D 外边缘与非目标障碍物，按末端执行器配置（eef_profile 的 TCP 偏移与接近模式）"
                "实时求解无碰撞抵近位姿并输出 control/eef 到 ik 或 servo_eef；"
                "直连 eef_grasp 的 control/grasp 与 state/grasp 后：\n"
                "- 抓取物体必须优先调用 pick 一键完成（抵近→预张手→推进→抓握→抬升）；\n"
                "- 放置手中物体（放到桌面原位/左移/右移/放到另一物体上/容器内/物体旁）必须优先调用 place"
                "（如 relation='table' + offset_xyz=[0, 0.15, 0] 或 relation='on'/'into'/'left_of' + target），"
                "它会自动悬停平移、按桌面高度垂直缓降、松手并撤离，切勿用 ik.move_by + retreat + align_and_insert 手动拼凑放下动作；\n"
                "- 仅在需要精细人工单步调试时再分步调用 approach / align_and_insert / retreat。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start",
                            "stop",
                            "list_visible_objects",
                            "approach",
                            "align_and_insert",
                            "retreat",
                            "pick",
                            "place",
                            "stop_motion",
                            "set_profile",
                            "pause",
                            "resume",
                            "info",
                            "config",
                        ],
                    },
                    "target": {
                        "type": "string",
                        "description": (
                            "目标物体名称或 list_visible_objects 返回的 key（如 bottle#bright muted cyan，用于 approach / pick / place）"
                        ),
                    },
                    "arm": {
                        "type": "string",
                        "default": "auto",
                        "description": "目标机械臂：auto（默认，双臂按目标左右自动选最近臂）或 arm_l / arm_r / left / right",
                    },
                    "standoff_m": {
                        "type": "number",
                        "description": "本次抵近的 TCP 安全余量（米），不填则沿用当前 eef_profile（带手指末端自动保护下限 >= finger_length + 0.015m）",
                    },
                    "input_topics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "画布启动传入的输入话题列表",
                    },
                    "input_bindings": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "画布启动传入的输入话题与声明格式映射（[{topic, format}]）",
                    },
                    "approach_mode": {
                        "type": "string",
                        "enum": ["auto", *profile_mod.APPROACH_MODES],
                        "default": "auto",
                        "description": (
                            "抵近模式：auto（默认，基于目标前景点云 3D 几何、机械臂可达余裕与周边障碍自动择优方向与俯仰角，"
                            "并在水平躺倒时自动对齐夹爪开合轴）/ lateral（外侧斜向包抄，适合灵巧手）/ side（肩向侧抓）/ "
                            "top_down（俯抓）/ front / direct / custom"
                        ),
                    },
                    "profile": {
                        "description": (
                            "末端执行器配置：预设名（parallel_gripper / dexterous_hand / suction / bare_flange）"
                            "或完整 motus.eef_profile/1 字典"
                        ),
                    },
                    "insert_depth_m": {
                        "type": "number",
                        "description": "align_and_insert 沿 +Z_tcp 推进的距离（米），默认取当前 eef_profile.insert_depth_m",
                    },
                    "offset_tcp": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选：手/夹爪驱动计算出的 TCP 局部微调偏移 [dx, dy, dz]（米）",
                    },
                    "rot_tcp": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选：TCP 局部微调旋转 [droll, dpitch, dyaw]（弧度）",
                    },
                    "refine_visual": {
                        "type": "boolean",
                        "description": "推进前是否用最新视觉目标做横向微调对准（默认 true，近距深度盲区自动跳过）",
                    },
                    "distance_m": {
                        "type": "number",
                        "description": "retreat 回退/抬升距离（米），默认取当前 eef_profile.retreat_m",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["up", "axial"],
                        "default": "up",
                        "description": "retreat 方向：up（垂直向上，默认）或 axial（沿 -Z_tcp 轴向退回）",
                    },
                    "retreat_m": {
                        "type": "number",
                        "description": "pick 抓稳后自动垂直抬升的高度（米），默认取当前 eef_profile.retreat_m",
                    },
                    "grasp_type": {
                        "type": "string",
                        "enum": ["auto", "power", "pinch", "wide", "support"],
                        "default": "auto",
                        "description": "pick 透传给末端抓取卡的手型：auto（按目标宽度自动选）/ power / pinch / wide / support",
                    },
                    "force_level": {
                        "type": "string",
                        "enum": ["gentle", "medium", "firm"],
                        "default": "medium",
                        "description": "pick 透传给末端抓取卡的力度档位：gentle（轻柔）/ medium（适中）/ firm（紧握）",
                    },
                    "relation": {
                        "type": "string",
                        "enum": list(policy_mod.PLACE_RELATIONS),
                        "default": "on",
                        "description": (
                            "place 相对目标的放置关系：on（目标顶面，如盘子/书/盒子上面）| into（放进容器/篮子里）| "
                            "left_of / right_of / front_of（目标旁边的桌面上）| table（直接放回桌面，可配合 offset_xyz 平移）"
                        ),
                    },
                    "offset_xyz": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选：place 在基坐标系下的落点微调/平移 [dx, dy, dz]（米），如 relation='table', offset_xyz=[0, 0.2, 0] 表示左移 20 cm 放下",
                    },
                    "release_clearance_m": {
                        "type": "number",
                        "default": 0.015,
                        "description": "place 释放前被抓物底面距支承面的缓冲高度（米，默认 0.015，防硬砸）",
                    },
                    "auto_release": {
                        "type": "boolean",
                        "default": True,
                        "description": "place 到位后是否经 control/grasp 自动调用 eef_grasp.release 并沿 -Z_tcp 轴向撤离（默认 true；未连 state/grasp 时可设为 false 仅移动到放置位）",
                    },
                    "control_interface": {"type": "object"},
                    "camera_info": {"type": "object"},
                    "eef_profile": {"type": "object"},
                },
                "required": ["action"],
                "x-action-params": {
                    "list_visible_objects": {
                        "params": [],
                        "description": "列出当前视野中稳定可见的物体及其 3D 坐标（在基坐标系下，若有外参）",
                    },
                    "approach": {
                        "params": ["target", "arm", "standoff_m", "approach_mode", "profile"],
                        "description": (
                            "视觉伺服驱动机械臂安全抵近到目标的预抓取位（TCP 停在目标前 standoff_m 处，"
                            "自动按当前手/夹爪的 eef_profile 换算为法兰位姿并先走安全过渡高度防扫桌）。"
                            "异步完成并通过 ACP 返回目标 3D 坐标与当前 TCP/法兰位姿，供手/夹爪驱动衔接抓取。"
                        ),
                    },
                    "align_and_insert": {
                        "params": ["insert_depth_m", "offset_tcp", "rot_tcp", "arm", "refine_visual"],
                        "description": (
                            "从抵近位做精细对准并沿 +Z_tcp 推进进入抓取区（可传入由手/夹爪驱动计算的 "
                            "offset_tcp 偏移）；在同一条 control/eef 流上执行，不与 servo 抢控制锁。"
                        ),
                    },
                    "retreat": {
                        "params": ["distance_m", "direction", "arm"],
                        "description": "保持当前抓握姿态安全抬升（up）或沿接近轴后撤（axial）",
                    },
                    "pick": {
                        "params": ["target", "arm", "standoff_m", "approach_mode", "retreat_m", "grasp_type", "force_level"],
                        "description": (
                            "一键闭环抓取（需在画布上将 armnavi 的 control/grasp 与 eef_grasp 的 state/grasp 互联）："
                            "自动串行完成视觉抵近（带深度桌面/障碍避障）→ 预张手形 → 精细推进 → 抓握校验 → 安全抬升，"
                            "一次 ACP 回调返回完整结果，无需 decision_core 分步微操。"
                        ),
                    },
                    "place": {
                        "params": ["target", "relation", "offset_xyz", "arm", "retreat_m", "release_clearance_m", "auto_release"],
                        "description": (
                            "一键闭环视觉放置（通用支持灵巧手/夹爪/吸盘与不同尺寸/形状持物）："
                            "先锁定目标物体 3D 位置与顶面高度 → 按抓取瞬间记录的持物中心/底面偏置高空避障平移到正上方 → "
                            "垂直缓降到支承面 → 自动调用 release 松手 → 沿 -Z_tcp 轴向安全撤离。"
                            "支持放到某物体上面（on）、容器内（into）、旁边（left_of/right_of/front_of）或相对桌面平移放下（table + offset_xyz）。"
                        ),
                    },
                    "set_profile": {
                        "params": ["profile"],
                        "description": "切换或更新当前末端执行器几何配置（preset 名或 motus.eef_profile/1 对象）",
                    },
                    "stop_motion": {"params": [], "description": "立即停止当前机械臂抵近/推进运动并保持"},
                    "pause": {"params": [], "description": "暂停当前运动，保留任务"},
                    "resume": {"params": [], "description": "恢复已暂停的运动"},
                    "info": {"params": [], "description": "查询当前运行状态、跟踪目标、深度桌面/障碍物、eef_profile 与降级告警"},
                },
                "x-completion": {
                    "actions": ["approach", "align_and_insert", "retreat", "pick", "place"],
                    "timeout": 180,
                },
                "x-hooks": {
                    "on_interrupt_all": {"action": "stop_motion"},
                    "on_interrupt_motion": {"action": "stop_motion"},
                },
                "x-is-dangerous": True,
                "x-resource": self._resources(),
            },
            # Concise high-signal knobs; defaults MUST match actucore/config.yaml.
            "configSchema": {
                "type": "object",
                "properties": {
                    "rate_hz": {
                        "type": "number",
                        "default": 15,
                        "description": "指令发布频率（Hz），受下游 max_hz 限制",
                        "scope": "instance",
                    },
                    "profile_preset": {
                        "type": "string",
                        "enum": list(profile_mod.PRESETS.keys()),
                        "default": "parallel_gripper",
                        "description": "未收到手/夹爪驱动声明时的默认末端几何预设",
                        "scope": "instance",
                    },
                    "standoff_m": {
                        "type": "number",
                        "default": 0.10,
                        "description": "抵近位 TCP 距目标的安全余量（米）",
                        "scope": "instance",
                    },
                    "min_table_z_m": {
                        "type": ["number", "null"],
                        "default": None,
                        "description": "末端允许到达的最低高度（米，基坐标系 Z），留空/null 表示按坐标系自动（base_link 默认 0.02 m，非地面系优先用深度桌面检测）",
                        "scope": "instance",
                    },
                    "camera_mount": {
                        "type": "string",
                        "enum": ["auto", "eye_to_hand", "eye_in_hand"],
                        "default": "auto",
                        "description": "相机安装方式（优先采纳 camera_info.extrinsics 声明）",
                        "scope": "instance",
                    },
                    "auto_table_avoidance": {
                        "type": "boolean",
                        "default": True,
                        "description": "是否启用深度图自动桌面高度与桌沿前沿检测（防撞桌、免手填）",
                        "scope": "instance",
                    },
                    "require_table_surface": {
                        "type": "boolean",
                        "default": False,
                        "description": "非地面坐标系未配置 min_table_z_m 时，看不到桌面是否强制拒动（false=默认允许无桌面场景按地面/工作空间下界与 3D 障碍物保护运行；true=纯桌面作业严格防漏检）",
                        "scope": "instance",
                    },
                    "obstacle_avoidance": {
                        "type": "boolean",
                        "default": True,
                        "description": "是否启用桌上非目标障碍物检测与自动抬高/侧绕避障",
                        "scope": "instance",
                    },
                },
                "required": [],
            },
            "topic_out": [
                {
                    "topic": self._topic,
                    "format": TOPIC_FORMAT,
                    "desc": "motus.control/1 eef_pose 末端位姿指令流（接入 ik 或 servo_eef）",
                },
                {
                    "topic": self._view_topic,
                    "format": "image/jpeg",
                    "desc": "3D 目标、桌面检测、障碍物与 TCP 抵近位调试叠加画面（只给人看）",
                },
                {
                    "topic": self._grasp_topic,
                    "format": GRASP_TOPIC_FORMAT,
                    "desc": "可选：通用抓取指令（motus.grasp/1，接入 eef_grasp 等手/夹爪驱动实现一键 pick）",
                },
            ],
            "topic_in": [
                {"format": "data/json", "desc": "vop 目标检测结果（必需）"},
                {"format": "image/jpeg", "desc": "原始相机画面（可选，用于 /view 调试叠加图）"},
                {"format": "image/depth-zlib", "desc": "对齐深度图（uint16 mm zlib，附带内参与动态外参）"},
                {"format": "state/eef", "desc": "机械臂末端位姿反馈（连接 ik 的 state/eef 输出，实时闭环跟踪）"},
                {"format": GRASP_STATE_FORMAT, "desc": "可选：末端执行器抓取反馈（连接 eef_grasp 的 state/grasp 输出）"},
            ],
        }]

    def dispatch(self, name: str, args: dict):
        if name != self.PREFIX:
            return self._error(f"未知工具：{name!r}")
        action = (args or {}).get("action") or name
        if action == "start":
            return self._start(args or {})
        if action == "stop":
            return self._stop()
        if action == "list_visible_objects":
            return self._list_visible_objects()
        if action == "approach":
            return self._approach(args or {})
        if action == "align_and_insert":
            return self._align_and_insert(args or {})
        if action == "retreat":
            return self._retreat(args or {})
        if action == "pick":
            return self._pick(args or {})
        if action == "place":
            return self._place(args or {})
        if action == "stop_motion":
            return self._stop_motion()
        if action == "set_profile":
            return self._set_profile(args or {})
        if action == "pause":
            return self._halt(True)
        if action == "resume":
            return self._halt(False)
        if action == "info":
            return self._info()
        if action == "config":
            return self._config_action(args or {})
        return self._error(f"未知动作：{action!r}")

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        """Bundle lifecycle — deliberately inert so container restarts never move an arm."""

    def stop(self):
        self._stop()

    def _capabilities(self) -> dict:
        return {
            "control_mode": CONTROL_MODE,
            "action_dim": ACTION_DIM,
            "control_hz": float(self._cfg.get("rate_hz") or 15.0),
            "chunk_size": 1,
            "model": "arm-visual-servo/1",
        }

    def _start(self, args: dict) -> dict:
        descriptor = args.get("control_interface") or {}
        capabilities = self._capabilities()

        if descriptor:
            mode = str(descriptor.get("mode") or "").strip()
            if mode and mode != CONTROL_MODE:
                return self._error(
                    f"下游 mode 是 {mode!r}，armnavi 输出的是 {CONTROL_MODE!r} —— "
                    "请在 armnavi 与关节 servo 卡片之间接入 ik 卡片，或直接连到 servo_eef 卡片"
                )
            problems = negotiate.check(capabilities, descriptor, label="臂抵近策略")
            if problems:
                return self._error("armnavi 与下游动作空间不匹配：" + "；".join(problems))

        # Rebuild effective policy config from base cfg + downstream limits
        cfg = self._build_policy_config()
        explicit_min_z = self._explicit_min_table_z or (self._cfg.get("min_table_z_m") is not None)
        self._explicit_min_table_z = explicit_min_z
        limit_notes = policy_mod.adopt_descriptor(cfg, descriptor, explicit_min_table_z=explicit_min_z)
        expected_frame = str(descriptor.get("frame") or self._cfg.get("frame") or "base_link").strip() or "base_link"

        # Adopt end-effector profile: canvas/driver declaration > card config > preset
        profile_notes: list[str] = []
        raw_driver_profile = args.get("eef_profile")
        adopted_driver_profile: profile_mod.EEFProfile | None = None
        if isinstance(raw_driver_profile, dict) and raw_driver_profile:
            try:
                active_profile = profile_mod.parse_profile(raw_driver_profile, default_source="driver")
                adopted_driver_profile = active_profile
            except profile_mod.ProfileError as exc:
                return self._error(f"末端执行器 eef_profile 声明无效：{exc}")
        else:
            try:
                active_profile = self._initial_profile()
            except profile_mod.ProfileError as exc:
                return self._error(f"卡片 eef_profile 配置无效：{exc}")
            if active_profile.source == "preset":
                profile_notes.append(
                    f"未收到手/夹爪驱动的 eef_profile 声明 —— 暂按预设 {active_profile.name!r} "
                    f"（tcp_offset={list(active_profile.tcp_offset[:3])}, standoff={active_profile.standoff_m:g}m）运行"
                )

        rate = negotiate.effective_rate(capabilities, descriptor, self._cfg.get("rate_hz"))
        ttl = negotiate.ttl_ms(rate, descriptor)

        inputs = list(args.get("input_topics") or [])
        single = args.get("input_topic")
        if single and single not in inputs:
            inputs.insert(0, single)
        for topic in inputs:
            if not isinstance(topic, str) or not topic.startswith("/"):
                return self._error(f"无效的输入话题 {topic!r}（必须为以 '/' 开头的绝对 ROS 话题）")

        with self._lock:
            if self._running:
                return self._error("already running")
            self._descriptor = dict(descriptor)
            self._config = cfg
            self._profile = active_profile
            self._active_profile_base = adopted_driver_profile
            self._limit_notes = limit_notes
            self._profile_notes = profile_notes
            self._expected_frame = expected_frame
            self._rate_hz = rate
            self._ttl_ms = ttl
            self._seq = 0
            self._published = 0
            self._paused = False
            self._last_error = ""
            self._acp_failures = 0
            self._last_decision = None
            self._last_tick = 0.0
            self._state_gen += 1
            self._state = policy_mod.State(
                frame=expected_frame,
                profile=active_profile,
                tracker=TargetTracker3D(policy_mod.tracker_config_from(cfg)),
            )

        # Build ROS node, bind inputs, and validate camera geometry BEFORE adding the
        # node to the executor or setting `_running = True`, so callbacks/ticks never
        # race against half-initialized camera/binding state.
        try:
            self._open_ros(register_executor=False)
            binding, bind_err = self._bind_inputs(
                inputs, args.get("camera_info"), args.get("input_bindings")
            )
        except Exception as exc:  # noqa: BLE001
            self._unwind()
            return self._error(f"启动失败：{exc}")

        if bind_err:
            self._unwind()
            return self._error(bind_err)

        cam_err = self._adopt_camera(
            args.get("camera_info"),
            binding,
            expected_frame=expected_frame,
            require_extrinsics=bool(descriptor),
        )
        if cam_err:
            self._unwind()
            return self._error(cam_err)

        # Subscribe to dynamic body_mount topic if camera declared one
        if self._dynamic_mount_topic and self._node is not None:
            from std_msgs.msg import String

            self._node.create_subscription(
                String, self._dynamic_mount_topic, self._on_mount_msg, _sensor_qos()
            )
            binding["camera_mount"] = self._dynamic_mount_topic

        with self._lock:
            self._binding = binding
            self._running = True
            node = self._node
        if node is not None and self._executor is not None:
            self._executor.add_node(node)
        log.info(
            "armnavi started: topic=%s %.1f Hz profile=%s frame=%s inputs=%s",
            self._topic,
            rate,
            active_profile.name,
            expected_frame,
            binding,
        )
        return {
            "state": "running",
            "topic": self._topic,
            "rate_hz": rate,
            "ttl_ms": ttl,
            "frame": expected_frame,
            "profile": active_profile.to_dict(),
            "inputs": binding,
            "degraded": self._degradations(),
        }

    def _adopt_camera(
        self,
        declarations,
        binding: dict,
        *,
        expected_frame: str,
        require_extrinsics: bool,
    ) -> str:
        depth_topic = binding.get("depth_map") or ""
        objects_topic = binding.get("objects") or ""
        depth_decl = camera_mod.for_topic(declarations, depth_topic) if depth_topic else {}
        objects_decl = camera_mod.for_topic(declarations, objects_topic) if objects_topic else {}

        # Verify both RGB detections and metric depth originate from the same lens
        depth_id = camera_mod.camera_id(depth_decl)
        objects_id = camera_mod.camera_id(objects_decl)
        if depth_id and objects_id and depth_id != objects_id:
            return (
                f"两路视觉输入来自不同相机：检测结果来自 {objects_id}，深度图来自 {depth_id}。"
                "3D 反投影要求 RGB 检测与深度图来自同一镜头，请检查画布连线"
            )

        primary_decl = depth_decl or objects_decl
        intr, notes = camera_mod.parse_intrinsics(
            primary_decl,
            fallback_half_fov_rad=float(self._cfg.get("fallback_half_fov_rad", 0.60)),
        )

        # Resolve extrinsics: 1) camera_info.extrinsics  2) vendor.body_mount  3) card config
        extrinsics: camera_mod.Extrinsics | None = None
        dynamic_topic = ""
        decl_extr, decl_err = camera_mod.extract_declared_extrinsics(primary_decl)
        if decl_err:
            return f"相机的 camera_info.extrinsics 声明无效：{decl_err}"
        if decl_extr is not None:
            extrinsics = decl_extr
        else:
            # Also inspect objects_decl in case extrinsics was carried on RGB/VOP branch
            decl_extr2, decl_err2 = camera_mod.extract_declared_extrinsics(objects_decl)
            if decl_err2:
                return f"检测上游的 camera_info.extrinsics 声明无效：{decl_err2}"
            if decl_extr2 is not None:
                extrinsics = decl_extr2

        if extrinsics is None:
            mount_topic, mount_validated = camera_mod.body_mount_info(
                primary_decl, expected_parent_frame=expected_frame
            )
            if not mount_topic:
                mount_topic, mount_validated = camera_mod.body_mount_info(
                    objects_decl, expected_parent_frame=expected_frame
                )
            if mount_topic:
                dynamic_topic = mount_topic
                if mount_validated is False:
                    notes.append(
                        f"动态相机外参 {mount_topic} 声明 accuracy_validated=false（尚未完成真机全位姿标定校验，请低速验证投影对齐）"
                    )

        if extrinsics is None and not dynamic_topic:
            cfg_extr = self._cfg.get("camera_extrinsics")
            cfg_mount = str(self._cfg.get("camera_mount") or "auto").strip().lower()
            if isinstance(cfg_extr, dict) and cfg_extr:
                try:
                    extrinsics = camera_mod.parse_extrinsics(
                        cfg_extr,
                        default_mount="" if cfg_mount == "auto" else cfg_mount,
                        default_parent_frame=expected_frame,
                        default_source="config",
                    )
                    notes.append(
                        f"相机未声明 extrinsics，当前使用卡片手动配置的 {extrinsics.mount} 外参"
                        f"（parent_frame={extrinsics.parent_frame}）"
                    )
                except camera_mod.CameraGeometryError as exc:
                    return f"卡片 camera_extrinsics 配置无效：{exc}"

        if extrinsics is not None and extrinsics.mount == "eye_to_hand":
            if expected_frame and extrinsics.parent_frame != expected_frame:
                return (
                    f"相机外参坐标系不匹配：camera extrinsics.parent_frame 是 "
                    f"{extrinsics.parent_frame!r}，而下游控制坐标系是 {expected_frame!r}。"
                    "坐标系不一致会把机械臂送到错误位置"
                )

        if extrinsics is None and not dynamic_topic:
            msg = (
                "未获取到相机手眼外参（camera_info.extrinsics / body_mount / camera_extrinsics 均缺失）。"
                "3D 机械臂不允许猜测外参 —— 请在相机驱动声明 extrinsics，或在卡片配置中填写标定外参"
            )
            if require_extrinsics:
                return msg
            notes.append(msg)

        obj_w = int(objects_decl.get("width") or intr.width or 0)
        obj_h = int(objects_decl.get("height") or intr.height or 0)
        with self._obs_lock:
            self._intrinsics = intr
            self._objects_frame = (obj_w, obj_h)
            self._extrinsics = extrinsics
            self._extrinsics_ms = int(time.time() * 1000) if extrinsics is not None else 0
            self._dynamic_mount_topic = dynamic_topic
        self._camera_notes = notes
        return ""

    def _normalise_boxes(self, payload: dict) -> dict:
        """Convert VOP pixel `bbox` [x1, y1, x2, y2] into normalized `bbox_norm` in [0, 1]."""
        objects = (payload or {}).get("objects")
        if not isinstance(objects, list):
            return payload
        with self._obs_lock:
            w, h = self._objects_frame
            if not (w and h) and self._intrinsics is not None:
                w, h = int(self._intrinsics.width), int(self._intrinsics.height)
            if not (w and h) and self._depth_map is not None:
                h, w = int(self._depth_map.shape[0]), int(self._depth_map.shape[1])
        payload_units = str((payload or {}).get("bbox_units") or "").strip().lower()
        for obj in objects:
            if not isinstance(obj, dict) or obj.get("bbox_norm"):
                continue
            box = obj.get("bbox")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                continue
            units = str(obj.get("bbox_units") or payload_units).strip().lower()
            if units in ("norm", "normalized"):
                obj["bbox_norm"] = [
                    max(0.0, min(1.0, x1)),
                    max(0.0, min(1.0, y1)),
                    max(0.0, min(1.0, x2)),
                    max(0.0, min(1.0, y2)),
                ]
            elif w > 0 and h > 0:
                # VOP `bbox` contract is pixel coordinates `[x1, y1, x2, y2]` whenever
                # frame dimensions are known; never guess units from numeric magnitude.
                obj["bbox_norm"] = [
                    max(0.0, min(1.0, x1 / w)),
                    max(0.0, min(1.0, y1 / h)),
                    max(0.0, min(1.0, x2 / w)),
                    max(0.0, min(1.0, y2 / h)),
                ]
        return payload

    # ── Actions ──────────────────────────────────────────────────────────────

    def _list_visible_objects(self) -> dict:
        with self._obs_lock:
            frames = list(self._recent)
            depth_map = self._depth_map
            intr = self._intrinsics
            extr = self._extrinsics
            flange = self._live_flange_pose_locked("")
        if not frames:
            if not self._running:
                return {"objects": [], "frames": 0, "message": "卡片未在运行（state=idle）"}
            return {"objects": [], "frames": 0, "message": "尚未收到 vop 检测结果"}

        need = max(1, min(len(frames), int(round(len(frames) * self._config.confirm_hits / max(1, self._config.confirm_window)))))
        items = policy_mod.stable_objects(
            frames, min_frames=need, min_confidence=self._config.min_confidence
        )
        flange_mat = geom_mod.pose_to_matrix(flange) if flange is not None else None
        out = []
        for item in items:
            entry: dict = {
                "key": item["key"],
                "name": item["name"],
                "color": item["color"],
                "confidence": item["confidence"],
                "stability": f"{item['seen_in_frames']}/{item['of_frames']} 帧",
            }
            if depth_map is not None and intr is not None:
                sample = depth_mod.sample_target(
                    item["object"],
                    depth_map,
                    intr,
                    min_depth_m=self._config.min_depth_m,
                    max_depth_m=max(self._config.max_depth_m, 5.0),
                )
                if sample is not None:
                    entry["depth_m"] = sample.depth_m
                    entry["extent_m"] = list(sample.extent_m)
                    if extr is not None:
                        try:
                            p_base = camera_mod.camera_to_base_3d(
                                sample.point_cam, extr, flange_matrix_base=flange_mat
                            )
                            entry["position_base"] = [round(float(v), 4) for v in p_base]
                            entry["frame"] = self._expected_frame
                            pts_base = None
                            if sample.points_cam is not None and sample.points_cam.shape[0] >= 12:
                                try:
                                    T_body_cam = camera_mod.resolve_body_from_camera(
                                        extr, flange_matrix_base=flange_mat
                                    )
                                    pts_base = sample.points_cam @ T_body_cam[:3, :3].T + T_body_cam[:3, 3]
                                except camera_mod.CameraGeometryError:
                                    pts_base = None
                            faces_info = depth_mod.compute_object_contact_faces(
                                pts_base, p_base, extent_2d=sample.extent_m
                            )
                            entry["size_m"] = faces_info["size_m"]
                            entry["yaw_deg"] = faces_info["yaw_deg"]
                            entry["faces_m"] = faces_info["faces_m"]
                            best_arm = policy_mod.select_best_arm(p_base, self._config)
                            sh, reach = policy_mod.arm_reach_spec(self._config, best_arm)
                            if reach > 1e-6:
                                d_sh = math.sqrt(
                                    (float(p_base[0]) - sh[0]) ** 2
                                    + (float(p_base[1]) - sh[1]) ** 2
                                    + (float(p_base[2]) - sh[2]) ** 2
                                )
                                arm_prof = self._profile.for_arm(best_arm)
                                tcp_len = math.sqrt(
                                    float(arm_prof.tcp_offset[0]) ** 2
                                    + float(arm_prof.tcp_offset[1]) ** 2
                                    + float(arm_prof.tcp_offset[2]) ** 2
                                )
                                entry["reachable"] = bool(d_sh <= reach * 1.05 + tcp_len)
                                if best_arm:
                                    entry["suggested_arm"] = best_arm
                        except camera_mod.CameraGeometryError:
                            pass
            out.append(entry)
        return {
            "objects": out,
            "count": len(out),
            "frames": len(frames),
            "degraded": self._degradations(),
        }

    def _set_profile(self, args: dict) -> dict:
        raw = args.get("profile")
        if raw is None:
            return self._error("set_profile 需要 profile 参数（预设名或 motus.eef_profile/1 字典）")
        if isinstance(raw, str) and raw.strip().startswith("{"):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                return self._error(f"profile JSON 解析失败：{exc}")
        try:
            new_profile = profile_mod.parse_profile(raw, base=self._profile, default_source="action_override")
        except profile_mod.ProfileError as exc:
            return self._error(str(exc))
        with self._lock:
            self._profile = new_profile
            self._active_profile_base = new_profile
            self._state.profile = new_profile.for_arm(self._state.arm)
            self._state.cmd_tcp_pose = None
            self._state.goal_tcp_pose = None
            self._state.pre_lift_flange = None
            self._state.transit_z_m = None
            self._approach_profile_base = new_profile
            if new_profile.source in ("driver", "cad", "measured"):
                self._profile_notes = []
            else:
                self._profile_notes = [
                    f"末端执行器配置已通过 set_profile 切换为 {new_profile.name!r} "
                    f"（source={new_profile.source}, standoff={new_profile.standoff_m:g}m）"
                ]
        return {"ok": True, "profile": new_profile.to_dict()}

    def _cancel_active_acp(self, reason: str) -> None:
        with self._lock:
            old_id, self._acp_action_id = self._acp_action_id, ""
            old_action, self._acp_action_name = self._acp_action_name, ""
        if old_id:
            result = {"status": "cancelled", "action": old_action, "reason": reason}
            threading.Thread(
                target=self._post_acp, args=(old_id, "failed", result), daemon=True, name="armnavi_acp"
            ).start()

    def _approach(self, args: dict, *, pick_opts: dict | None = None) -> dict:
        target = str(args.get("target") or "").strip()
        if not target:
            return self._error("approach 需要 target —— 一个 vop 认得的目标名或 key")
        raw_arm = str(args.get("arm") or "").strip()
        arm = "" if raw_arm.lower() == "auto" else raw_arm
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行，请先在画布上启动"}
            if not arm and len(self._config.arm_workspaces) == 1:
                arm = next(iter(self._config.arm_workspaces))
            root_profile = self._profile

        # Build per-call profile (merging optional profile / standoff_m / approach_mode)
        try:
            call_base = (
                profile_mod.parse_profile(args["profile"], base=root_profile, default_source="action_override")
                if args.get("profile") is not None
                else root_profile
            )
            overrides = {}
            if args.get("standoff_m") is not None:
                overrides["standoff_m"] = args["standoff_m"]
            raw_mode = str(args.get("approach_mode") or "").strip().lower()
            if raw_mode and raw_mode != "auto":
                overrides["approach_mode"] = raw_mode
            eff_profile = call_base.for_arm(arm)
            if overrides:
                eff_profile = profile_mod.parse_profile(overrides, base=eff_profile, default_source="action_override")
            # Guard against callers (e.g. LLM retries) overriding standoff_m smaller than
            # protruding fingertip length, which would sweep fingers into the object before insert.
            if args.get("standoff_m") is not None and eff_profile.finger_length_m > 0.02:
                min_safe_standoff = round(float(eff_profile.finger_length_m) + 0.015, 4)
                if eff_profile.standoff_m < min_safe_standoff:
                    eff_profile = profile_mod.parse_profile(
                        {"standoff_m": min_safe_standoff},
                        base=eff_profile,
                        default_source="action_override",
                    )
                    overrides["standoff_m"] = min_safe_standoff
        except profile_mod.ProfileError as exc:
            return self._error(str(exc))

        with self._obs_lock:
            has_extr = self._extrinsics is not None or bool(self._dynamic_mount_topic)
        if not has_extr:
            return self._error("缺少相机手眼外参，无法执行 3D 视觉抵近")

        self._cancel_active_acp("被新的 approach 任务替代")
        action_id = f"armnavi_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._clear_pick_locked()
            prev_handoff = self._state.last_handoff
            self._approach_profile_base = call_base
            self._approach_overrides = dict(overrides)
            self._state_gen += 1
            self._state = policy_mod.State(
                mode=policy_mod.MODE_APPROACH,
                target=target,
                arm=arm,
                frame=self._expected_frame,
                profile=eff_profile,
                tracker=TargetTracker3D(policy_mod.tracker_config_from(self._config)),
                last_handoff=prev_handoff,
                auto_approach_mode=(not raw_mode or raw_mode == "auto"),
            )
            self._paused = False
            self._acp_action_id = action_id
            if pick_opts is not None:
                self._pick_active = True
                self._pick_stage = "approach"
                self._pick_opts = dict(pick_opts)
                self._acp_action_name = "pick"
            else:
                self._acp_action_name = "approach"

        log.info(
            "armnavi approach: target=%r arm=%r profile=%s standoff=%.3fm mode=%s",
            target, arm or "auto", eff_profile.name, eff_profile.standoff_m, eff_profile.approach_mode,
        )
        return {
            "state": "running",
            "action": "approach",
            "action_id": action_id,
            "target": target,
            "arm": arm or "auto",
            "topic": self._topic,
            "profile": eff_profile.to_dict(),
            "degraded": self._degradations(),
        }

    def _align_and_insert(self, args: dict) -> dict:
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行，请先在画布上启动"}
            last_handoff = self._state.last_handoff
            last_target = self._state.target
            last_target_base = self._state.last_target_base
            raw_arm = str(args.get("arm") or "").strip()
            if raw_arm.lower() == "auto":
                raw_arm = ""
            arm = raw_arm or (last_handoff.arm if last_handoff else "")
            eff_profile = (self._approach_profile_base or self._profile).for_arm(arm)

        raw_depth = args.get("insert_depth_m")
        if raw_depth is None:
            insert_depth = eff_profile.insert_depth_m
        elif type(raw_depth) is bool:
            return self._error(f"insert_depth_m 不接受布尔值，收到 {raw_depth!r}")
        else:
            try:
                insert_depth = float(raw_depth)
            except (TypeError, ValueError):
                return self._error(f"insert_depth_m 必须为非负有限数值，收到 {raw_depth!r}")
        if not math.isfinite(insert_depth) or insert_depth < 0.0:
            return self._error(f"insert_depth_m 必须为非负有限数值，收到 {raw_depth!r}")

        raw_off = args.get("offset_tcp")
        if isinstance(raw_off, str) and raw_off.strip().startswith("["):
            try:
                raw_off = json.loads(raw_off)
            except json.JSONDecodeError:
                pass
        if raw_off is None:
            offset_tcp = (0.0, 0.0, 0.0)
        elif isinstance(raw_off, (list, tuple)) and len(raw_off) == 3 and geom_mod.is_finite_seq(raw_off):
            offset_tcp = (float(raw_off[0]), float(raw_off[1]), float(raw_off[2]))
        else:
            return self._error(f"offset_tcp 必须是 3 维有限数组 [dx, dy, dz]，收到 {raw_off!r}")

        raw_rot = args.get("rot_tcp")
        if isinstance(raw_rot, str) and raw_rot.strip().startswith("["):
            try:
                raw_rot = json.loads(raw_rot)
            except json.JSONDecodeError:
                pass
        if raw_rot is None:
            rot_tcp = (0.0, 0.0, 0.0)
        elif isinstance(raw_rot, (list, tuple)) and len(raw_rot) == 3 and geom_mod.is_finite_seq(raw_rot):
            rot_tcp = (float(raw_rot[0]), float(raw_rot[1]), float(raw_rot[2]))
        else:
            return self._error(f"rot_tcp 必须是 3 维有限数组 [droll, dpitch, dyaw]，收到 {raw_rot!r}")

        self._cancel_active_acp("被新的 align_and_insert 任务替代")
        refine_visual = bool(args.get("refine_visual", True))
        action_id = f"armnavi_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._clear_pick_locked()
            ins_tracker = TargetTracker3D(policy_mod.tracker_config_from(self._config))
            if refine_visual and last_handoff is not None:
                # Seed confirmed track at approach handoff so tick 1 can fuse live detections
                # for lateral refinement instead of needing confirm_hits=3 before freezing goal.
                ins_tracker.seed_confirmed(
                    last_handoff.target_position_base,
                    extent_m=last_handoff.target_extent_m,
                )
            self._state_gen += 1
            self._state = policy_mod.State(
                mode=policy_mod.MODE_ALIGN_INSERT,
                target=last_target,
                arm=arm,
                frame=self._expected_frame,
                profile=eff_profile,
                tracker=ins_tracker,
                insert_depth_m=insert_depth,
                insert_offset_tcp=offset_tcp,
                insert_rot_tcp=rot_tcp,
                refine_visual=refine_visual,
                last_target_base=last_target_base,
                last_handoff=last_handoff,
            )
            self._paused = False
            self._acp_action_id = action_id
            self._acp_action_name = "align_and_insert"

        return {
            "state": "running",
            "action": "align_and_insert",
            "action_id": action_id,
            "arm": arm,
            "insert_depth_m": insert_depth,
            "offset_tcp": list(offset_tcp),
            "refine_visual": refine_visual,
        }

    def _retreat(self, args: dict) -> dict:
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行，请先在画布上启动"}
            last_handoff = self._state.last_handoff
            last_target = self._state.target
            last_target_base = self._state.last_target_base
            raw_arm = str(args.get("arm") or "").strip()
            if raw_arm.lower() == "auto":
                raw_arm = ""
            arm = raw_arm or (last_handoff.arm if last_handoff else "")
            eff_profile = (self._approach_profile_base or self._profile).for_arm(arm)

        raw_dist = args.get("distance_m")
        if raw_dist is None:
            dist = eff_profile.retreat_m
        elif type(raw_dist) is bool:
            return self._error(f"distance_m 不接受布尔值，收到 {raw_dist!r}")
        else:
            try:
                dist = float(raw_dist)
            except (TypeError, ValueError):
                return self._error(f"distance_m 必须为正数，收到 {raw_dist!r}")
        if not math.isfinite(dist) or dist <= 0.0:
            return self._error(f"distance_m 必须为正数，收到 {raw_dist!r}")
        direction = str(args.get("direction") or "up").strip().lower()
        if direction not in ("up", "axial"):
            return self._error(f"direction 必须为 'up' 或 'axial'，收到 {direction!r}")

        self._cancel_active_acp("被新的 retreat 任务替代")
        action_id = f"armnavi_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._clear_pick_locked()
            self._state_gen += 1
            self._state = policy_mod.State(
                mode=policy_mod.MODE_RETREAT,
                target=last_target,
                arm=arm,
                frame=self._expected_frame,
                profile=eff_profile,
                retreat_distance_m=dist,
                retreat_direction=direction,
                last_target_base=last_target_base,
                last_handoff=last_handoff,
            )
            self._paused = False
            self._acp_action_id = action_id
            self._acp_action_name = "retreat"

        return {
            "state": "running",
            "action": "retreat",
            "action_id": action_id,
            "arm": arm,
            "distance_m": dist,
            "direction": direction,
        }

    def _clear_pick_locked(self) -> None:
        self._pick_active = False
        self._pick_stage = ""
        self._pick_req_id = ""
        self._pick_req_sent_mono = 0.0
        self._pick_req_retry_mono = 0.0
        self._pick_req_payload = None
        self._pick_opts = {}
        self._pick_handoff = None
        self._pick_grasp_result = None
        self._place_active = False
        self._place_stage = ""
        self._place_opts = {}
        self._place_summary = None
        self._place_release_result = None

    @staticmethod
    def _side_from_arm(arm: str) -> str:
        low = str(arm or "").strip().lower()
        if low.endswith("_l") or "left" in low:
            return "left"
        if low.endswith("_r") or "right" in low:
            return "right"
        return "auto"

    def pop_pending_grasp_command(self) -> dict | None:
        """Pop one queued `motus.grasp/1` command (used by ROS `_tick` and ROS-free tests)."""
        with self._lock:
            if not self._pending_grasp_cmds:
                return None
            return self._pending_grasp_cmds.popleft()

    def _pick(self, args: dict) -> dict:
        target = str(args.get("target") or "").strip()
        if not target:
            return self._error("pick 需要 target —— 一个 vop 认得的目标名或 key")
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行，请先在画布上启动"}
            if not self._binding.get("grasp_state"):
                return self._error(
                    "一键 pick 需要将 armnavi 的 control/grasp 与 eef_grasp 的 state/grasp 互联"
                    "（若未连线，请分步调用 armnavi.approach + eef_grasp.grasp）"
                )
        raw_retreat = args.get("retreat_m")
        retreat_m = None
        if raw_retreat is not None:
            if type(raw_retreat) is bool:
                return self._error(f"retreat_m 不接受布尔值，收到 {raw_retreat!r}")
            try:
                retreat_m = float(raw_retreat)
            except (TypeError, ValueError):
                return self._error(f"retreat_m 必须为正数，收到 {raw_retreat!r}")
            if not math.isfinite(retreat_m) or retreat_m <= 0.0:
                return self._error(f"retreat_m 必须为正数，收到 {raw_retreat!r}")

        pick_opts = {
            "target": target,
            "arm": str(args.get("arm") or "auto").strip(),
            "retreat_m": retreat_m,
            "grasp_type": str(args.get("grasp_type") or "auto").strip(),
            "force_level": str(args.get("force_level") or "medium").strip(),
        }
        # Start with visual approach atomically carrying `pick_opts` under `self._lock`
        ap = self._approach(args, pick_opts=pick_opts)
        if ap.get("state") != "running":
            return ap

        action_id = ap["action_id"]
        log.info(
            "armnavi pick: target=%r arm=%r grasp_type=%s force=%s",
            target, ap.get("arm"), pick_opts["grasp_type"], pick_opts["force_level"],
        )
        return {
            "state": "running",
            "action": "pick",
            "stage": "approach",
            "action_id": action_id,
            "target": target,
            "arm": ap.get("arm", "auto"),
            "grasp_topic": self._grasp_topic,
            "profile": ap.get("profile"),
            "degraded": ap.get("degraded", []),
        }

    def _place(self, args: dict) -> dict:
        target = str(args.get("target") or "").strip()
        relation = str(args.get("relation") or ("on" if target else "table")).strip().lower()
        if relation not in policy_mod.PLACE_RELATIONS:
            return self._error(
                f"place relation 无效：{relation!r}（可选：{', '.join(policy_mod.PLACE_RELATIONS)}）"
            )
        if relation != "table" and not target:
            return self._error(
                f"place(relation={relation!r}) 需要指定目标物体 target（若只想相对当前桌面平移放下，请设 relation='table'）"
            )

        raw_off = args.get("offset_xyz")
        if isinstance(raw_off, str) and raw_off.strip().startswith("["):
            try:
                raw_off = json.loads(raw_off)
            except json.JSONDecodeError:
                pass
        if raw_off is None:
            offset_xyz = (0.0, 0.0, 0.0)
        elif isinstance(raw_off, (list, tuple)) and len(raw_off) == 3 and geom_mod.is_finite_seq(raw_off):
            offset_xyz = (float(raw_off[0]), float(raw_off[1]), float(raw_off[2]))
        else:
            return self._error(f"offset_xyz 必须是 3 维有限数组 [dx, dy, dz]，收到 {raw_off!r}")

        raw_clear = args.get("release_clearance_m")
        if raw_clear is None:
            release_clearance = 0.015
        elif type(raw_clear) is bool:
            return self._error(f"release_clearance_m 不接受布尔值，收到 {raw_clear!r}")
        else:
            try:
                release_clearance = float(raw_clear)
            except (TypeError, ValueError):
                return self._error(f"release_clearance_m 必须为非负有限数值，收到 {raw_clear!r}")
            if not math.isfinite(release_clearance) or not (0.0 <= release_clearance <= 0.10):
                return self._error(f"release_clearance_m 必须在 [0.0, 0.10] 之间，收到 {raw_clear!r}")

        raw_retreat = args.get("retreat_m")
        retreat_m = None
        if raw_retreat is not None:
            if type(raw_retreat) is bool:
                return self._error(f"retreat_m 不接受布尔值，收到 {raw_retreat!r}")
            try:
                retreat_m = float(raw_retreat)
            except (TypeError, ValueError):
                return self._error(f"retreat_m 必须为正数，收到 {raw_retreat!r}")
            if not math.isfinite(retreat_m) or retreat_m <= 0.0:
                return self._error(f"retreat_m 必须为正数，收到 {raw_retreat!r}")

        raw_auto_rel = args.get("auto_release", True)
        if not isinstance(raw_auto_rel, bool):
            return self._error(f"auto_release 必须为布尔值，收到 {raw_auto_rel!r}")
        auto_release = raw_auto_rel

        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行，请先在画布上启动"}
            if auto_release and not self._binding.get("grasp_state"):
                return self._error(
                    "一键 place(auto_release=true) 需要将 armnavi 的 control/grasp 与 eef_grasp 的 state/grasp 互联"
                    "（若未连线，可传 auto_release=false 移动到放置位后再手动 release）"
                )
            held = self._held_payload
            last_handoff = self._state.last_handoff
            raw_arm = str(args.get("arm") or "").strip()
            if raw_arm.lower() == "auto":
                raw_arm = ""
            arm = raw_arm or (held.arm if held and held.arm else "") or (last_handoff.arm if last_handoff else "")
            eff_profile = (self._approach_profile_base or self._profile).for_arm(arm)
            if held is None:
                # Fallback when object was grasped manually or handed to the robot without `pick`
                held = policy_mod.build_held_payload(
                    grasp_tcp_pose=None,
                    target_pos_base=None,
                    handoff=last_handoff,
                    table_z_m=self._last_scene.table.z_m if (self._last_scene and self._last_scene.table) else None,
                    arm=arm,
                )

        self._cancel_active_acp("被新的 place 任务替代")
        action_id = f"armnavi_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._clear_pick_locked()
            self._state_gen += 1
            self._state = policy_mod.State(
                mode=policy_mod.MODE_PLACE,
                target=target,
                arm=arm,
                frame=self._expected_frame,
                profile=eff_profile,
                tracker=TargetTracker3D(policy_mod.tracker_config_from(self._config)),
                place_relation=relation,
                place_offset_xyz=offset_xyz,
                place_release_clearance_m=release_clearance,
                place_held_payload=held,
                last_handoff=last_handoff,
            )
            self._place_active = True
            self._place_stage = "place_move"
            self._place_opts = {
                "target": target,
                "relation": relation,
                "arm": arm,
                "retreat_m": retreat_m,
                "auto_release": auto_release,
            }
            self._paused = False
            self._acp_action_id = action_id
            self._acp_action_name = "place"

        log.info(
            "armnavi place: target=%r relation=%s arm=%r auto_release=%s held=%s",
            target, relation, arm or "auto", auto_release, held.to_dict(),
        )
        return {
            "state": "running",
            "action": "place",
            "stage": "place_move",
            "action_id": action_id,
            "target": target,
            "relation": relation,
            "arm": arm or "auto",
            "auto_release": auto_release,
            "held_payload": held.to_dict(),
            "degraded": self._degradations(),
        }

    def _stop_motion(self) -> dict:
        self._cancel_active_acp("收到 stop_motion 指令")
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            self._clear_pick_locked()
            prev_handoff = self._state.last_handoff
            prev_arm = self._state.arm
            self._state_gen += 1
            self._state = policy_mod.State(
                arm=prev_arm,
                frame=self._expected_frame,
                profile=self._profile.for_arm(prev_arm),
                tracker=TargetTracker3D(policy_mod.tracker_config_from(self._config)),
                last_handoff=prev_handoff,
            )
        return {"state": "running", "message": "已停止机械臂抵近运动，卡片仍在运行"}

    def _halt(self, halted: bool) -> dict:
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            self._paused = bool(halted)
        return {"state": "paused" if halted else "running", "target": self._state.target}

    def _stop(self) -> dict:
        self._cancel_active_acp("卡片已停止")
        with self._lock:
            was_running = self._running
            self._running = False
            self._paused = False
            self._clear_pick_locked()
            self._pending_grasp_cmds.clear()
            self._state_gen += 1
            node, self._node = self._node, None
            timer, self._timer = self._timer, None
            self._publisher = None
            self._grasp_publisher = None
            self._view_publisher = None
            self._scene_estimator.reset()
            self._last_scene = None
            self._last_scene_depth_ms = 0
            self._held_payload = None
            self._view_failed = False
        with self._obs_lock:
            self._objects = None
            self._objects_ms = 0
            self._objects_recv_ms = 0
            self._recent.clear()
            self._depth_map = None
            self._depth_ms = 0
            self._image_jpeg = None
            self._image_ms = 0
            self._eef_poses.clear()
            self._default_eef_pose = None
            self._eef_frame = ""
            self._eef_ms = 0
            self._eef_recv_ms = 0
            self._grasp_state = None
            self._grasp_state_ms = 0
        if not was_running and node is None:
            return {"state": "idle"}
        self._stop_view_thread()
        if timer is not None and node is not None:
            try:
                node.destroy_timer(timer)
            except Exception:  # noqa: BLE001
                pass
        if node is not None:
            try:
                if self._executor is not None:
                    self._executor.remove_node(node)
            except Exception:  # noqa: BLE001
                pass
            try:
                node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        return {"state": "stopped"}

    def _unwind(self):
        self._stop_view_thread()
        self._stop()

    def _config_action(self, args: dict) -> dict:
        changed = {}
        positive_cfg_keys = {
            "max_linear_speed_m_s", "max_angular_speed_rad_s", "insert_speed_m_s",
            "retreat_speed_m_s", "slow_distance_m", "pos_tolerance_m", "rot_tolerance_rad",
            "settle_s", "stuck_timeout_s", "acquire_timeout_s", "gate_radius_m",
            "min_depth_m", "max_depth_m", "max_obs_age_ms", "max_eef_age_ms",
            "confirm_hits", "confirm_window", "max_coast_s",
        }
        nonneg_cfg_keys = {
            "transit_clearance_m", "transit_trigger_xy_m", "min_confidence", "sustain_confidence",
            "table_margin_m", "obstacle_margin_m", "goal_deadband_m", "goal_deadband_rad",
        }
        bool_cfg_keys = {"auto_table_avoidance", "require_table_surface", "obstacle_avoidance"}
        allowed_policy_scalars = positive_cfg_keys | nonneg_cfg_keys | bool_cfg_keys | {"min_table_z_m"}
        try:
            # Validate before mutating any live config (atomic update)
            pending_cfg: dict = {}
            reset_min_table_z = False
            eff_mount = str((args or {}).get("camera_mount") or self._cfg.get("camera_mount", "auto")).strip().lower()
            for key, value in (args or {}).items():
                if value is None:
                    if key == "min_table_z_m":
                        reset_min_table_z = True
                    continue
                if key in ("rate_hz", "profile_preset", "standoff_m", "camera_mount", "camera_extrinsics", "eef_profile"):
                    if key == "rate_hz":
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not (0 < float(value) <= 100):
                            return self._error(f"rate_hz 无效：{value!r}")
                        pending_cfg[key] = float(value)
                    elif key == "profile_preset":
                        profile_mod.parse_profile(str(value))
                        pending_cfg[key] = str(value).strip().lower()
                    elif key == "standoff_m":
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not (0 <= float(value) <= 2.0):
                            return self._error(f"standoff_m 无效：{value!r}")
                        pending_cfg[key] = float(value)
                    elif key == "camera_mount":
                        m = str(value).strip().lower()
                        if m not in ("auto", "eye_to_hand", "eye_in_hand"):
                            return self._error(f"camera_mount 无效：{value!r}")
                        pending_cfg[key] = m
                    elif key == "camera_extrinsics":
                        parsed_ext = camera_mod.parse_extrinsics(
                            value,
                            default_mount="" if eff_mount == "auto" else eff_mount,
                            default_parent_frame=self._expected_frame,
                            default_source="config",
                        )
                        if (
                            parsed_ext.mount == "eye_to_hand"
                            and self._expected_frame
                            and parsed_ext.parent_frame != self._expected_frame
                        ):
                            return self._error(
                                f"相机外参坐标系不匹配：camera extrinsics.parent_frame 是 {parsed_ext.parent_frame!r}，"
                                f"而下游控制坐标系是 {self._expected_frame!r}"
                            )
                        pending_cfg[key] = dict(value)
                    elif key == "eef_profile":
                        profile_mod.parse_profile(value, default_source="config")
                        pending_cfg[key] = dict(value) if isinstance(value, dict) else value
                    continue
                if key not in allowed_policy_scalars:
                    continue
                field = policy_mod.Config.__dataclass_fields__.get(key)
                if field is None:
                    continue
                if isinstance(value, bool) and field.type not in ("bool", bool):
                    return self._error(f"配置项 {key} 不接受布尔值")
                if key in bool_cfg_keys:
                    if not isinstance(value, bool):
                        return self._error(f"配置项 {key} 必须为布尔值")
                    pending_cfg[key] = value
                    continue
                if field.type in ("int", int):
                    fval = float(value)
                    if not math.isfinite(fval):
                        return self._error(f"配置项 {key} 必须是有限数值")
                    val = int(fval)
                elif field.type in ("float", float):
                    val = float(value)
                else:
                    val = value
                if isinstance(val, float) and not math.isfinite(val):
                    return self._error(f"配置项 {key} 必须是有限数值")
                if key in positive_cfg_keys and val <= 0:
                    return self._error(f"配置项 {key} 必须为正数，收到 {value!r}")
                if key in nonneg_cfg_keys and val < 0:
                    return self._error(f"配置项 {key} 不能为负数，收到 {value!r}")
                if key == "min_table_z_m" and not (-1.5 <= float(val) <= 2.0):
                    return self._error(f"配置项 min_table_z_m 超出合理范围 [-1.5, 2.0]，收到 {value!r}")
                pending_cfg[key] = val
        except (ValueError, TypeError, OverflowError, profile_mod.ProfileError, camera_mod.CameraGeometryError) as exc:
            return self._error(str(exc))

        with self._lock:
            for k, v in pending_cfg.items():
                self._cfg[k] = v
                changed[k] = v
                if k in policy_mod.Config.__dataclass_fields__:
                    setattr(self._config, k, v)
            if reset_min_table_z:
                self._cfg["min_table_z_m"] = None
                self._config.min_table_z_m = policy_mod.Config.min_table_z_m
                self._explicit_min_table_z = False
                self._config.explicit_min_table_z = False
                changed["min_table_z_m"] = None
            elif "min_table_z_m" in pending_cfg:
                self._explicit_min_table_z = True
                self._config.explicit_min_table_z = True
            if "min_depth_m" in pending_cfg or "max_depth_m" in pending_cfg:
                self._scene_estimator.configure(
                    min_depth_m=pending_cfg.get("min_depth_m"),
                    max_depth_m=pending_cfg.get("max_depth_m"),
                )
            if any(k in pending_cfg for k in ("confirm_hits", "confirm_window", "gate_radius_m", "max_coast_s", "min_confidence", "sustain_confidence")):
                self._state.tracker.cfg = policy_mod.tracker_config_from(self._config)
            if any(k in pending_cfg for k in ("profile_preset", "standoff_m", "eef_profile")):
                if "profile_preset" in pending_cfg or "eef_profile" in pending_cfg:
                    self._active_profile_base = None
                    self._profile = self._initial_profile()
                elif self._active_profile_base is not None:
                    # Preserve the driver/set_profile EEF geometry (including per-arm mirrors)
                    # when only `standoff_m` is tuned at runtime.
                    self._profile = profile_mod.parse_profile(
                        {"standoff_m": pending_cfg["standoff_m"]},
                        base=self._active_profile_base,
                        default_source=self._active_profile_base.source,
                    )
                    self._active_profile_base = self._profile
                else:
                    self._profile = self._initial_profile()
                self._state.profile = self._profile.for_arm(self._state.arm)
                self._approach_profile_base = self._profile
                # Invalidate TCP command/goal anchors so the next tick re-syncs cleanly
                # in the updated TCP frame instead of stepping from an old TCP offset.
                self._state.cmd_tcp_pose = None
                self._state.goal_tcp_pose = None
                self._state.pre_lift_flange = None
                self._state.transit_z_m = None
            if "camera_extrinsics" in pending_cfg:
                cfg_mount = str(self._cfg.get("camera_mount") or "auto").strip().lower()
                with self._obs_lock:
                    self._extrinsics = camera_mod.parse_extrinsics(
                        self._cfg["camera_extrinsics"],
                        default_mount="" if cfg_mount == "auto" else cfg_mount,
                        default_parent_frame=self._expected_frame,
                        default_source="config",
                    )
                    self._extrinsics_ms = int(time.time() * 1000)
            if self._descriptor:
                self._limit_notes = policy_mod.adopt_descriptor(
                    self._config,
                    self._descriptor,
                    explicit_min_table_z=self._explicit_min_table_z,
                )
        return {"status": "configured", "config": changed, "profile": self._profile.to_dict()}

    def _info(self) -> dict:
        with self._lock:
            decision = self._last_decision
            handoff = self._state.last_handoff
            state_str = (
                "running"
                if self._running and not self._paused
                else "paused"
                if self._running
                else "idle"
            )
            return {
                "state": state_str,
                "topic": self._topic,
                "topic_out": [
                    {"topic": self._topic, "format": TOPIC_FORMAT},
                    {"topic": self._view_topic, "format": "image/jpeg"},
                    {"topic": self._grasp_topic, "format": GRASP_TOPIC_FORMAT},
                ],
                "mode": self._state.mode,
                "phase": self._state.phase,
                "pick_stage": self._pick_stage if self._pick_active else "",
                "place_stage": self._place_stage if self._place_active else "",
                "held_payload": self._held_payload.to_dict() if self._held_payload is not None else None,
                "target": self._state.target,
                "arm": self._state.arm,
                "frame": self._expected_frame,
                "rate_hz": self._rate_hz,
                "published": self._published,
                "profile": self._profile.to_dict(),
                "inputs": dict(self._binding),
                "degraded": self._degradations(),
                "track": self._state.tracker.describe(),
                "scene": self._last_scene.to_wire_dict() if self._last_scene is not None else None,
                "last": (
                    {
                        "status": decision.status,
                        "reason": decision.reason,
                        "position_error_m": decision.position_error_m,
                        "rotation_error_rad": decision.rotation_error_rad,
                        "target_pos_base": list(decision.target_pos_base)
                        if decision.target_pos_base is not None
                        else None,
                    }
                    if decision
                    else None
                ),
                "last_handoff": handoff.to_dict() if handoff is not None else None,
                "error": self._last_error,
            }

    def _degradations(self) -> list[str]:
        if not self._running:
            return []
        out: list[str] = []
        if not self._descriptor:
            out.append("未连接下游控制卡片（仅观察/演算模式，不会驱动机械臂）")
        if not self._binding.get("depth_map"):
            out.append("未接深度图输入 —— 无法反投影目标 3D 坐标")
        if not self._binding.get("eef_state"):
            out.append("未接末端位姿反馈输入（state/eef）—— 无法闭环控制机械臂")
        out.extend(self._limit_notes)
        out.extend(self._camera_notes)
        out.extend(self._profile_notes)
        if (
            self._config.table_z_floor_unconfigured
            and self._config.auto_table_avoidance
            and not self._config.require_table_surface
            and (self._last_scene is None or self._last_scene.table is None)
        ):
            out.append(
                f"当前视野未检测到桌面平面，按地面/工作空间下界 ({self._config.min_table_z_m:.2f} m) "
                "与 3D 障碍物保护运行（若面前存在深色/反光桌请配置 min_table_z_m 或开启 require_table_surface=true）"
            )
        if self._acp_failures > 0:
            out.append(
                f"ACP 完成事件回调累计失败 {self._acp_failures} 次 —— 请检查 Agent Core 连通性（AGENT_CORE_URL）"
            )
        # Deduplicate while preserving order
        seen: set[str] = set()
        return [n for n in out if not (n in seen or seen.add(n))]

    # ── ROS2 wiring & callbacks ──────────────────────────────────────────────

    def _open_ros(self, *, register_executor: bool = True):
        if self._executor is None:
            return
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        node = Node("actucore_armnavi")
        pub = node.create_publisher(String, self._topic, _sensor_qos())
        grasp_pub = node.create_publisher(String, self._grasp_topic, _grasp_pub_qos())
        view_pub = node.create_publisher(CompressedImage, self._view_topic, _sensor_qos())
        timer = node.create_timer(1.0 / self._rate_hz, self._tick)
        with self._lock:
            self._node = node
            self._publisher = pub
            self._grasp_publisher = grasp_pub
            self._view_publisher = view_pub
            self._timer = timer
        if register_executor:
            self._executor.add_node(node)

    def _role_of(self, topic: str, fmt: str = "") -> str:
        low = topic.lower()
        fmt_norm = str(fmt or "").strip().lower()
        if fmt_norm:
            if fmt_norm == "image/depth-zlib":
                return "depth_map"
            if fmt_norm == "image/depth-z16":
                return "retired_depth_z16"
            if fmt_norm == "image/jpeg":
                return "image"
            if fmt_norm in ("state/eef", "state/joint"):
                return "eef_state"
            if fmt_norm == GRASP_STATE_FORMAT:
                return "grasp_state"
            if fmt_norm == "data/json":
                if low.endswith(("/objects", "/vop")):
                    return "objects"
                if low.endswith(("/body_mount", "/torso_mount", "/camera_mount")):
                    return "camera_mount"
                if low.endswith(("/eef_grasp/state", "/grasp/state", "/grasp_state")):
                    return "grasp_state"
                return "json"
        if low.endswith(("/visual_depth", "/depth", "/camera_depth")):
            return "depth_map"
        if low.endswith(("/rgb", "/image", "/color", "/camera/main")):
            return "image"
        if low.endswith(("/eef_pose", "/servo_eef/state", "/joint_state", "/joints")):
            return "eef_state"
        if low.endswith(("/eef_grasp/state", "/grasp/state", "/grasp_state")):
            return "grasp_state"
        if low.endswith(("/objects", "/vop")):
            return "objects"
        if low.endswith(("/body_mount", "/torso_mount", "/camera_mount")):
            return "camera_mount"
        return "json"

    def _bind_inputs(self, topics: list[str], declarations, input_bindings) -> tuple[dict, str]:
        binding: dict = {}
        fmt_by_topic: dict[str, str] = {}
        if isinstance(input_bindings, list):
            for entry in input_bindings:
                if isinstance(entry, dict) and entry.get("topic") and entry.get("format"):
                    fmt_by_topic[str(entry["topic"])] = str(entry["format"])
        if isinstance(declarations, dict):
            for t, decl in declarations.items():
                if isinstance(decl, dict) and decl.get("format") and t not in fmt_by_topic:
                    fmt_by_topic[str(t)] = str(decl["format"])

        unknown_json_topics: list[str] = []
        for topic in topics:
            topic_fmt = fmt_by_topic.get(topic, "")
            role = self._role_of(topic, topic_fmt)
            if role == "retired_depth_z16":
                return binding, (
                    f"深度输入是 image/depth-z16：{topic}。该格式已停用 —— "
                    "请把驱动镜像更新到含 phanthymotus-driver#419 的版本，改发 image/depth-zlib"
                )
            if role == "depth_map":
                binding["depth_map"] = topic
                self._depth_format = str(topic_fmt or "image/depth-zlib").strip().lower()
                if self._node is not None:
                    from sensor_msgs.msg import CompressedImage

                    self._node.create_subscription(
                        CompressedImage, topic, self._on_depth_msg, _sensor_qos()
                    )
            elif role == "image":
                binding["image"] = topic
                if self._node is not None:
                    from sensor_msgs.msg import CompressedImage

                    self._node.create_subscription(
                        CompressedImage, topic, self._on_image_msg, _sensor_qos()
                    )
            else:
                # Subscribe ALL data/json & state/* inputs through unified JSON dispatcher
                # so ordering never matters (vop objects, ik eef_pose, servo_eef state, body_mount).
                if role in ("objects", "eef_state", "camera_mount", "grasp_state"):
                    binding[role] = topic
                else:
                    unknown_json_topics.append(topic)
                if self._node is not None:
                    from std_msgs.msg import String

                    qos = _grasp_sub_qos() if role == "grasp_state" else _sensor_qos()
                    self._node.create_subscription(
                        String, topic, self._on_json_msg, qos
                    )

        if unknown_json_topics and "objects" not in binding:
            binding["objects"] = unknown_json_topics[0]
        # Never guess `objects` from a typed `state/eef`/`state/grasp`/`camera_mount` topic,
        # and never guess `eef_state` by topic position.

        if not binding.get("objects"):
            return binding, "缺少检测输入（vop data/json），无法启动 armnavi"
        if not binding.get("depth_map"):
            return binding, "缺少对齐深度图输入（image/depth-zlib），3D 抵近需要深度信息"
        return binding, ""

    def _on_depth_msg(self, message):
        try:
            raw = bytes(message.data)
            with self._obs_lock:
                intr = self._intrinsics
            w = intr.width if intr is not None else None
            h = intr.height if intr is not None else None
            arr = depth_mod.decode_zlib(raw, width=w, height=h)
        except Exception:  # noqa: BLE001
            return
        with self._obs_lock:
            self._depth_map = arr
            self._depth_ms = int(time.time() * 1000)

    def _on_image_msg(self, message):
        try:
            raw = bytes(message.data)
        except Exception:  # noqa: BLE001
            return
        with self._obs_lock:
            self._image_jpeg = raw
            self._image_ms = int(time.time() * 1000)

    def _on_mount_msg(self, message):
        try:
            payload = json.loads(message.data)
        except Exception:  # noqa: BLE001
            return
        self._ingest_mount_payload(payload)

    @staticmethod
    def _safe_stamp_ms(raw, fallback: int) -> int:
        if raw is None or type(raw) is bool:
            return fallback
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return fallback
        if not math.isfinite(fv) or fv <= 0:
            return fallback
        return int(fv)

    def _ingest_mount_payload(self, payload: dict) -> bool:
        parsed = camera_mod.parse_body_mount_sample(
            payload, expected_parent_frame=self._expected_frame
        )
        if parsed is None:
            return False
        stamp_ms, extr = parsed
        now_ms = int(time.time() * 1000)
        with self._obs_lock:
            self._extrinsics = extr
            self._extrinsics_ms = stamp_ms or now_ms
            self._extrinsics_recv_ms = now_ms
        return True

    def _on_json_msg(self, message):
        try:
            payload = json.loads(message.data)
            if isinstance(payload, dict):
                self.ingest_json(payload)
        except Exception:  # noqa: BLE001
            log.debug("armnavi ignored malformed JSON message", exc_info=True)
            return

    def ingest_json(self, payload: dict, *, now_ms: int | None = None) -> str:
        """Route one JSON message (VOP detections, IK eef_pose, servo_eef state, or camera_mount).

        Exposed publicly so offline tests can inject observations cleanly without ROS.
        """
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)

        # 1. Dynamic camera_mount sample
        if payload.get("schema") == "motus.camera_mount/1":
            return "camera_mount" if self._ingest_mount_payload(payload) else "ignored"

        # 1b. End-effector grasp feedback (`motus.grasp/1` over `state/grasp`)
        if payload.get("schema") == GRASP_SCHEMA and "status" in payload:
            req_id = str(payload.get("req_id") or "").strip()
            with self._obs_lock:
                self._last_grasp_state = dict(payload)
                if req_id:
                    self._grasp_events[req_id] = dict(payload)
                    if len(self._grasp_events) > 32:
                        oldest = next(iter(self._grasp_events))
                        self._grasp_events.pop(oldest, None)
            return "grasp_state"

        # 2. VOP detections
        if isinstance(payload.get("objects"), list):
            payload = self._normalise_boxes(payload)
            raw_ts = payload.get("image_stamp") or payload.get("timestamp")
            obs_ms = ts_ms
            if type(raw_ts) is not bool and isinstance(raw_ts, (int, float)) and math.isfinite(float(raw_ts)) and raw_ts > 0:
                obs_ms = int(raw_ts * 1000) if raw_ts < 1e11 else int(raw_ts)
            with self._obs_lock:
                self._objects = payload
                self._objects_ms = obs_ms
                self._objects_recv_ms = ts_ms
                self._recent.append(payload)
            return "objects"

        # 3. Live EEF flange pose from `ik` (`/actucore/ik/eef_pose`) or `servo_eef` (`state/joint`)
        if isinstance(payload.get("pose"), list) and len(payload["pose"]) >= 7:
            try:
                pose7 = geom_mod.validate_pose7(payload["pose"][:7])
            except ValueError:
                return "ignored"
            stamp_ms = self._safe_stamp_ms(payload.get("stamp_ms"), ts_ms)
            arm_name = str(payload.get("arm") or "").strip()
            frame = str(payload.get("frame") or "").strip()
            arms_map: dict[str, tuple[float, ...]] = {}
            if arm_name:
                arms_map[arm_name] = pose7
            raw_arms = payload.get("arms")
            if isinstance(raw_arms, dict):
                for k, v in raw_arms.items():
                    if isinstance(v, dict) and isinstance(v.get("pose"), list) and len(v["pose"]) >= 7:
                        try:
                            arms_map[str(k)] = geom_mod.validate_pose7(v["pose"][:7])
                        except ValueError:
                            pass
            with self._obs_lock:
                self._default_eef_pose = pose7
                self._eef_poses.update(arms_map)
                if frame:
                    self._eef_frame = frame
                self._eef_ms = stamp_ms
                self._eef_recv_ms = ts_ms
            return "eef_state"

        # 4. `servo_eef` `state/joint` payload carrying `eef` vector
        if isinstance(payload.get("eef"), list) and len(payload["eef"]) >= 7:
            try:
                pose7 = geom_mod.validate_pose7(payload["eef"][:7])
            except ValueError:
                return "ignored"
            stamp_ms = self._safe_stamp_ms(payload.get("stamp_ms"), ts_ms)
            frame = str(payload.get("frame") or "").strip()
            with self._obs_lock:
                self._default_eef_pose = pose7
                if frame:
                    self._eef_frame = frame
                self._eef_ms = stamp_ms
                self._eef_recv_ms = ts_ms
            return "eef_state"

        return "ignored"

    def _live_flange_pose_locked(self, arm: str, *, now_ms: int | None = None) -> tuple[float, ...] | None:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        if not self._eef_ms or (ts_ms - self._eef_ms) > self._config.max_eef_age_ms:
            return None
        if self._eef_recv_ms and (ts_ms - self._eef_recv_ms) > self._config.max_eef_age_ms:
            return None
        # Fail closed if live EEF feedback frame disagrees with expected control frame.
        if self._eef_frame and self._expected_frame and self._eef_frame != self._expected_frame:
            return None
        if arm:
            if arm in self._eef_poses:
                return self._eef_poses[arm]
            low = arm.strip().lower()
            left_aliases = {"left", "l", "arm_l", "left_arm", "arm_left", "左", "左手", "左臂"}
            right_aliases = {"right", "r", "arm_r", "right_arm", "arm_right", "右", "右手", "右臂"}
            for k, v in self._eef_poses.items():
                kl = k.lower()
                if low in left_aliases and ("left" in kl or kl.endswith("_l")):
                    return v
                if low in right_aliases and ("right" in kl or kl.endswith("_r")):
                    return v
            # Fail closed on multi-arm setups instead of driving arm_r from arm_l's flange pose!
            if self._eef_poses or len(self._config.arm_workspaces) > 1:
                return None
        return self._default_eef_pose

    # ── Tick & command generation ────────────────────────────────────────────

    def _build_candidates_3d(
        self,
        *,
        target: str,
        live_flange: tuple[float, ...] | None,
        now_ms: int,
    ) -> tuple[list[Observation3D] | None, int, bool]:
        """Convert fresh VOP + depth observations into 3D base-frame candidates."""
        with self._obs_lock:
            objects = self._objects
            objects_ms = self._objects_ms
            objects_recv_ms = self._objects_recv_ms
            depth_map = self._depth_map
            depth_ms = self._depth_ms
            intr = self._intrinsics
            extr = self._extrinsics
            extr_ms = self._extrinsics_ms
            extr_recv_ms = self._extrinsics_recv_ms
            dynamic_mount = bool(self._dynamic_mount_topic)

        if intr is None:
            return None, now_ms, False
        if extr is None:
            # When a dynamic camera_mount topic is configured, hold in `BLIND` until
            # the first mount sample arrives rather than permanently failing on tick 1.
            return None, now_ms, bool(dynamic_mount)

        max_age = self._config.max_obs_age_ms
        # When dynamic camera_mount is active (pan-tilt head), hold still (`BLIND`,
        # candidates_3d=None, has_extr=True) on transient bridge gaps rather than
        # permanently failing the task with "missing extrinsics".
        if dynamic_mount:
            if (
                not extr_ms
                or (now_ms - extr_ms) > max_age
                or (extr_recv_ms and (now_ms - extr_recv_ms) > max_age)
            ):
                return None, extr_ms or now_ms, True

        if (
            objects is None
            or depth_map is None
            or not objects_ms
            or not depth_ms
            or (now_ms - objects_ms) > max_age
            or (objects_recv_ms and (now_ms - objects_recv_ms) > max_age)
            or (now_ms - depth_ms) > max_age
        ):
            eff_obj_ms = min(objects_ms, objects_recv_ms) if (objects_ms and objects_recv_ms) else (objects_ms or now_ms)
            return None, min(eff_obj_ms, depth_ms or now_ms), True

        flange_mat = geom_mod.pose_to_matrix(live_flange) if live_flange is not None else None
        try:
            T_body_cam = camera_mod.resolve_body_from_camera(extr, flange_matrix_base=flange_mat)
        except camera_mod.CameraGeometryError:
            T_body_cam = None
        with self._lock:
            table_z = (
                self._last_scene.table.z_m
                if (self._last_scene is not None and self._last_scene.table is not None)
                else None
            )
            has_active_track = self._state.tracker.position is not None
        matched = policy_mod.match_objects(
            objects.get("objects"),
            target,
            min_confidence=self._config.sustain_confidence,
            has_active_track=has_active_track,
        )
        out: list[Observation3D] = []
        for obj in matched:
            sample = depth_mod.sample_target(
                obj,
                depth_map,
                intr,
                min_depth_m=self._config.min_depth_m,
                max_depth_m=self._config.max_depth_m,
            )
            if sample is None:
                continue
            try:
                p_base = camera_mod.camera_to_base_3d(
                    sample.point_cam, extr, flange_matrix_base=flange_mat
                )
            except camera_mod.CameraGeometryError:
                continue
            geom_3d = None
            if T_body_cam is not None and sample.points_cam is not None and sample.points_cam.shape[0] >= 12:
                pts_base = sample.points_cam @ T_body_cam[:3, :3].T + T_body_cam[:3, 3]
                geom_3d = depth_mod.estimate_object_geometry_3d(pts_base, table_z_m=table_z)
            bbox = obj.get("bbox_norm")
            bbox_t = (
                (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4
                else None
            )
            out.append(
                Observation3D(
                    position_base=p_base,
                    depth_m=sample.depth_m,
                    extent_m=sample.extent_m,
                    confidence=float(obj.get("confidence") or 0.0),
                    bbox_norm=bbox_t,
                    hue=policy_mod.hue_of(obj),
                    key=policy_mod.object_key(obj),
                    raw_object=obj,
                    geometry_3d=geom_3d,
                )
            )
        stamps = [objects_ms, depth_ms]
        if dynamic_mount and extr_ms > 0:
            stamps.append(extr_ms)
        return out, min(stamps), True

    def _maybe_update_scene(
        self,
        *,
        target: str,
        arm: str,
        live_flange: tuple[float, ...] | None,
        now_ms: int,
    ) -> scene_mod.SceneSnapshot | None:
        """Update depth tabletop & above-table obstacle model only when a new depth frame arrives."""
        if not (self._config.auto_table_avoidance or self._config.obstacle_avoidance):
            return None
        with self._obs_lock:
            depth_map = self._depth_map
            depth_ms = self._depth_ms
            objects = self._objects
            intr = self._intrinsics
            extr = self._extrinsics
            eef_poses = dict(self._eef_poses)
        if depth_map is None or intr is None or extr is None or depth_ms <= 0:
            return self._last_scene
        if depth_ms == self._last_scene_depth_ms and self._last_scene is not None:
            return self._last_scene

        import numpy as np

        flange_mat = geom_mod.pose_to_matrix(live_flange) if live_flange is not None else None

        # Build generous self-arm capsules so depth points on the robot's own arms/hands
        # are ignored even under elbow bend and ~5-8 cm dynamic head-mount calibration error.
        self_segs: list[tuple[np.ndarray, np.ndarray, float]] = []
        hand_r = max(0.16, self._profile.envelope_radius_m + 0.12)
        arm_entries: list[tuple[str, tuple[float, ...]]] = []
        if eef_poses:
            arm_entries.extend(eef_poses.items())
        elif live_flange is not None:
            arm_entries.append((arm, live_flange))
        with self._lock:
            held_for_mask = self._held_payload
        for a_name, fpose in arm_entries:
            sh, _ = policy_mod.arm_reach_spec(self._config, a_name)
            p_sh = np.array(sh, dtype=np.float64)
            p_fl = np.array(fpose[:3], dtype=np.float64)
            self_segs.append((p_sh, p_fl, 0.20))
            a_prof = self._profile.for_arm(a_name)
            tcp_p = geom_mod.flange_to_tcp(fpose, a_prof.tcp_offset)
            p_tcp = np.array(tcp_p[:3], dtype=np.float64)
            R_tcp = geom_mod.quat_to_matrix(tcp_p[3:7])
            p_tip = p_tcp + R_tcp[:, 2] * max(0.12, a_prof.finger_length_m + 0.04)
            self_segs.append((p_fl, p_tip, hand_r))
            # Mask out depth points belonging to any carried object in this arm's hand
            # so `SceneEstimator` never mistakes the held box/bottle for an obstacle.
            eff_held_arm = held_for_mask.arm or arm if held_for_mask is not None else ""
            if held_for_mask is not None and (not eff_held_arm or eff_held_arm == a_name):
                p_obj = p_tcp + R_tcp @ np.array(held_for_mask.obj_in_tcp, dtype=np.float64)
                p_bot = p_obj - np.array([0.0, 0.0, max(0.02, held_for_mask.bottom_offset_z)], dtype=np.float64)
                p_top = p_obj + np.array([0.0, 0.0, max(0.04, held_for_mask.height_m - held_for_mask.bottom_offset_z)], dtype=np.float64)
                held_mask_r = max(0.06, 0.55 * max(held_for_mask.extents_xy)) + 0.03
                self_segs.append((p_bot, p_top, held_mask_r))

        with self._lock:
            raw_tgt = (
                self._state.tracker.position
                if self._state.tracker.position is not None
                else self._state.last_target_base
            )
            tgt_pos = np.array(raw_tgt, dtype=np.float64) if raw_tgt is not None else None
            tgt_ext = (
                self._state.tracker.extent_m
                if self._state.tracker.extent_m is not None
                else (self._state.last_handoff.target_extent_m if self._state.last_handoff is not None else None)
            )
            goal_tcp = self._state.last_approach_tcp
            ws_lo = self._config.workspace_lower
            ws_hi = self._config.workspace_upper
            frame = self._expected_frame
        clear_r = 0.09
        if tgt_ext is not None:
            clear_r = max(0.085, 0.60 * max(float(tgt_ext[0]), float(tgt_ext[1])) + 0.03)

        # Sample non-target VOP objects inside workspace as semantic obstacles.
        # Match whole tokens (not substrings) so robot/surface labels ("robot arm", "hand",
        # "table", "wall") are ignored without dropping "alarm clock", "handbag", or "wallet".
        _IGNORED_VOP_TOKENS = {
            "robot", "arm", "arms", "hand", "hands", "finger", "fingers", "wrist",
            "gripper", "claw", "manipulator", "glove",
            "table", "desk", "counter", "surface", "floor", "wall",
        }
        import re as _re
        vop_obs: list[tuple[np.ndarray, float, str]] = []
        if objects and isinstance(objects.get("objects"), list):
            wanted = (target or "").strip().lower()
            for obj in objects["objects"]:
                if not isinstance(obj, dict):
                    continue
                conf = float(obj.get("confidence") or 0.0)
                if conf < self._config.min_confidence:
                    continue
                name = str(obj.get("name") or "").strip()
                low_name = name.lower()
                tokens = {tok for tok in _re.split(r"[\s_\-/]+", low_name) if tok}
                if tokens & _IGNORED_VOP_TOKENS:
                    continue
                if wanted and (
                    policy_mod.object_key(obj).lower() == wanted
                    or low_name == wanted
                    or wanted in low_name
                ):
                    continue
                sample = depth_mod.sample_target(
                    obj,
                    depth_map,
                    intr,
                    min_depth_m=self._config.min_depth_m,
                    max_depth_m=min(2.4, self._config.max_depth_m),
                )
                if sample is None:
                    continue
                try:
                    p_base = camera_mod.camera_to_base_3d(
                        sample.point_cam, extr, flange_matrix_base=flange_mat
                    )
                except camera_mod.CameraGeometryError:
                    continue
                # Skip room objects far outside the arm workspace
                if not (
                    ws_lo[0] - 0.05 <= float(p_base[0]) <= ws_hi[0] + 0.15
                    and ws_lo[1] - 0.10 <= float(p_base[1]) <= ws_hi[1] + 0.10
                    and ws_lo[2] - 0.10 <= float(p_base[2]) <= ws_hi[2] + 0.10
                ):
                    continue
                rad = max(0.04, min(0.18, 0.55 * max(sample.extent_m[0], sample.extent_m[1])))
                vop_obs.append((p_base, rad, name or "object"))

        corridor_p0 = np.array(live_flange[:3], dtype=np.float64) if live_flange is not None else None
        corridor_p1 = (
            np.array(goal_tcp[:3], dtype=np.float64)
            if goal_tcp is not None
            else tgt_pos
        )
        snap = self._scene_estimator.update(
            depth_m=depth_map,
            intrinsics=intr,
            extrinsics=extr,
            frame=frame,
            workspace_lower=ws_lo,
            workspace_upper=ws_hi,
            stamp_ms=depth_ms,
            now_s=now_ms / 1000.0,
            flange_matrix_base=flange_mat,
            self_arm_segments=self_segs,
            target_pos_base=tgt_pos,
            target_clear_radius_m=clear_r,
            non_target_vop_obstacles=vop_obs,
            corridor_p0=corridor_p0,
            corridor_p1=corridor_p1,
        )
        with self._lock:
            self._last_scene = snap
            self._last_scene_depth_ms = depth_ms
        return snap

    def next_command(self, *, now_ms: int | None = None, dt: float | None = None) -> tuple[dict | None, policy_mod.Decision]:
        """Compute one control tick. Returns `(motus_control_message_or_None, Decision)`."""
        cmd, decision, _ = self._step_tick(now_ms=now_ms, dt=dt)
        return cmd, decision

    def _step_tick(
        self,
        *,
        now_ms: int | None = None,
        dt: float | None = None,
    ) -> tuple[dict | None, policy_mod.Decision, tuple[str, str, str, str, str] | None]:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._lock:
            if not self._running or self._paused:
                dec = policy_mod.Decision(
                    flange_pose=None,
                    status="paused" if self._paused else policy_mod.IDLE,
                    reason="已暂停" if self._paused else "未运行",
                )
                return None, dec, None
            if dt is None:
                now_mono = time.monotonic()
                dt_val = (now_mono - self._last_tick) if self._last_tick > 0 else (1.0 / self._rate_hz)
                dt_val = max(1e-3, min(0.5, dt_val))
                self._last_tick = now_mono
            else:
                dt_val = max(1e-4, float(dt))
            gen = self._state_gen
            arm = self._state.arm
            target = self._state.target
            mode = self._state.mode
            place_stage = self._state.place_stage

        with self._obs_lock:
            live_flange = self._live_flange_pose_locked(arm, now_ms=ts_ms)
            eef_ms = self._eef_ms
            has_extr = self._extrinsics is not None

        candidates_3d = None
        # Anchor obs_stamp_ms on the live flange feedback timestamp by default so
        # retreat / blind-zone insert never report obs_stamp_ms == stamp_ms when
        # computed from aged EEF feedback.
        obs_ms = eef_ms if eef_ms > 0 else ts_ms
        if mode in (policy_mod.MODE_APPROACH, policy_mod.MODE_ALIGN_INSERT) or (
            mode == policy_mod.MODE_PLACE and bool(target) and not place_stage
        ):
            candidates_3d, vis_obs_ms, has_extr = self._build_candidates_3d(
                target=target, live_flange=live_flange, now_ms=ts_ms
            )
            if candidates_3d:
                obs_ms = min(vis_obs_ms, eef_ms) if (eef_ms > 0 and vis_obs_ms > 0) else vis_obs_ms
            elif eef_ms <= 0:
                obs_ms = vis_obs_ms

        # Dual-arm auto-selection: pick the highest-confidence candidate meeting
        # `min_confidence` (never lock onto an unsorted 0.15 false positive).
        if (
            mode == policy_mod.MODE_APPROACH
            and not arm
            and candidates_3d
            and len(self._config.arm_workspaces) > 1
        ):
            strong = [c for c in candidates_3d if c.confidence >= self._config.min_confidence]
            if strong:
                best_cand = max(strong, key=lambda c: c.confidence)
                chosen_arm = policy_mod.select_best_arm(best_cand.position_base, self._config)
                if chosen_arm:
                    committed = False
                    with self._lock:
                        if self._running and not self._paused and self._state_gen == gen:
                            self._state.arm = chosen_arm
                            base_prof = self._approach_profile_base or self._profile
                            resolved_prof = base_prof.for_arm(chosen_arm)
                            if self._approach_overrides:
                                resolved_prof = profile_mod.parse_profile(
                                    self._approach_overrides, base=resolved_prof, default_source="action_override"
                                )
                            self._state.profile = resolved_prof
                            arm = chosen_arm
                            committed = True
                    if committed:
                        with self._obs_lock:
                            live_flange = self._live_flange_pose_locked(arm, now_ms=ts_ms)
                        log.info(
                            "armnavi auto-selected arm=%s for target=%r at y=%+.3fm (conf=%.2f, profile=%s)",
                            arm, target, float(best_cand.position_base[1]), best_cand.confidence, self._state.profile.name,
                        )

        # Update depth tabletop & obstacle scene model (only when a new depth frame arrives)
        active_scene = self._maybe_update_scene(
            target=target, arm=arm, live_flange=live_flange, now_ms=ts_ms
        )

        # Handle `pick` wait stages (`prepare_grasp` / `grasp`) before stepping motion policy
        with self._lock:
            if not self._running or self._paused or self._state_gen != gen:
                dec = policy_mod.Decision(
                    flange_pose=None,
                    status="paused" if self._paused else policy_mod.IDLE,
                    reason="状态已切换，跳过旧拍计算",
                )
                return None, dec, None
            if self._pick_active and self._pick_stage in ("prepare_grasp", "grasp"):
                stage = self._pick_stage
                req_id = self._pick_req_id
                with self._obs_lock:
                    ack = self._grasp_events.get(req_id)
                elapsed = time.monotonic() - self._pick_req_sent_mono
                if ack is None:
                    if elapsed > _GRASP_OP_TIMEOUT_S:
                        reason = f"pick 在 {stage} 阶段等待末端执行器反馈超时（>{_GRASP_OP_TIMEOUT_S:.0f}s）"
                        self._state.failed_reason = reason
                        self._state.phase = policy_mod.FAILED
                        dec = policy_mod.Decision(flange_pose=None, status=policy_mod.FAILED, reason=reason)
                        self._last_decision = dec
                        completed_acp = (
                            self._acp_action_id,
                            self._acp_action_name,
                            self._state.target,
                            self._state.profile.name,
                            self._state.arm,
                        )
                        self._acp_action_id = ""
                        self._acp_action_name = ""
                        self._clear_pick_locked()
                        return None, dec, completed_acp
                    # Idempotent 1.0 s re-publish while awaiting ack so a dropped bridge packet recovers cleanly
                    now_m = time.monotonic()
                    if self._pick_req_payload is not None and (now_m - self._pick_req_retry_mono) >= 1.0:
                        self._pick_req_retry_mono = now_m
                        self._pending_grasp_cmds.append(dict(self._pick_req_payload))
                    dec = policy_mod.Decision(
                        flange_pose=None,
                        status=policy_mod.TRANSIT,
                        reason=f"pick 等待末端执行器完成 {stage}（req={req_id}）",
                    )
                    self._last_decision = dec
                    return None, dec, None

                if ack.get("status") == "error":
                    reason = f"末端执行器 {stage} 失败：{ack.get('error') or 'unknown error'}"
                    self._state.failed_reason = reason
                    self._state.phase = policy_mod.FAILED
                    dec = policy_mod.Decision(flange_pose=None, status=policy_mod.FAILED, reason=reason)
                    self._last_decision = dec
                    completed_acp = (
                        self._acp_action_id,
                        self._acp_action_name,
                        self._state.target,
                        self._state.profile.name,
                        self._state.arm,
                    )
                    self._acp_action_id = ""
                    self._acp_action_name = ""
                    self._clear_pick_locked()
                    return None, dec, completed_acp

                if stage == "prepare_grasp":
                    ins = ack.get("align_and_insert") if isinstance(ack.get("align_and_insert"), dict) else {}
                    eff_prof = (self._approach_profile_base or self._profile).for_arm(self._state.arm)
                    raw_ins_depth = ins.get("insert_depth_m")
                    if (
                        type(raw_ins_depth) is not bool
                        and isinstance(raw_ins_depth, (int, float))
                        and math.isfinite(float(raw_ins_depth))
                        and float(raw_ins_depth) >= 0.0
                    ):
                        ins_depth = float(raw_ins_depth)
                    else:
                        ins_depth = eff_prof.insert_depth_m
                    raw_off = ins.get("offset_tcp")
                    off_tcp = (
                        (float(raw_off[0]), float(raw_off[1]), float(raw_off[2]))
                        if isinstance(raw_off, (list, tuple)) and len(raw_off) == 3 and geom_mod.is_finite_seq(raw_off)
                        else (0.0, 0.0, 0.0)
                    )
                    raw_rot = ins.get("rot_tcp")
                    rot_tcp = (
                        (float(raw_rot[0]), float(raw_rot[1]), float(raw_rot[2]))
                        if isinstance(raw_rot, (list, tuple)) and len(raw_rot) == 3 and geom_mod.is_finite_seq(raw_rot)
                        else (0.0, 0.0, 0.0)
                    )
                    refine_vis = bool(ins.get("refine_visual", True))
                    prev_handoff = self._state.last_handoff
                    prev_target = self._state.target
                    prev_target_base = self._state.last_target_base
                    prev_arm = self._state.arm
                    ins_tracker = TargetTracker3D(policy_mod.tracker_config_from(self._config))
                    if refine_vis and prev_handoff is not None:
                        ins_tracker.seed_confirmed(
                            prev_handoff.target_position_base, extent_m=prev_handoff.target_extent_m
                        )
                    self._state = policy_mod.State(
                        mode=policy_mod.MODE_ALIGN_INSERT,
                        target=prev_target,
                        arm=prev_arm,
                        frame=self._expected_frame,
                        profile=eff_prof,
                        tracker=ins_tracker,
                        insert_depth_m=max(0.0, ins_depth),
                        insert_offset_tcp=off_tcp,
                        insert_rot_tcp=rot_tcp,
                        refine_visual=refine_vis,
                        last_target_base=prev_target_base,
                        last_handoff=prev_handoff,
                    )
                    self._pick_stage = "align_and_insert"
                    self._pick_req_id = ""
                    self._pick_req_payload = None
                elif stage == "grasp":
                    self._pick_grasp_result = dict(ack)
                    if ack.get("held") is False:
                        reason = f"抓取反馈显示空抓（grasp_status={ack.get('grasp_status', 'closed_empty')}），取消抬升"
                        self._state.failed_reason = reason
                        self._state.phase = policy_mod.FAILED
                        dec = policy_mod.Decision(flange_pose=None, status=policy_mod.FAILED, reason=reason)
                        self._last_decision = dec
                        completed_acp = (
                            self._acp_action_id,
                            self._acp_action_name,
                            self._state.target,
                            self._state.profile.name,
                            self._state.arm,
                        )
                        self._acp_action_id = ""
                        self._acp_action_name = ""
                        self._clear_pick_locked()
                        return None, dec, completed_acp
                    retreat_base = self._approach_profile_base or self._profile
                    eff_prof = retreat_base.for_arm(self._state.arm)
                    ret_dist = self._pick_opts.get("retreat_m") or eff_prof.retreat_m
                    prev_handoff = self._state.last_handoff
                    prev_arm = self._state.arm
                    prev_target = self._state.target
                    prev_target_base = self._state.last_target_base
                    # Capture universal held-object geometry right at grasp completion
                    # (TCP-to-object vector + bottom offset above pick tabletop) for `place`.
                    grasp_tcp = (
                        geom_mod.flange_to_tcp(live_flange, eff_prof.tcp_offset)
                        if live_flange is not None
                        else (prev_handoff.tcp_pose_base if prev_handoff is not None else None)
                    )
                    pick_tbl_z = (
                        active_scene.table.z_m
                        if (active_scene is not None and active_scene.table is not None)
                        else None
                    )
                    self._held_payload = policy_mod.build_held_payload(
                        grasp_tcp_pose=grasp_tcp,
                        target_pos_base=prev_target_base or (prev_handoff.target_position_base if prev_handoff else None),
                        handoff=prev_handoff,
                        table_z_m=pick_tbl_z,
                        arm=prev_arm,
                    )
                    self._state = policy_mod.State(
                        mode=policy_mod.MODE_RETREAT,
                        target=prev_target,
                        arm=prev_arm,
                        frame=self._expected_frame,
                        profile=eff_prof,
                        retreat_distance_m=float(ret_dist),
                        retreat_direction="up",
                        last_target_base=prev_target_base,
                        last_handoff=prev_handoff,
                    )
                    self._pick_stage = "retreat"
                    self._pick_req_id = ""
                    self._pick_req_payload = None
            elif self._place_active and self._place_stage == "release":
                req_id = self._pick_req_id
                with self._obs_lock:
                    ack = self._grasp_events.get(req_id)
                elapsed = time.monotonic() - self._pick_req_sent_mono
                if ack is None:
                    if elapsed > _GRASP_OP_TIMEOUT_S:
                        reason = f"place 在 release 阶段等待末端执行器反馈超时（>{_GRASP_OP_TIMEOUT_S:.0f}s）"
                        self._state.failed_reason = reason
                        self._state.phase = policy_mod.FAILED
                        dec = policy_mod.Decision(flange_pose=None, status=policy_mod.FAILED, reason=reason)
                        self._last_decision = dec
                        completed_acp = (
                            self._acp_action_id,
                            self._acp_action_name,
                            self._state.target,
                            self._state.profile.name,
                            self._state.arm,
                        )
                        self._acp_action_id = ""
                        self._acp_action_name = ""
                        self._clear_pick_locked()
                        return None, dec, completed_acp
                    now_m = time.monotonic()
                    if self._pick_req_payload is not None and (now_m - self._pick_req_retry_mono) >= 1.0:
                        self._pick_req_retry_mono = now_m
                        self._pending_grasp_cmds.append(dict(self._pick_req_payload))
                    dec = policy_mod.Decision(
                        flange_pose=None,
                        status=policy_mod.PLACING,
                        reason=f"place 等待末端执行器完成 release（req={req_id}）",
                    )
                    self._last_decision = dec
                    return None, dec, None

                if ack.get("status") == "error":
                    reason = f"末端执行器 release 失败：{ack.get('error') or 'unknown error'}"
                    self._state.failed_reason = reason
                    self._state.phase = policy_mod.FAILED
                    dec = policy_mod.Decision(flange_pose=None, status=policy_mod.FAILED, reason=reason)
                    self._last_decision = dec
                    completed_acp = (
                        self._acp_action_id,
                        self._acp_action_name,
                        self._state.target,
                        self._state.profile.name,
                        self._state.arm,
                    )
                    self._acp_action_id = ""
                    self._acp_action_name = ""
                    self._clear_pick_locked()
                    return None, dec, completed_acp

                # Release succeeded -> clear held payload and retract axially along `-Z_tcp`
                # (slides side-grasp dexterous hand cleanly back off the object, and lifts
                # top-down parallel gripper / suction cup straight up off the object).
                self._place_release_result = dict(ack)
                self._held_payload = None
                retreat_base = self._approach_profile_base or self._profile
                eff_prof = retreat_base.for_arm(self._state.arm)
                ret_dist = self._place_opts.get("retreat_m") or min(eff_prof.retreat_m, 0.12)
                prev_handoff = self._state.last_handoff
                prev_arm = self._state.arm
                prev_target = self._state.target
                prev_target_base = self._state.last_target_base
                self._state = policy_mod.State(
                    mode=policy_mod.MODE_RETREAT,
                    target=prev_target,
                    arm=prev_arm,
                    frame=self._expected_frame,
                    profile=eff_prof,
                    retreat_distance_m=float(ret_dist),
                    retreat_direction="axial",
                    last_target_base=prev_target_base,
                    last_handoff=prev_handoff,
                )
                self._place_stage = "retreat"
                self._pick_req_id = ""
                self._pick_req_payload = None

            decision = policy_mod.step(
                candidates_3d=candidates_3d,
                live_flange_pose=live_flange,
                has_extrinsics=has_extr,
                config=self._config,
                state=self._state,
                dt=dt_val,
                scene=active_scene,
            )
            self._last_decision = decision
            completed_acp = None

            if self._pick_active and decision.status == policy_mod.ARRIVED:
                if self._pick_stage == "approach":
                    self._pick_handoff = decision.handoff
                    req_id = f"g_{uuid.uuid4().hex[:10]}"
                    now_m = time.monotonic()
                    self._pick_stage = "prepare_grasp"
                    self._pick_req_id = req_id
                    self._pick_req_sent_mono = now_m
                    self._pick_req_retry_mono = now_m
                    req_payload = {
                        "schema": GRASP_SCHEMA,
                        "req_id": req_id,
                        "op": "prepare_grasp",
                        "side": "auto",
                        "grasp_type": self._pick_opts.get("grasp_type", "auto"),
                        "force_level": self._pick_opts.get("force_level", "medium"),
                        "handoff": self._pick_handoff,
                        "stamp_ms": ts_ms,
                    }
                    self._pick_req_payload = req_payload
                    self._pending_grasp_cmds.append(dict(req_payload))
                    # Keep pick running — do not complete ACP yet
                elif self._pick_stage == "align_and_insert":
                    req_id = f"g_{uuid.uuid4().hex[:10]}"
                    now_m = time.monotonic()
                    self._pick_stage = "grasp"
                    self._pick_req_id = req_id
                    self._pick_req_sent_mono = now_m
                    self._pick_req_retry_mono = now_m
                    req_payload = {
                        "schema": GRASP_SCHEMA,
                        "req_id": req_id,
                        "op": "grasp",
                        "side": "auto",
                        "grasp_type": self._pick_opts.get("grasp_type", "auto"),
                        "force_level": self._pick_opts.get("force_level", "medium"),
                        "handoff": self._pick_handoff,
                        "stamp_ms": ts_ms,
                    }
                    self._pick_req_payload = req_payload
                    self._pending_grasp_cmds.append(dict(req_payload))
                elif self._pick_stage == "retreat":
                    self._last_pick_acp_meta = {
                        "handoff": self._pick_handoff,
                        "grasp": dict(self._pick_grasp_result) if isinstance(self._pick_grasp_result, dict) else None,
                        "held_payload": self._held_payload.to_dict() if self._held_payload is not None else None,
                    }
                    if self._acp_action_id:
                        completed_acp = (
                            self._acp_action_id,
                            self._acp_action_name,
                            self._state.target,
                            self._state.profile.name,
                            self._state.arm,
                        )
                        self._acp_action_id = ""
                        self._acp_action_name = ""
                    self._clear_pick_locked()
            elif self._place_active and decision.status == policy_mod.ARRIVED:
                if self._place_stage == "place_move":
                    self._place_summary = decision.handoff
                    if self._place_opts.get("auto_release", True):
                        req_id = f"r_{uuid.uuid4().hex[:10]}"
                        now_m = time.monotonic()
                        self._place_stage = "release"
                        self._pick_req_id = req_id
                        self._pick_req_sent_mono = now_m
                        self._pick_req_retry_mono = now_m
                        req_payload = {
                            "schema": GRASP_SCHEMA,
                            "req_id": req_id,
                            "op": "release",
                            "side": self._side_from_arm(self._state.arm),
                            "stamp_ms": ts_ms,
                        }
                        self._pick_req_payload = req_payload
                        self._pending_grasp_cmds.append(dict(req_payload))
                    else:
                        self._last_place_acp_meta = {
                            "place": self._place_summary,
                            "release": None,
                        }
                        if self._acp_action_id:
                            completed_acp = (
                                self._acp_action_id,
                                self._acp_action_name,
                                self._state.target,
                                self._state.profile.name,
                                self._state.arm,
                            )
                            self._acp_action_id = ""
                            self._acp_action_name = ""
                        self._clear_pick_locked()
                elif self._place_stage == "retreat":
                    self._last_place_acp_meta = {
                        "place": self._place_summary,
                        "release": dict(self._place_release_result) if isinstance(self._place_release_result, dict) else None,
                    }
                    if self._acp_action_id:
                        completed_acp = (
                            self._acp_action_id,
                            self._acp_action_name,
                            self._state.target,
                            self._state.profile.name,
                            self._state.arm,
                        )
                        self._acp_action_id = ""
                        self._acp_action_name = ""
                    self._clear_pick_locked()
            elif decision.status in (policy_mod.ARRIVED, policy_mod.FAILED):
                if (self._pick_active or self._place_active) and decision.status == policy_mod.FAILED:
                    self._clear_pick_locked()
                if self._acp_action_id:
                    completed_acp = (
                        self._acp_action_id,
                        self._acp_action_name,
                        self._state.target,
                        self._state.profile.name,
                        self._state.arm,
                    )
                    self._acp_action_id = ""
                    self._acp_action_name = ""

            if not decision.publishes:
                return None, decision, completed_acp
            self._seq += 1
            seq = self._seq
            self._published += 1
            msg = build_message(
                seq=seq,
                values=list(decision.flange_pose),
                mode=CONTROL_MODE,
                dof=ACTION_DIM,
                source="actucore:armnavi",
                stamp_ms=ts_ms,
                obs_stamp_ms=obs_ms,
                ttl_ms=self._ttl_ms,
                priority=int(self._cfg.get("priority", 50)),
            )
            if arm:
                msg["arm"] = arm
            if active_scene is not None:
                wire_scene = active_scene.to_wire_dict(max_obstacles=12)
                # During precision insert/retreat, keep tabletop protection AND unrelated
                # background obstacles active in IK; only exempt spheres within the target
                # grasp neighbourhood (or live TCP neighbourhood if target position is absent)
                # so fingers can close/lift cleanly without blindly wiping all scene obstacles.
                if self._state.mode in (policy_mod.MODE_ALIGN_INSERT, policy_mod.MODE_RETREAT) or (
                    self._state.mode == policy_mod.MODE_PLACE and self._state.place_stage == "descend"
                ):
                    tgt_pt = self._state.last_target_base
                    if tgt_pt is None and live_flange is not None:
                        live_tcp_now = geom_mod.flange_to_tcp(live_flange, self._state.profile.tcp_offset)
                        tgt_pt = (float(live_tcp_now[0]), float(live_tcp_now[1]), float(live_tcp_now[2]))
                    if tgt_pt is not None:
                        held_pad = (
                            0.5 * max(self._state.place_held_payload.extents_xy)
                            if (self._state.mode == policy_mod.MODE_PLACE and self._state.place_held_payload is not None)
                            else 0.0
                        )
                        exempt_r = max(0.12, float(self._state.profile.envelope_radius_m) + 0.10, held_pad + 0.10)
                        kept_obs = []
                        for obs in wire_scene.get("obstacles") or ():
                            c = obs.get("center") or ()
                            if len(c) >= 3:
                                d = math.sqrt(
                                    (float(c[0]) - tgt_pt[0]) ** 2
                                    + (float(c[1]) - tgt_pt[1]) ** 2
                                    + (float(c[2]) - tgt_pt[2]) ** 2
                                )
                                if d <= exempt_r + float(obs.get("radius_m") or 0.0):
                                    continue
                            kept_obs.append(obs)
                        wire_scene["obstacles"] = kept_obs
                # Always emit `scene` when an active depth snapshot exists (even when cleared)
                # so downstream IK immediately clears any stale obstacle cache.
                msg["scene"] = wire_scene
            return msg, decision, completed_acp

    def _tick(self):
        cmd, decision, completed_acp = self._step_tick()
        with self._lock:
            pub = self._publisher
            grasp_pub = self._grasp_publisher
            running = self._running
        if cmd is not None and pub is not None and running:
            from std_msgs.msg import String

            m = String()
            m.data = json.dumps(cmd, separators=(",", ":"))
            try:
                if self._running:
                    pub.publish(m)
            except Exception:  # noqa: BLE001
                log.debug("armnavi publisher.publish skipped during teardown", exc_info=True)
        # Flush any queued `motus.grasp/1` command to the wired hand/gripper card
        if grasp_pub is not None and running:
            while True:
                gcmd = self.pop_pending_grasp_command()
                if gcmd is None:
                    break
                from std_msgs.msg import String

                gm = String()
                gm.data = json.dumps(gcmd, separators=(",", ":"))
                try:
                    if self._running:
                        grasp_pub.publish(gm)
                except Exception:  # noqa: BLE001
                    log.debug("armnavi grasp_pub.publish skipped during teardown", exc_info=True)
        if completed_acp is not None:
            self._deliver_acp(decision, completed_acp)
        self._maybe_publish_view(decision)

    def _deliver_acp(
        self,
        decision: policy_mod.Decision,
        completed_acp: tuple[str, str, str, str, str],
    ):
        action_id, action_name, target, profile_name, arm = completed_acp
        if not action_id:
            return
        if decision.status == policy_mod.ARRIVED:
            status = "completed"
        elif decision.status == policy_mod.FAILED:
            status = "failed"
        else:
            return
        result = {
            "status": decision.status,
            "action": action_name,
            "reason": decision.reason,
            "target": target,
            "arm": arm,
            "profile": profile_name,
            "position_error_m": decision.position_error_m,
            "rotation_error_rad": decision.rotation_error_rad,
        }
        if decision.handoff is not None:
            result["handoff"] = decision.handoff
        if action_name == "pick":
            with self._lock:
                pick_meta, self._last_pick_acp_meta = self._last_pick_acp_meta, None
            if isinstance(pick_meta, dict):
                if pick_meta.get("handoff") is not None and "handoff" not in result:
                    result["handoff"] = pick_meta["handoff"]
                grasp_info = pick_meta.get("grasp")
                if isinstance(grasp_info, dict):
                    result["held"] = grasp_info.get("held")
                    result["grasp_status"] = grasp_info.get("grasp_status")
                    result["side"] = grasp_info.get("side")
                if pick_meta.get("held_payload") is not None:
                    result["held_payload"] = pick_meta["held_payload"]
        elif action_name == "place":
            with self._lock:
                place_meta, self._last_place_acp_meta = self._last_place_acp_meta, None
            if isinstance(place_meta, dict):
                if place_meta.get("place") is not None:
                    result["place"] = place_meta["place"]
                rel_info = place_meta.get("release")
                if isinstance(rel_info, dict):
                    result["released"] = rel_info.get("status") == "done"
                    result["side"] = rel_info.get("side")
        threading.Thread(
            target=self._post_acp, args=(action_id, status, result), daemon=True, name="armnavi_acp"
        ).start()

    def _post_acp(self, action_id: str, status: str, result: dict):
        from ..acp import post_acp

        ok = post_acp(
            action_id,
            self.PREFIX,
            status,
            result,
            timeout_s=_ACP_CALLBACK_TIMEOUT_S,
        )
        if not ok:
            with self._lock:
                self._acp_failures += 1

    # ── Background debug view publisher (human-only; never stalls control) ───

    def _ensure_view_thread(self):
        if self._view_thread is not None and self._view_thread.is_alive():
            return
        self._view_stop.clear()
        self._view_queue = queue.Queue(maxsize=1)
        t = threading.Thread(target=self._view_loop, daemon=True, name="armnavi_view")
        self._view_thread = t
        t.start()

    def _stop_view_thread(self):
        self._view_stop.set()
        t, self._view_thread = self._view_thread, None
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._view_queue = None

    def _maybe_publish_view(self, decision: policy_mod.Decision):
        if self._view_failed or self._view_publisher is None or self._view_hz <= 0:
            return
        now = time.monotonic()
        if now < self._view_next_at:
            return
        self._view_next_at = now + 1.0 / self._view_hz
        self._ensure_view_thread()
        if self._view_queue is None:
            return
        with self._lock:
            state_arm = self._state.arm
            state_track = self._state.tracker.describe()
            state_profile_name = self._state.profile.name
            state_box = self._state.tracker.last_bbox
            scene_snap = self._last_scene
        with self._obs_lock:
            flange = self._live_flange_pose_locked(state_arm)
            snapshot = {
                "depth_m": None if self._depth_map is None else self._depth_map.copy(),
                "rgb_jpeg": self._image_jpeg,
                "decision": decision,
                "track": state_track,
                "profile_name": state_profile_name,
                "box": state_box,
                "intrinsics": self._intrinsics,
                "extrinsics": self._extrinsics,
                "flange_matrix_base": geom_mod.pose_to_matrix(flange) if flange is not None else None,
                "scene": scene_snap,
                "blend": self._view_blend,
            }
        try:
            self._view_queue.put_nowait(snapshot)
        except queue.Full:
            pass

    def _view_loop(self):
        while not self._view_stop.is_set():
            q = self._view_queue
            if q is None:
                return
            try:
                snap = q.get(timeout=0.5)
            except queue.Empty:
                continue
            pub = self._view_publisher
            if pub is None:
                continue
            try:
                frame = view_mod.render(**snap)
                encoded = view_mod.encode(frame)
                from sensor_msgs.msg import CompressedImage

                msg = CompressedImage()
                msg.format = "jpeg"
                msg.data = encoded
                pub.publish(msg)
            except Exception as exc:  # noqa: BLE001
                log.warning("armnavi view render failed, disabling debug overlay: %s", exc)
                self._view_failed = True
                return

    def _error(self, message: str) -> dict:
        with self._lock:
            self._last_error = str(message)
        return {"state": "error", "message": str(message)}
