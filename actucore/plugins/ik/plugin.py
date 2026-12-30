"""通用逆运动学（IK）卡片：末端单点/连续序列 → 下游驱动 servo 关节位置指令流。

设计契约：
- 输出标准 `motus.control/1`（`mode: "joint_position"`, `format: "control/joint"`），
  直接复用现有驱动的 `servo` 卡片与 `ControlSink` 安全检查链。
- 支持两种控制来源：
  1. MCP 动作：`get_pose`（查询当前末端位姿与工作空间）、`move_to`（单点 SE(3) / 3D 平滑到位）、
     `move_by`（相对位移/角度微调）、`execute_sequence`（批量末端位姿序列连续执行）与 `interrupt`；
     所有执行动作均先完成逆解与全程自碰撞预检，通过后才入队下发（fail-closed）。
  2. 在线流式输入：画布接入 `control/eef` 话题，由 `StreamTracker` 实时链式求解并
     按 `effective_rate` 输出关节指令；无解或超门禁时静默不发，由下游 watchdog 保持。
- 多段混合驱动（如双臂+夹爪）：通过 `arm_group` 选中需要解 IK 的关节段，其余非 IK 段
  自动保持当前 `state/joint` 实时值并拼回完整 `dof` 长度。
"""

from __future__ import annotations

from collections import deque
import json
import logging
import math
import threading
import time
import uuid

from ..acp import post_acp
from ..control_stream import build as build_message
from ..control_stream import negotiate
from .collision import (
    DEFAULT_ARM_LINK_RADIUS_M,
    DEFAULT_BODY_LINK_RADIUS_M,
    DEFAULT_SAFETY_MARGIN_M,
    SelfCollisionChecker,
)
from .solver import (
    DAMPING_BASE,
    DAMPING_SINGULAR,
    IKSolver,
    KinematicsError,
    MAX_ITERATIONS,
    NULLSPACE_GAIN,
    POSITION_TOLERANCE,
    ROTATION_TOLERANCE,
    _rpy_to_matrix,
    matrix_to_quat,
    quat_to_matrix,
    validate_pose,
)
from .trajectory import (
    DEFAULT_ANCHOR_DRIFT,
    DEFAULT_MAX_JOINT_JUMP,
    DEFAULT_MAX_POS_STEP,
    DEFAULT_MAX_ROT_STEP,
    DEFAULT_MIN_DURATION_S,
    DEFAULT_SMOOTH_PASSES,
    StreamTracker,
    generate_circle_waypoints,
    generate_three_point_arc_waypoints,
    resample_joint_trajectory,
    solve_joint_space_point,
    solve_point_path,
    solve_sequence,
)

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/ik/cmd"
DEFAULT_POSE_TOPIC = "/actucore/ik/eef_pose"
DEFAULT_POSE_RATE_HZ = 5.0
URDF_FETCH_TIMEOUT_S = 3.0
# auto 模式下目标距离超过约半臂展（估计值 0.45 m）时优先自然快速的 MoveJ，中短距离优先精确直线 MoveL
MOVEJ_AUTO_DIST_M = 0.45
_ACP_TIMEOUT_S = 180
_NON_ARM_GROUP_KEYWORDS = ("waist", "torso", "leg", "head", "base", "lower_body", "gripper", "hand", "neck")
_HOT_CONFIG_KEYS = frozenset({
    "pose_rate_hz", "priority", "max_pos_step_m", "max_rot_step_rad",
    "max_joint_jump_rad", "anchor_drift_rad", "resource",
})
_ALL_CONFIG_KEYS = frozenset({
    "urdf_path", "urdf_xml", "tip_link", "base_link", "arm_group",
    "topic", "pose_topic", "pose_rate_hz", "rate_hz", "priority", "min_ttl_ms",
    "max_pos_step_m", "max_rot_step_rad", "max_joint_jump_rad",
    "position_tolerance_m", "rotation_tolerance_rad",
    "damping", "damping_singular", "nullspace_gain", "max_iterations",
    "anchor_drift_rad", "resource",
    "self_collision_check", "arm_link_radius_m", "body_link_radius_m", "collision_margin_m",
    "tool_tcp_offset", "tool_envelope_radius_m", "tool_envelopes",
    "stream_filter_min_cutoff", "stream_filter_beta", "stream_max_extrapolate_s",
})
_RESTART_ONLY_CONFIG_KEYS = _ALL_CONFIG_KEYS - _HOT_CONFIG_KEYS


def _urdf_qos():
    """标准 ROS 2 /robot_description 订阅 QoS（TRANSIENT_LOCAL + RELIABLE）。"""
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


def _sensor_qos():
    """订阅观测与控制流必须用 BEST_EFFORT，兼容驱动侧 BEST_EFFORT 发布者。"""
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.VOLATILE,
    )


def _collect_input_topics(args: dict) -> tuple[list[str], str]:
    """收集并校验显式传入的绝对 ROS 话题名，拒绝相对路径。"""
    raw: list[str] = []
    single = args.get("input_topic")
    if isinstance(single, str) and single.strip():
        raw.append(single.strip())
    multi = args.get("input_topics")
    if isinstance(multi, (list, tuple)):
        for item in multi:
            if isinstance(item, str) and item.strip():
                raw.append(item.strip())
    elif isinstance(multi, dict):
        for item in multi.values():
            if isinstance(item, str) and item.strip():
                raw.append(item.strip())

    topics: list[str] = []
    seen: set[str] = set()
    for t in raw:
        if not t.startswith("/"):
            return [], f"输入话题必须是绝对路径（以 '/' 开头），收到 {t!r}"
        if t not in seen:
            seen.add(t)
            topics.append(t)
    return topics, ""


def _make_slice(descriptor: dict, dof: int, joint_names: list, offset: int, count: int, name: str) -> dict:
    limits = descriptor.get("limits") or {}
    lower = limits.get("lower")
    upper = limits.get("upper")
    max_vel = limits.get("max_velocity")
    max_delta = limits.get("max_delta_per_step")
    sl = slice(offset, offset + count)
    return {
        "dof": dof,
        "offset": offset,
        "count": count,
        "group_name": name,
        "joint_names": joint_names[sl],
        "lower": [float(v) for v in lower[sl]] if isinstance(lower, list) and len(lower) == dof else None,
        "upper": [float(v) for v in upper[sl]] if isinstance(upper, list) and len(upper) == dof else None,
        "max_velocity": (
            [float(v) for v in max_vel[sl]]
            if isinstance(max_vel, list) and len(max_vel) == dof
            else [1.0] * count
        ),
        "max_delta": (
            [float(v) for v in max_delta[sl]]
            if isinstance(max_delta, list) and len(max_delta) == dof
            else None
        ),
        "all_lower": [float(v) for v in lower] if isinstance(lower, list) and len(lower) == dof else None,
        "all_upper": [float(v) for v in upper] if isinstance(upper, list) and len(upper) == dof else None,
    }


def _resolve_arm_slices(descriptor: dict, arm_group: str) -> tuple[list[dict], str]:
    """从下游 motus.control/1 descriptor 解析一条或多条活跃机械臂关节段。"""
    dof = int(descriptor.get("dof") or 0)
    if dof <= 0:
        return [], f"下游 descriptor.dof 无效：{dof}"

    joint_names = list(descriptor.get("joint_names") or [])
    if len(joint_names) != dof:
        return [], (
            f"下游 descriptor.joint_names 长度（{len(joint_names)}）"
            f"与 dof（{dof}）不一致"
        )

    groups = descriptor.get("groups") or []
    selected: list[tuple[int, int, str]] = []
    if arm_group:
        if not groups:
            return [], f"配置指定了 arm_group={arm_group!r}，但下游 descriptor 未声明 groups"
        matched = [g for g in groups if isinstance(g, dict) and g.get("name") == arm_group]
        if not matched:
            avail = [g.get("name") for g in groups if isinstance(g, dict)]
            return [], f"下游 descriptor.groups 中不存在 {arm_group!r}（可选：{avail}）"
        g = matched[0]
        selected.append((int(g.get("offset", 0)), int(g.get("count", 0)), arm_group))
    elif groups:
        # 留空时自动选中全部机械臂段（弧度单位、非 advisory、自由度 >= 3，跳过腰部/躯干/腿/头/夹爪与未换算的 deg 段）
        rad_groups = [
            g for g in groups
            if isinstance(g, dict)
            and str(g.get("unit") or "").lower() in ("rad", "")
            and not g.get("advisory")
        ]
        arm_groups = [
            g for g in rad_groups
            if int(g.get("count", 0)) >= 3
            and not any(
                kw in str(g.get("name") or "").lower() or kw in str(g.get("resource") or "").lower()
                for kw in _NON_ARM_GROUP_KEYWORDS
            )
        ]
        if not arm_groups:
            return [], "下游 descriptor.groups 中未找到自由度 >= 3 的机械臂关节段（请显式配置 arm_group）"
        for idx, g in enumerate(arm_groups):
            name = str(g.get("name") or f"arm_{idx}")
            selected.append((int(g.get("offset", 0)), int(g.get("count", 0)), name))
    else:
        selected.append((0, dof, "default"))

    slices: list[dict] = []
    for offset, count, name in selected:
        if count <= 0 or offset < 0 or offset + count > dof:
            return [], f"无效的关节段范围：name={name!r}, offset={offset}, count={count}, dof={dof}"
        slices.append(_make_slice(descriptor, dof, joint_names, offset, count, name))
    if not slices:
        return [], "下游 descriptor 中未找到可用的机械臂关节段"
    return slices, ""


class IKPlugin:
    PREFIX = "ik"

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._topic = str(self._cfg.get("topic") or DEFAULT_TOPIC)
        self._pose_topic = str(self._cfg.get("pose_topic") or DEFAULT_POSE_TOPIC)
        self._pose_rate_hz = float(self._cfg.get("pose_rate_hz") or DEFAULT_POSE_RATE_HZ)

        # 控制面状态锁（绝不持锁做 ROS destroy/remove 或耗时 IO）
        self._lock = threading.RLock()
        self._obs_lock = threading.RLock()
        self._tracker_lock = threading.RLock()

        self._descriptor: dict = {}
        self._arm_slices: dict[str, dict] = {}
        self._solvers: dict[str, IKSolver] = {}
        self._trackers: dict[str, StreamTracker] = {}
        self._arm_link_sets: dict[str, set[str]] = {}
        self._collision_checker: SelfCollisionChecker | None = None
        self._default_arm: str = ""
        # 指向默认臂（兼容单臂访问）
        self._arm_slice: dict = {}
        self._solver: IKSolver | None = None
        self._tracker: StreamTracker | None = None

        self._node = None
        self._publisher = None
        self._pose_publisher = None
        self._timer = None
        self._subscriptions: list = []
        self._last_pose_pub_mono = 0.0

        self._running = False
        self._starting = False
        self._rate_hz = 30.0
        self._ttl_ms = 100
        self._seq = 0
        self._published = 0
        self._reject_count = 0
        self._last_reject_reason = ""
        self._last_error = ""

        # 待下发的按臂独立定频关节轨迹队列（支持双臂同步并发执行与 repeat=-1 无限循环）
        self._queues: dict[str, list[tuple[float, ...]]] = {}
        self._queue_indices: dict[str, int] = {}
        self._loop_trajs: dict[str, tuple[tuple[float, ...], ...]] = {}
        self._last_sent_arm: dict[str, tuple[tuple[float, ...], float]] = {}
        # 非阻塞 ACP 完成态跟踪：action_id -> {arms, remaining, summary}
        self._acp_actions: dict[str, dict] = {}
        self._arm_action_id: dict[str, str] = {}

        # 实时观测（由 ROS 订阅回调更新）
        self._joint_state: list[float] | None = None
        self._joint_state_ms = 0
        self._joint_state_recv_mono = 0.0
        self._joint_history: deque[tuple[int, tuple[float, ...]]] = deque(maxlen=256)
        self._full_joint_map: dict[str, float] = {}
        self._stream_eef_pose: tuple[float, ...] | None = None
        self._stream_eef_arm: str = ""
        self._stream_eef_ms = 0
        self._stream_eef_obs_ms = 0
        self._stream_eef_recv_ms = 0
        self._stream_eef_recv_mono = 0.0
        self._stream_eef_ttl_ms = 250
        self._stream_eef_seq = 0
        self._last_stream_eef_seq = 0
        self._stream_scene: dict | None = None
        self._stream_scene_recv_ms = 0
        self._stream_scene_recv_mono = 0.0

    # ── 工具 schema ──────────────────────────────────────────────────────────

    def _resources(self) -> list[str]:
        groups = self._descriptor.get("groups")
        if isinstance(groups, list) and groups:
            arm_group = str(self._cfg.get("arm_group") or "")
            resources = []
            for g in groups:
                if not isinstance(g, dict):
                    continue
                if arm_group and g.get("name") != arm_group:
                    continue
                res = str(g.get("resource") or g.get("name") or "").strip()
                if res and res not in resources:
                    resources.append(res)
            if resources:
                return resources
        default_res = str(self._cfg.get("resource") or "arm").strip()
        return [default_res] if default_res else ["arm"]

    def get_tools(self) -> list:
        arm_names = list(self._solvers)
        arm_prop: dict = {
            "type": "string",
            "description": (
                f"机械臂名称（当前可用：{arm_names}；也支持 left/right/左臂/右臂，缺省为默认臂）"
                if arm_names
                else "可选臂段名（移动前先无参调用 get_pose 获取全部可用机械臂名称；也支持 left/right/左臂/右臂）"
            ),
        }
        if arm_names:
            arm_prop["enum"] = arm_names
        return [{
            "name": "ik",
            "type": "processor",
            "multiInstance": False,
            "description": (
                "通用机械臂逆运动学（IK）与关节轨迹控制卡片（支持自动自碰撞避让与预检、S 曲线平滑及多臂同步）："
                "可通过 get_pose 查询可用臂名、base_link 坐标参考、当前关节角/旋转轴/限位、推荐参考位姿与全身地标。"
                "支持五类运动控制：move_to（点到点到位）、move_by（相对微调）、move_arc（圆弧/整圆）、"
                "execute_sequence（多点折线或异构多臂同步）、move_joints（按关节角直控或同步复位到 rest_joints_deg）。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start", "stop", "info", "config",
                            "get_pose", "move_to", "move_by", "move_arc", "move_joints",
                            "execute_sequence", "stop_motion", "interrupt",
                        ],
                    },
                    "joints": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选关节角列表（弧度，用于 get_pose 离线正解查询；缺省用当前实时角）",
                    },
                    "arm": arm_prop,
                    "pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": (
                            "目标末端位姿（米，base_link 系 +X前/+Y左/+Z上）：优先传 3 维 [x,y,z]（仅控位置，不限手腕朝向）；"
                            "需控手腕朝向时传 7 维 [x,y,z,qx,qy,qz,qw]（qw 在最后，无旋转为 [0,0,0,1]）"
                        ),
                    },
                    "poses": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": (
                            "目标末端位姿序列（米），仅需传关键顶点（内部自动 2cm 直线插值与拐角平滑）；"
                            "每项为 3 维 [x,y,z] 或 7 维 [x,y,z,qx,qy,qz,qw]（qw 在最后）"
                        ),
                    },
                    "dx": {"type": "number", "description": "相对当前末端前后位移增量（米，+X 向前）"},
                    "dy": {"type": "number", "description": "相对当前末端左右位移增量（米，+Y 向左）"},
                    "dz": {"type": "number", "description": "相对当前末端上下位移增量（米，+Z 向上）"},
                    "droll": {"type": "number", "description": "相对当前末端绕 X 轴旋转增量（弧度）"},
                    "dpitch": {"type": "number", "description": "相对当前末端绕 Y 轴旋转增量（弧度）"},
                    "dyaw": {"type": "number", "description": "相对当前末端绕 Z 轴旋转增量（弧度）"},
                    "keep_orientation": {
                        "type": "boolean",
                        "description": "move_by 仅平移时是否锁定手腕朝向（默认 false，自由适配更易收敛）",
                    },
                    "seed": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选初值关节角（弧度，缺省自动用当前实时/在途角）",
                    },
                    "extra_joints": {
                        "type": "object",
                        "description": "链上非活跃关节的当前角度映射（如腰部关节，弧度）",
                    },
                    "connect_from_current": {
                        "type": "boolean",
                        "description": "execute_sequence 是否先从当前末端平滑过渡到序列首点（默认 true）",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "linear", "joint"],
                        "description": (
                            "move_to 规划模式：auto（默认，大跨度 >0.45m 优先自然快速的 MoveJ，中短距离优先精确直线 MoveL，遇奇异或自碰自动互为回退）；"
                            "linear（严格笛卡尔直线）；joint（关节空间直达）"
                        ),
                    },
                    "elbow_pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选肘部目标 3D 位置 [x,y,z]（米，冗余臂零空间生效：不损末端精度，引导肘部抬平/外展，如敬礼）",
                    },
                    "center": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "move_arc 圆心 [x,y,z]（米，与 radius 配合画圆/圆弧）",
                    },
                    "radius": {
                        "type": "number",
                        "description": "move_arc 半径（米，如 0.12）",
                    },
                    "plane": {
                        "type": "string",
                        "enum": ["yz", "xy", "xz"],
                        "description": "move_arc 所在平面：yz（默认，身前竖直画布）、xy（水平桌面）、xz（侧面竖直面）",
                    },
                    "angle_deg": {
                        "type": "number",
                        "description": "move_arc 圆心角（度，默认 360 整圆，正逆时针/负顺时针，支持 180 半圆、720 两圈）",
                    },
                    "start_angle_deg": {
                        "type": "number",
                        "description": "move_arc 起始相位角（度，默认 0）",
                    },
                    "via": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "move_arc 三点定弧途经点 [x,y,z]（米，与 target 配合）",
                    },
                    "target": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "move_arc 三点定弧终点 [x,y,z]（米）",
                    },
                    "arms": {
                        "type": "object",
                        "description": (
                            "多臂同步目标字典（一次调用同拍起跑并做双臂互碰联合预检）："
                            "move_to 传 {\"arm_l\": [x,y,z], \"arm_r\": {\"pose\":[...],\"elbow_pose\":[...]}}；"
                            "execute_sequence 支持混合传参（某臂传圆弧字典 {\"center\":[...],\"radius\":0.1,\"plane\":\"yz\"}、另臂传折线顶点列表 [[...],...]）；"
                            "move_arc 传 {\"arm_l\": {\"center\":[...],\"radius\":0.1}, ...}；"
                            "move_joints 传 {\"arm_l\": {\"targets_deg\": ...}, \"arm_r\": {\"targets_deg\": ...}}"
                        ),
                    },
                    "speed_scale": {
                        "type": "number",
                        "description": "可选速度倍率 [0.1, 1.0]（默认 1.0；仅允许减速不超限速，如 0.4 为慢速轻柔移动）",
                    },
                    "targets_deg": {
                        "type": ["object", "array"],
                        "description": "move_joints 绝对目标关节角（度）：传关节名字典（未列关节保持当前角）或完整自由度数组",
                    },
                    "deltas_deg": {
                        "type": ["object", "array"],
                        "description": "move_joints 相对关节角增量（度）：传关节名字典（如仅微调单关节）或完整自由度数组",
                    },
                    "targets": {
                        "type": ["object", "array"],
                        "description": "move_joints 绝对目标关节角（弧度，支持字典或完整自由度数组）",
                    },
                    "deltas": {
                        "type": ["object", "array"],
                        "description": "move_joints 相对关节角增量（弧度，支持字典或完整自由度数组）",
                    },
                    "sync_duration": {
                        "type": "boolean",
                        "description": "传 arms 多臂同步时是否自动对齐时长、同起同落（默认 true；false 则各臂独立最快完成）",
                    },
                    "repeat": {
                        "type": "integer",
                        "description": (
                            "execute_sequence 连续重复次数：默认 1；1~20 表示连续执行指定次数后自动结束；"
                            "-1 表示无限循环（直到调用 stop_motion 或下发新动作覆盖）。"
                            "需要重复多次或持续循环直到喊停时一次传入，内部无缝衔接零停顿，切勿多轮反复重调"
                        ),
                    },
                    "ping_pong": {
                        "type": "boolean",
                        "description": (
                            "execute_sequence 往返开关（默认 false）：true 时沿路径原路往返"
                            "（如 [A, B, C] 生成 A→B→C→B→A，适合挥手、摆动、来回画线）；"
                            "false 时单向循环（repeat!=1 时自动闭合回起点，适合画圆/画方/画V）"
                        ),
                    },
                    "input_topic": {"type": "string"},
                    "input_topics": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "input_bindings": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "control_interface": {"type": "object"},
                    "eef_profile": {"type": "object"},
                    "urdf_xml": {"type": "string"},
                },
                "required": ["action"],
                "x-action-params": {
                    "get_pose": {
                        "params": ["arm"],
                        "description": "查询当前可用机械臂名、末端位姿、joints_deg、joint_axes、joint_limits_deg、recommended_poses_m、rest_joints_deg 及全身 3D 地标 body_landmarks_m（只读查询，不动真机）",
                    },
                    "move_to": {
                        "params": ["pose", "arm", "arms", "mode", "elbow_pose", "speed_scale", "sync_duration"],
                        "description": "点到点平滑到位（预检失败不动真机，求解器自动避让躯干/头部）：大范围伸展可直接参考 get_pose 的 recommended_poses_m；需引导肘部姿态时可附加 elbow_pose；多臂同时到位可用 arms（默认同起同落）",
                    },
                    "move_by": {
                        "params": ["arm", "dx", "dy", "dz", "droll", "dpitch", "dyaw", "keep_orientation", "speed_scale"],
                        "description": "相对当前末端进行平移或旋转微调（+X前/+Y左/+Z上，单位米/弧度）",
                    },
                    "move_arc": {
                        "params": ["arm", "center", "radius", "plane", "angle_deg", "start_angle_deg", "via", "target", "arms", "speed_scale", "sync_duration"],
                        "description": "沿圆或空间三点弧平滑运动（内部自动 2cm 采样与 S 曲线平滑）：画圆传 center+radius（默认 plane=yz 身前竖直面）；绕障弧传 via+target；多臂同时画弧传 arms",
                    },
                    "move_joints": {
                        "params": ["arm", "targets_deg", "deltas_deg", "targets", "deltas", "arms", "speed_scale", "sync_duration"],
                        "description": "按关节角直接控制（支持度 targets_deg/deltas_deg 与弧度 targets/deltas，自动做限位与自碰撞预检）：可用于单关节精确微调（参考 joints_deg/joint_axes/joint_limits_deg）或同步复位到 rest_joints_deg",
                    },
                    "execute_sequence": {
                        "params": ["poses", "arm", "arms", "repeat", "ping_pong", "speed_scale", "sync_duration"],
                        "description": (
                            "连续轨迹执行（预检失败不动真机，自动 2cm 直线插值与拐角平滑）：画折线/图形只需传关键顶点；"
                            "重复多遍传 repeat=2~20，持续循环直到喊停传 repeat=-1（不阻塞对话，用户喊停时调 stop_motion 即可）；"
                            "往返挥手/来回摆动加 ping_pong=true；多臂异构同步通过 arms 分别传圆弧字典或顶点列表"
                        ),
                    },
                    "stop_motion": {
                        "params": ["arm"],
                        "description": (
                            "平滑停止机械臂当前运动或无限循环并保持当前姿态（不传 arm 停止全部臂）。"
                            "不会触发全机急停或关闭底层使能，停完可直接下发下一个动作；用户喊停、结束循环时优先调用本动作"
                        ),
                    },
                },
                "x-completion": {
                    "actions": ["move_to", "move_by", "move_arc", "move_joints", "execute_sequence"],
                    "timeout": _ACP_TIMEOUT_S,
                },
                "x-hooks": {
                    "on_interrupt_all": {"action": "interrupt"},
                    "on_interrupt_motion": {"action": "interrupt"},
                },
                "x-is-dangerous": True,
                "x-resource": self._resources(),
            },
            "configSchema": {
                "type": "object",
                "properties": {
                    "arm_group": {"type": "string", "default": "", "scope": "instance"},
                    "tip_link": {"type": "string", "default": "", "scope": "shared"},
                    "urdf_path": {"type": "string", "default": "", "scope": "shared"},
                },
                "required": [],
            },
            "topic_out": [
                {
                    "topic": self._topic,
                    "format": "control/joint",
                    "desc": "motus.control/1 关节位置指令流",
                },
                {
                    "topic": self._pose_topic,
                    "format": "state/eef",
                    "desc": "当前末端位姿与可达范围摘要（FK，连接 armnavi 的 state/eef 端口）",
                },
            ],
            "topic_in": [
                {"format": "sensor/skeleton", "desc": "全身实时关节状态（连接驱动 joints 卡片，自动按关节名对齐）"},
                {"format": "control/eef", "desc": "在线末端位姿流（可选）"},
            ],
        }]

    # ── MCP dispatch ─────────────────────────────────────────────────────────

    def dispatch(self, name: str, args: dict):
        if name != self.PREFIX:
            return self._error(f"未知工具：{name!r}")
        args = args or {}
        action = args.get("action")
        try:
            if action == "start":
                return self._start(args)
            if action == "stop":
                return self._stop()
            if action == "info":
                return self._info()
            if action == "config":
                return self._config(args)
            if action == "get_pose":
                return self._get_pose_action(args)
            if action == "move_to":
                return self._move_to_action(args)
            if action == "move_by":
                return self._move_by_action(args)
            if action == "move_arc":
                return self._move_arc_action(args)
            if action == "move_joints":
                return self._move_joints_action(args)
            if action == "execute_sequence":
                return self._execute_sequence_action(args)
            if action == "stop_motion":
                return self._stop_motion_action(args)
            if action == "interrupt":
                return self._interrupt(args)
        except KinematicsError as exc:
            return self._error(str(exc))
        return self._error(f"未知动作：{action!r}")

    # ── 生命周期 ─────────────────────────────────────────────────────────────

    def _fetch_urdf_from_topic(self, urdf_topic: str, timeout_s: float = URDF_FETCH_TIMEOUT_S) -> str:
        """从驱动侧 TRANSIENT_LOCAL ROS 2 话题一次性拉取 URDF XML。

        Note: 仅在 `start` 阶段执行一次有界阻塞等待（默认 <= 3.0s，受 `_starting` 态覆盖）。
        """
        if not urdf_topic or not urdf_topic.startswith("/") or self._executor is None:
            return ""
        from rclpy.node import Node
        from std_msgs.msg import String

        received: list[str] = []
        done = threading.Event()

        def _on_urdf(msg):
            data = getattr(msg, "data", "")
            if isinstance(data, str) and data.strip() and not done.is_set():
                received.append(data)
                done.set()

        node = Node("actucore_ik_urdf_fetch")
        try:
            node.create_subscription(String, urdf_topic, _on_urdf, _urdf_qos())
            self._executor.add_node(node)
            done.wait(timeout=max(0.1, float(timeout_s)))
        finally:
            try:
                self._executor.remove_node(node)
            except Exception:          # noqa: BLE001
                pass
            try:
                node.destroy_node()
            except Exception:          # noqa: BLE001
                pass
        return received[0] if received else ""

    def _resolve_urdf_xml(self, explicit_urdf_xml: str | None = None) -> tuple[str | None, str | None]:
        xml_text = explicit_urdf_xml or self._cfg.get("urdf_xml") or None
        urdf_path = str(self._cfg.get("urdf_path") or "").strip() or None
        if xml_text is None and not urdf_path:
            urdf_topic = str(
                self._descriptor.get("urdf_topic") or self._cfg.get("urdf_topic") or ""
            ).strip()
            if urdf_topic:
                fetched = self._fetch_urdf_from_topic(urdf_topic)
                if not fetched:
                    raise KinematicsError(
                        f"在 {URDF_FETCH_TIMEOUT_S:.1f}s 内未从 {urdf_topic!r} 收到 URDF 模型"
                    )
                xml_text = fetched
        return xml_text, urdf_path

    def _build_solver(
        self,
        *,
        urdf_xml: str | None = None,
        urdf_path: str | None = None,
        arm_slice: dict | None = None,
        allow_cfg_tip: bool = True,
    ) -> IKSolver:
        if urdf_xml is None and urdf_path is None:
            urdf_xml, urdf_path = self._resolve_urdf_xml()
        base_link = str(self._cfg.get("base_link") or "").strip() or (
            str(self._descriptor.get("frame") or "").strip() or None
        )
        joint_names = (arm_slice or {}).get("joint_names") or None
        lower = (arm_slice or {}).get("lower")
        upper = (arm_slice or {}).get("upper")

        # tip_link 优先级：用户手填（仅单臂场景生效） > URDF 自动推导
        cfg_tip = str(self._cfg.get("tip_link") or "").strip() if allow_cfg_tip else ""
        tip_link = cfg_tip or None

        return IKSolver(
            urdf_xml=urdf_xml,
            urdf_path=urdf_path,
            tip_link=tip_link,
            base_link=base_link,
            joint_names=joint_names,
            lower_limits=lower,
            upper_limits=upper,
            damping=float(self._cfg.get("damping", DAMPING_BASE)),
            damping_singular=float(self._cfg.get("damping_singular", DAMPING_SINGULAR)),
            max_iterations=int(self._cfg.get("max_iterations", MAX_ITERATIONS)),
            position_tolerance=float(self._cfg.get("position_tolerance_m", POSITION_TOLERANCE)),
            rotation_tolerance=float(self._cfg.get("rotation_tolerance_rad", ROTATION_TOLERANCE)),
            nullspace_gain=float(self._cfg.get("nullspace_gain", NULLSPACE_GAIN)),
        )

    def _start(self, args: dict) -> dict:
        descriptor = args.get("control_interface")
        if not isinstance(descriptor, dict) or not descriptor:
            return self._error(
                "未收到下游控制接口声明（control_interface）：请在画布上将本卡片的输出"
                "连到一张驱动的关节控制（servo）卡片"
            )

        # 1. 解析并校验下游一条或多条机械臂关节段
        arm_group = str(self._cfg.get("arm_group") or "").strip()
        arm_slices, slice_err = _resolve_arm_slices(descriptor, arm_group)
        if slice_err or not arm_slices:
            return self._error(slice_err or "无法解析下游关节空间")

        # 2. 用通用 control_stream.negotiate 核对动作空间、总维度和频率
        capabilities = {
            "control_mode": "joint_position",
            "action_dim": arm_slices[0]["dof"],
            "control_hz": self._cfg.get("rate_hz") or (descriptor.get("rate") or {}).get("expected_hz") or 30.0,
        }
        problems = negotiate.check(capabilities, descriptor, label="IK 卡片")
        if problems:
            return self._error("与下游动作空间不匹配：" + "；".join(problems))

        # 3. 校验输入话题（禁止相对路径）
        topics, topic_err = _collect_input_topics(args)
        if topic_err:
            return self._error(topic_err)

        # 4. 拉取一次 URDF，为每条臂构建求解器与流式跟踪器
        rate_hz = negotiate.effective_rate(capabilities, descriptor, self._cfg.get("rate_hz"))
        ttl_ms = negotiate.ttl_ms(rate_hz, descriptor)
        # Cross-domain DDS/socket-bridge & OS/GC jitter on Jetson real hardware (measured on
        # Tianyi 2.0 10.100.129.72: 66 ms TTL at 30 Hz dropped 260/1212 = 21.5% frames and
        # caused 5 watchdog holds) requires >= 150 ms headroom; trade-off: a driver will
        # honour a command for up to 150 ms after generation, strictly bounded by the driver's
        # declared `max_command_ttl_ms` / `watchdog_ms` (skipped when `ttl_cap == 0`).
        rate_desc = (descriptor or {}).get("rate") or {}
        try:
            raw_wd = rate_desc.get("watchdog_ms")
            f_wd = float(raw_wd) if raw_wd is not None and not isinstance(raw_wd, bool) else 0.0
            watchdog_ms = int(f_wd) if math.isfinite(f_wd) else 0
        except (TypeError, ValueError, OverflowError):
            watchdog_ms = 0
        try:
            raw_mct = rate_desc.get("max_command_ttl_ms")
            if raw_mct is not None and not isinstance(raw_mct, bool):
                f_mct = float(raw_mct)
                max_cmd_ttl = int(f_mct) if math.isfinite(f_mct) else watchdog_ms
            else:
                max_cmd_ttl = watchdog_ms
        except (TypeError, ValueError, OverflowError):
            max_cmd_ttl = watchdog_ms
        ttl_cap = min(v for v in (max_cmd_ttl, watchdog_ms) if v > 0) if (max_cmd_ttl > 0 or watchdog_ms > 0) else 0
        # Apply configurable cross-domain jitter floor (`min_ttl_ms`, default 150 ms;
        # set 0 to disable) consistently whether or not the downstream driver declares
        # `watchdog_ms` / `max_command_ttl_ms`. When a downstream cap is declared it
        # always takes precedence; when omitted (`ttl_cap == 0`), bound by 250 ms so
        # stale commands never stay valid unboundedly.
        raw_min_ttl = self._cfg.get("min_ttl_ms", 150)
        if raw_min_ttl is None or isinstance(raw_min_ttl, bool):
            min_ttl_ms = 150
        else:
            try:
                f_min_ttl = float(raw_min_ttl)
                min_ttl_ms = max(0, min(250, int(f_min_ttl))) if math.isfinite(f_min_ttl) else 150
            except (TypeError, ValueError, OverflowError):
                min_ttl_ms = 150
        ttl_ms = max(ttl_ms, min_ttl_ms)
        if ttl_cap > 0:
            ttl_ms = min(ttl_cap, ttl_ms)
        else:
            ttl_ms = min(250, ttl_ms)

        prev_descriptor = self._descriptor
        with self._lock:
            self._starting = True
        self._descriptor = dict(descriptor)
        try:
            try:
                xml_text, urdf_path = self._resolve_urdf_xml(args.get("urdf_xml"))
                if xml_text is None and urdf_path:
                    with open(urdf_path, "r", encoding="utf-8") as fh:
                        xml_text = fh.read()
                solvers: dict[str, IKSolver] = {}
                slices_map: dict[str, dict] = {}
                trackers: dict[str, StreamTracker] = {}
                # 多臂自动加载时，仅当配置显式限定单条 arm_group 才用全局 tip_link 覆盖
                allow_cfg_tip = len(arm_slices) <= 1 or bool(arm_group)
                for sl in arm_slices:
                    arm_name = sl["group_name"]
                    solver = self._build_solver(
                        urdf_xml=xml_text,
                        urdf_path=None if xml_text else urdf_path,
                        arm_slice=sl,
                        allow_cfg_tip=allow_cfg_tip,
                    )
                    # 在启动阶段预热工作空间采样缓存，避免首次定时发布阻塞 30 Hz _tick
                    solver.workspace_summary()
                    solvers[arm_name] = solver
                    slices_map[arm_name] = sl
                    # Keep 0.78× headroom on per-tick joint delta so 26-28 ms timer/bridge
                    # bursts stay strictly below ControlSink's declared max_velocity (measured
                    # on Tianyi 2.0 10.100.129.72: 0.85× still produced occasional 0.501-0.56 rad/s
                    # rejects against the 0.5 rad/s limit).
                    stream_max_delta = (
                        [float(v) * 0.78 for v in sl["max_delta"]]
                        if sl["max_delta"] is not None
                        else None
                    )
                    trackers[arm_name] = StreamTracker(
                        solver,
                        max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
                        max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
                        max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
                        max_delta_per_step=stream_max_delta,
                        anchor_drift=float(self._cfg.get("anchor_drift_rad", DEFAULT_ANCHOR_DRIFT)),
                        filter_min_cutoff=self._cfg.get("stream_filter_min_cutoff"),
                        filter_beta=float(self._cfg.get("stream_filter_beta", 0.05)),
                        max_extrapolate_s=float(self._cfg.get("stream_max_extrapolate_s", 0.08)),
                    )
                tool_envelopes = self._resolve_tool_envelopes(solvers, args.get("eef_profile"))
                collision_checker = (
                    SelfCollisionChecker(
                        xml_text,
                        arm_link_radius_m=float(self._cfg.get("arm_link_radius_m", DEFAULT_ARM_LINK_RADIUS_M)),
                        body_link_radius_m=float(self._cfg.get("body_link_radius_m", DEFAULT_BODY_LINK_RADIUS_M)),
                        safety_margin_m=float(self._cfg.get("collision_margin_m", DEFAULT_SAFETY_MARGIN_M)),
                        tool_envelopes=tool_envelopes,
                    )
                    if xml_text and bool(self._cfg.get("self_collision_check", True))
                    else None
                )
                default_arm = arm_slices[0]["group_name"]
                default_tracker = trackers[default_arm]
            except (KinematicsError, OSError) as exc:
                self._descriptor = prev_descriptor
                return self._error(f"初始化 IK 求解器失败：{exc}")

            # 先清理旧实例（锁外）
            self._stop()

            # 5. 建立 ROS 节点、发布器、订阅器；成功后再提交求解器状态，避免失败后残留半初始化状态
            with self._lock:
                self._rate_hz = rate_hz
            try:
                self._open_ros(topics)
            except Exception as exc:      # noqa: BLE001
                self._stop()
                with self._lock:
                    self._descriptor = prev_descriptor
                return self._error(f"启动 ROS 节点失败：{exc}")

            with self._obs_lock:
                self._joint_state = None
                self._joint_state_ms = 0
                self._joint_state_recv_mono = 0.0
                self._joint_history.clear()
                self._full_joint_map = {}
                self._stream_eef_pose = None
                self._stream_eef_arm = ""
                self._stream_eef_ms = 0
                self._stream_eef_obs_ms = 0
                self._stream_eef_recv_ms = 0
                self._stream_eef_recv_mono = 0.0
                self._stream_eef_seq = 0
                self._last_stream_eef_seq = 0
                self._stream_scene = None
                self._stream_scene_recv_ms = 0
                self._stream_scene_recv_mono = 0.0
            with self._lock:
                self._descriptor = dict(descriptor)
                self._arm_slices = slices_map
                self._solvers = solvers
                self._trackers = trackers
                self._arm_link_sets = {}
                self._collision_checker = collision_checker
                self._default_arm = default_arm
                self._arm_slice = slices_map[default_arm]
                self._solver = solvers[default_arm]
                self._tracker = default_tracker
                self._rate_hz = rate_hz
                self._ttl_ms = ttl_ms
                self._seq = 0
                self._published = 0
                self._reject_count = 0
                self._last_reject_reason = ""
                self._last_error = ""
                self._queues = {}
                self._queue_indices = {}
                self._loop_trajs = {}
                self._last_sent_arm = {}
                self._running = True
        finally:
            with self._lock:
                self._starting = False

        default_solver = solvers[default_arm]
        return {
            "state": "running",
            "topic": self._topic,
            "rate_hz": self._rate_hz,
            "ttl_ms": self._ttl_ms,
            "base_link": default_solver.base_link,
            "tip_link": default_solver.tip_link,
            "joint_names": list(default_solver.joint_names),
            "dof": arm_slices[0]["dof"],
            "arm_group": default_arm,
            "arms": {
                name: {"tip_link": s.tip_link, "joint_names": list(s.joint_names)}
                for name, s in solvers.items()
            },
            "input_topics": topics,
        }

    def _open_ros(self, topics: list[str]):
        if self._executor is None:
            return
        from rclpy.node import Node
        from std_msgs.msg import String

        qos = _sensor_qos()
        node = Node("actucore_ik")
        publisher = node.create_publisher(String, self._topic, qos)
        pose_publisher = node.create_publisher(String, self._pose_topic, qos)
        timer = node.create_timer(1.0 / self._rate_hz, self._tick)
        subs = [
            node.create_subscription(String, topic, self._on_json_input, qos)
            for topic in topics
        ]
        with self._lock:
            self._node = node
            self._publisher = publisher
            self._pose_publisher = pose_publisher
            self._timer = timer
            self._subscriptions = subs
            self._last_pose_pub_mono = 0.0
        self._executor.add_node(node)

    def _stop(self) -> dict:
        with self._lock:
            node = self._node
            timer = self._timer
            self._node = None
            self._publisher = None
            self._pose_publisher = None
            self._timer = None
            self._subscriptions = []
            self._running = False
            self._queues = {}
            self._queue_indices = {}
            self._loop_trajs = {}
            self._last_sent_arm = {}
            acp_to_fail = self._drain_acp_actions_locked(reason="stopped")
            with self._tracker_lock:
                for tr in self._trackers.values():
                    tr.reset()
                if self._tracker is not None:
                    self._tracker.reset()

        for aid, res in acp_to_fail:
            self._fire_acp_async(aid, "failed", res)

        if timer is not None:
            try:
                timer.cancel()
            except Exception:          # noqa: BLE001
                pass
        if node is not None:
            if self._executor is not None:
                try:
                    self._executor.remove_node(node)
                except Exception:      # noqa: BLE001
                    log.debug("remove_node failed during ik stop", exc_info=True)
            try:
                node.destroy_node()
            except Exception:          # noqa: BLE001
                log.debug("destroy_node failed during ik stop", exc_info=True)

        return {"state": "stopped"}

    def stop(self):
        self._stop()

    def _cancel_arms(self, args: dict | None, *, reason: str) -> dict:
        raw_arm = str((args or {}).get("arm") or "").strip()
        acp_to_fail: list[tuple[str, dict]] = []
        with self._lock:
            target_arm = ""
            if raw_arm:
                if raw_arm in self._solvers:
                    target_arm = raw_arm
                else:
                    aliased = self._match_arm_alias(raw_arm, list(self._solvers))
                    if aliased is not None:
                        target_arm = aliased
                    else:
                        return self._error(
                            f"未知的臂段 {raw_arm!r}（请使用下游 descriptor.groups[].name 声明的标准臂名：{list(self._solvers)}）"
                        )
            if target_arm:
                self._queues.pop(target_arm, None)
                self._queue_indices.pop(target_arm, None)
                self._loop_trajs.pop(target_arm, None)
                self._last_sent_arm.pop(target_arm, None)
                acp_to_fail.extend(self._fail_acp_for_arms_locked([target_arm], reason=reason))
                with self._tracker_lock:
                    if target_arm in self._trackers:
                        self._trackers[target_arm].reset()
                    if target_arm == self._default_arm and self._tracker is not None:
                        self._tracker.reset()
            else:
                self._queues = {}
                self._queue_indices = {}
                self._loop_trajs = {}
                self._last_sent_arm = {}
                acp_to_fail.extend(self._drain_acp_actions_locked(reason=reason))
                with self._tracker_lock:
                    for tr in self._trackers.values():
                        tr.reset()
                    if self._tracker is not None:
                        self._tracker.reset()
        for aid, res in acp_to_fail:
            self._fire_acp_async(aid, "failed", res)
        with self._obs_lock:
            if not target_arm:
                self._stream_eef_pose = None
                self._last_stream_eef_seq = self._stream_eef_seq
        return {
            "ok": True,
            "state": "running" if self._running else "idle",
            "stopped" if reason == "stopped" else "interrupted": True,
            **({"arm": target_arm} if target_arm else {}),
        }

    def _stop_motion_action(self, args: dict | None = None) -> dict:
        return self._cancel_arms(args, reason="stopped")

    def _interrupt(self, args: dict | None = None) -> dict:
        return self._cancel_arms(args, reason="interrupted")

    def _config(self, args: dict) -> dict:
        positive_floats = {
            "rate_hz", "pose_rate_hz", "max_pos_step_m", "max_rot_step_rad",
            "max_joint_jump_rad", "anchor_drift_rad", "position_tolerance_m",
            "rotation_tolerance_rad", "damping", "damping_singular",
            "arm_link_radius_m", "body_link_radius_m", "stream_filter_min_cutoff",
        }
        nonneg_floats = {
            "nullspace_gain", "collision_margin_m", "stream_filter_beta",
            "stream_max_extrapolate_s",
        }
        int_keys = {"priority", "max_iterations", "min_ttl_ms"}
        bool_keys = {"self_collision_check"}
        pending: dict = {}
        for k, v in (args or {}).items():
            if k not in _ALL_CONFIG_KEYS or v is None:
                continue
            if k in bool_keys:
                if not isinstance(v, bool):
                    return self._error(f"配置项 {k} 必须为布尔值，收到 {v!r}")
                pending[k] = v
            elif k in int_keys:
                if isinstance(v, bool):
                    return self._error(f"配置项 {k} 不接受布尔值")
                try:
                    fv = float(v)
                    if not math.isfinite(fv) or fv != int(fv):
                        return self._error(f"配置项 {k} 必须为有限整数，收到 {v!r}")
                    iv = int(fv)
                except (TypeError, ValueError, OverflowError):
                    return self._error(f"配置项 {k} 必须为有限整数，收到 {v!r}")
                if k == "max_iterations" and iv <= 0:
                    return self._error(f"配置项 {k} 必须为正整数，收到 {v!r}")
                if k == "min_ttl_ms" and iv < 0:
                    return self._error(f"配置项 {k} 不能为负数，收到 {v!r}")
                pending[k] = iv
            elif k in positive_floats or k in nonneg_floats:
                if isinstance(v, bool):
                    return self._error(f"配置项 {k} 不接受布尔值")
                try:
                    fv = float(v)
                except (TypeError, ValueError, OverflowError):
                    return self._error(f"配置项 {k} 必须为有限数值，收到 {v!r}")
                if not math.isfinite(fv):
                    return self._error(f"配置项 {k} 必须为有限数值，收到 {v!r}")
                if k in positive_floats and fv <= 0.0:
                    return self._error(f"配置项 {k} 必须为正数，收到 {v!r}")
                if k in nonneg_floats and fv < 0.0:
                    return self._error(f"配置项 {k} 不能为负数，收到 {v!r}")
                pending[k] = fv
            elif k in ("topic", "pose_topic"):
                s = str(v).strip()
                if not s.startswith("/"):
                    return self._error(f"配置项 {k} 必须为以 '/' 开头的绝对话题路径，收到 {v!r}")
                pending[k] = s
            else:
                pending[k] = v

        updated = {}
        with self._lock:
            if self._running:
                blocked = sorted(
                    k for k in pending
                    if k in _RESTART_ONLY_CONFIG_KEYS
                )
                if blocked:
                    return self._error(
                        f"卡片运行中不支持热更新以下配置项，请先 stop 后再修改：{blocked}"
                    )
            for k, v in pending.items():
                self._cfg[k] = v
                updated[k] = v
            if "topic" in updated:
                self._topic = str(self._cfg["topic"])
            if "pose_topic" in updated:
                self._pose_topic = str(self._cfg["pose_topic"])
            if "pose_rate_hz" in updated:
                self._pose_rate_hz = float(self._cfg["pose_rate_hz"])
            with self._tracker_lock:
                all_trackers = list(self._trackers.values())
                if self._tracker is not None and self._tracker not in all_trackers:
                    all_trackers.append(self._tracker)
                for tr in all_trackers:
                    tr.configure(
                        max_pos_step=self._cfg["max_pos_step_m"] if "max_pos_step_m" in updated else None,
                        max_rot_step=self._cfg["max_rot_step_rad"] if "max_rot_step_rad" in updated else None,
                        max_joint_jump=self._cfg["max_joint_jump_rad"] if "max_joint_jump_rad" in updated else None,
                        anchor_drift=self._cfg["anchor_drift_rad"] if "anchor_drift_rad" in updated else None,
                    )
        return {"status": "ok", "updated": updated}

    @staticmethod
    def _match_arm_alias(requested: str, available: list[str]) -> str | None:
        """将常见自然别名（left/左臂、right/右臂等）映射到唯一匹配的臂段名。"""
        low = requested.strip().lower()
        left_aliases = {"left", "l", "left_arm", "arm_left", "左", "左臂", "左手"}
        right_aliases = {"right", "r", "right_arm", "arm_right", "右", "右臂", "右手"}
        if low in left_aliases:
            hits = [a for a in available if a.lower().endswith("_l") or "left" in a.lower()]
            return hits[0] if len(hits) == 1 else None
        if low in right_aliases:
            hits = [a for a in available if a.lower().endswith("_r") or "right" in a.lower()]
            return hits[0] if len(hits) == 1 else None
        return None

    def _select_arm(self, args: dict) -> tuple[str, IKSolver | None, dict, str]:
        requested = str((args or {}).get("arm") or "").strip()
        with self._lock:
            if self._solvers:
                arm_name = requested or self._default_arm
                if arm_name not in self._solvers:
                    aliased = self._match_arm_alias(arm_name, list(self._solvers))
                    if aliased is not None:
                        arm_name = aliased
                    else:
                        return "", None, {}, f"未知的臂段 {arm_name!r}（请使用下游 descriptor.groups[].name 声明的标准臂名：{list(self._solvers)}）"
                return arm_name, self._solvers[arm_name], self._arm_slices[arm_name], ""
        try:
            solver = self._build_solver(urdf_xml=(args or {}).get("urdf_xml"))
            return requested or "default", solver, {}, ""
        except (KinematicsError, OSError) as exc:
            return "", None, {}, str(exc)

    def _current_pose_payload(
        self,
        solver: IKSolver,
        *,
        arm_slice: dict | None = None,
        explicit_joints=None,
        extra_joints=None,
        include_workspace: bool = True,
    ) -> dict | None:
        eff_extra = extra_joints
        if explicit_joints is not None:
            arm_q = [float(v) for v in explicit_joints]
            stamp_ms: int | None = None
        else:
            with self._obs_lock:
                state = list(self._joint_state) if self._joint_state is not None else None
                stamp_ms = self._joint_state_ms
                if eff_extra is None and self._full_joint_map:
                    eff_extra = dict(self._full_joint_map)
            if state is None or stamp_ms <= 0:
                return None
            sl = arm_slice if arm_slice is not None else self._arm_slice
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", solver.dof))
            if len(state) < offset + count:
                return None
            arm_q = [float(v) for v in state[offset:offset + count]]
        pose = solver.forward(arm_q, extra_joints=eff_extra)
        if not include_workspace:
            payload = {
                "frame": solver.base_link,
                "tip_link": solver.tip_link,
                "pose": list(pose),
                "joints": arm_q,
                "joint_names": list(solver.joint_names),
            }
            if stamp_ms is not None:
                payload["stamp_ms"] = stamp_ms
            return payload
        workspace = solver.workspace_summary(extra_joints=eff_extra)
        sh = workspace.get("shoulder_origin_m") or [0.0, 0.0, 0.0]
        max_reach = float(workspace.get("max_reach_m") or 0.0)
        dist = math.sqrt(
            (pose[0] - sh[0]) ** 2 + (pose[1] - sh[1]) ** 2 + (pose[2] - sh[2]) ** 2
        )
        reach_ratio = round(dist / max_reach, 3) if max_reach > 1e-6 else 0.0
        joints_deg = {
            name: round(math.degrees(q), 1)
            for name, q in zip(solver.joint_names, arm_q)
        }
        joint_limits_deg = {
            name: [
                round(math.degrees(lo), 1) if math.isfinite(lo) else None,
                round(math.degrees(hi), 1) if math.isfinite(hi) else None,
            ]
            for name, lo, hi in zip(solver.joint_names, solver.lower, solver.upper)
        }
        joint_axes = {
            name: list(ax)
            for name, ax in zip(solver.joint_names, solver.joint_axes)
        }
        payload = {
            "frame": solver.base_link,
            "tip_link": solver.tip_link,
            "pose": list(pose),
            "reach_ratio": reach_ratio,
            "joints": arm_q,
            "joints_deg": joints_deg,
            "joint_names": list(solver.joint_names),
            "joint_axes": joint_axes,
            "joint_limits_deg": joint_limits_deg,
            "workspace": workspace,
        }
        if stamp_ms is not None:
            payload["stamp_ms"] = stamp_ms
        return payload

    def _resolve_tool_envelopes(self, solvers: dict[str, IKSolver], eef_profile=None) -> list[dict]:
        """将配置或画布传来的末端包络转成 SelfCollisionChecker 的胶囊体列表。"""
        out: list[dict] = []
        raw_list = self._cfg.get("tool_envelopes")
        if isinstance(raw_list, list):
            out.extend(item for item in raw_list if isinstance(item, dict))

        tcp_offset = self._cfg.get("tool_tcp_offset")
        radius_m = self._cfg.get("tool_envelope_radius_m")
        arm_profiles = (
            eef_profile.get("arms")
            if isinstance(eef_profile, dict) and isinstance(eef_profile.get("arms"), dict)
            else {}
        )
        default_tcp = tcp_offset if tcp_offset is not None else (
            eef_profile.get("tcp_offset") if isinstance(eef_profile, dict) else None
        )
        default_rad = radius_m if radius_m is not None else (
            eef_profile.get("envelope_radius_m") if isinstance(eef_profile, dict) else None
        )
        for arm_name, solver in solvers.items():
            arm_override = arm_profiles.get(arm_name)
            if not isinstance(arm_override, dict):
                low = arm_name.lower()
                if low.endswith("_l") or "left" in low:
                    arm_override = arm_profiles.get("left") or arm_profiles.get("arm_l")
                elif low.endswith("_r") or "right" in low:
                    arm_override = arm_profiles.get("right") or arm_profiles.get("arm_r")
            arm_tcp = (
                arm_override.get("tcp_offset")
                if isinstance(arm_override, dict) and arm_override.get("tcp_offset") is not None
                else default_tcp
            )
            arm_rad = (
                arm_override.get("envelope_radius_m")
                if isinstance(arm_override, dict) and arm_override.get("envelope_radius_m") is not None
                else default_rad
            )
            if isinstance(arm_tcp, (list, tuple)) and len(arm_tcp) >= 3:
                rad = float(arm_rad) if arm_rad is not None else float(
                    self._cfg.get("arm_link_radius_m", DEFAULT_ARM_LINK_RADIUS_M)
                )
                out.append({
                    "link": solver.tip_link,
                    "tcp_offset": list(arm_tcp[:3]),
                    "radius_m": rad,
                    "label": f"{arm_name}:tool",
                })
        return out

    def _upstream_control_interface(self, solver: IKSolver | None, solvers_copy: dict[str, IKSolver]) -> dict:
        """面向画布上游（如 armnavi / vla）声明本卡片接受的 control/eef 动作空间。"""
        rate_hz = float(self._rate_hz or self._cfg.get("rate_hz") or 30.0)
        desc_rate = (self._descriptor.get("rate") or {}) if isinstance(self._descriptor, dict) else {}
        max_hz = float(desc_rate.get("max_hz") or max(rate_hz, 50.0))
        watchdog_ms = int(desc_rate.get("watchdog_ms") or max(200, int(round(self._ttl_ms or 200))))
        max_obs_age_ms = int(desc_rate.get("max_obs_age_ms") or 300)

        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        max_rot_step = float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP))
        max_lin_vel = max(0.05, max_pos_step * rate_hz)
        max_ang_vel = max(0.1, max_rot_step * rate_hz)

        workspace = solver.workspace_summary() if solver is not None else None
        per_arm_workspaces = {
            name: s.workspace_summary() for name, s in solvers_copy.items()
        } if solvers_copy else {}
        all_bounds = [
            ws.get("reachable_bounds_m")
            for ws in (list(per_arm_workspaces.values()) or ([workspace] if workspace else []))
            if isinstance(ws, dict) and isinstance(ws.get("reachable_bounds_m"), dict)
            and all(k in ws["reachable_bounds_m"] for k in ("x", "y", "z"))
        ]
        if all_bounds:
            pad = 0.25
            lo_xyz = [min(float(b[k][0]) for b in all_bounds) - pad for k in ("x", "y", "z")]
            hi_xyz = [max(float(b[k][1]) for b in all_bounds) + pad for k in ("x", "y", "z")]
        else:
            lo_xyz = [-2.0, -2.0, -2.0]
            hi_xyz = [2.0, 2.0, 2.0]

        base_link = (
            solver.base_link
            if solver is not None
            else str(self._cfg.get("base_link") or (self._descriptor.get("frame") if isinstance(self._descriptor, dict) else "") or "base_link")
        )
        descriptor: dict = {
            "control_interface": "motus.control/1",
            "mode": "eef_pose",
            "dof": 7,
            "joint_names": ["eef_x", "eef_y", "eef_z", "eef_qx", "eef_qy", "eef_qz", "eef_qw"],
            "units": {"length": "m", "rotation": "quat_xyzw", "time": "s"},
            "limits": {
                "lower": lo_xyz + [-1.0, -1.0, -1.0, -1.0],
                "upper": hi_xyz + [1.0, 1.0, 1.0, 1.0],
                "max_velocity": [max_lin_vel] * 3 + [max_ang_vel] * 4,
                "max_delta_per_step": [max_pos_step] * 3 + [max_rot_step] * 4,
            },
            "frame": base_link,
            "rate": {
                "max_hz": max_hz,
                "expected_hz": rate_hz,
                "watchdog_ms": watchdog_ms,
                "max_obs_age_ms": max_obs_age_ms,
            },
            "force_torque": None,
        }
        if solvers_copy:
            descriptor["arms"] = {
                name: {
                    "tip_link": s.tip_link,
                    "base_link": s.base_link,
                    "workspace": per_arm_workspaces.get(name),
                }
                for name, s in solvers_copy.items()
            }
            if solver is not None:
                descriptor["end_effector"] = {"tip_link": solver.tip_link}
        if workspace is not None:
            descriptor["workspace"] = workspace
        return descriptor

    def _info(self) -> dict:
        with self._lock:
            solver = self._solver
            solvers_copy = dict(self._solvers)
            slices_copy = dict(self._arm_slices)
            payload = {
                "state": "starting" if self._starting else ("running" if self._running else "idle"),
                "topic": self._topic,
                "pose_topic": self._pose_topic,
                "topic_out": [
                    {"topic": self._topic, "format": "control/joint"},
                    {"topic": self._pose_topic, "format": "state/eef"},
                ],
                "control_interface": self._upstream_control_interface(solver, solvers_copy),
                "rate_hz": self._rate_hz,
                "ttl_ms": self._ttl_ms,
                "published": self._published,
                "reject_count": self._reject_count,
                "last_reject_reason": self._last_reject_reason,
                "error": self._last_error,
                "queue_remaining": sum(
                    max(0, len(q) - self._queue_indices.get(name, 0))
                    for name, q in self._queues.items()
                ),
                "base_link": solver.base_link if solver else "",
                "tip_link": solver.tip_link if solver else str(self._cfg.get("tip_link") or ""),
                "joint_names": list(solver.joint_names) if solver else [],
                "arms": list(solvers_copy),
            }
        with self._obs_lock:
            up_obs_ms = self._stream_eef_obs_ms
        if up_obs_ms > 0:
            payload["upstream_obs_age_ms"] = max(0, int(time.time() * 1000) - up_obs_ms)
        if solver is not None:
            payload["workspace"] = solver.workspace_summary()
            try:
                cur = self._current_pose_payload(solver, arm_slice=slices_copy.get(self._default_arm))
            except KinematicsError:
                cur = None
            if cur is not None:
                payload["current_pose"] = cur["pose"]
        return payload

    def _get_pose_action(self, args: dict) -> dict:
        arm_name, solver, arm_slice, err = self._select_arm(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        explicit_joints = args.get("joints")
        at_stamp_ms = args.get("at_stamp_ms")
        if explicit_joints is None and at_stamp_ms is not None:
            try:
                query_ms = int(at_stamp_ms)
            except (TypeError, ValueError):
                return self._error("at_stamp_ms 必须为毫秒整数时间戳")
            interp_full, interp_err = self._interpolate_joint_state(query_ms)
            if interp_full is None:
                return self._error(interp_err)
            sl = arm_slice if arm_slice is not None else self._arm_slice
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", solver.dof))
            if len(interp_full) < offset + count:
                return self._error("历史关节快照维度不足，无法按 at_stamp_ms 插值")
            explicit_joints = interp_full[offset:offset + count]
        try:
            data = self._current_pose_payload(
                solver,
                arm_slice=arm_slice,
                explicit_joints=explicit_joints,
                extra_joints=args.get("extra_joints"),
            )
            if data is not None and at_stamp_ms is not None and args.get("joints") is None:
                data["stamp_ms"] = int(at_stamp_ms)
                data["interpolated"] = True
        except KinematicsError as exc:
            return self._error(str(exc))
        if data is None:
            return self._error("尚未收到实时关节状态（state/joint），且未传入 joints 参数")
        result = {"ok": True, "arm": arm_name, **data}
        # 多臂且未指定 arm 时，顺带返回全部臂的当前末端位姿
        if not args.get("arm") and len(self._solvers) > 1 and args.get("joints") is None:
            arms_data = {}
            for name, s in self._solvers.items():
                try:
                    p = self._current_pose_payload(s, arm_slice=self._arm_slices.get(name), extra_joints=args.get("extra_joints"))
                except KinematicsError:
                    p = None
                if p is not None:
                    arms_data[name] = p
            if arms_data:
                result["arms"] = arms_data
        # 附带全机关键部位实时 3D 坐标（头/肩/肘/末端/底盘），帮助 Agent 理解身体空间布局
        if self._collision_checker is not None:
            jmap = self._build_joint_map(
                arm_name, data["joints"], solver=solver, extra_joints=args.get("extra_joints")
            )
            arm_chains = {
                name: (*s.joint_names, s.tip_link)
                for name, s in self._solvers.items()
            }
            landmarks = self._collision_checker.body_landmarks(
                jmap, base_link=solver.base_link, arm_chains=arm_chains
            )
            if landmarks:
                result["body_landmarks_m"] = landmarks
        return result

    # ── 求解与执行动作 ───────────────────────────────────────────────────────

    def _current_arm_seed(
        self,
        solver: IKSolver,
        explicit_seed=None,
        arm_slice: dict | None = None,
        arm_name: str | None = None,
    ) -> tuple[tuple[float, ...] | None, str]:
        if explicit_seed is not None:
            if not isinstance(explicit_seed, (list, tuple)) or len(explicit_seed) != solver.dof:
                return None, f"seed 长度必须为 {solver.dof}"
            return tuple(float(v) for v in explicit_seed), ""
        # 若该臂正在下发轨迹，优先以当前正在发出的指令帧作起点，防止中途覆写时回拉跳变
        if arm_name:
            with self._lock:
                active_traj = self._queues.get(arm_name)
                active_idx = self._queue_indices.get(arm_name, 0)
                if active_traj:
                    frame = active_traj[min(max(0, active_idx - 1), len(active_traj) - 1)]
                    if len(frame) == solver.dof:
                        return tuple(float(v) for v in frame), ""
        with self._obs_lock:
            state = list(self._joint_state) if self._joint_state is not None else None
        measured_arm: tuple[float, ...] | None = None
        if state is not None:
            sl = arm_slice if arm_slice is not None else self._arm_slice
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", solver.dof))
            if len(state) >= offset + count:
                measured_arm = tuple(float(v) for v in state[offset:offset + count])
        # 若刚播完上一段轨迹（< 0.5s，下游 watchdog 未过期）且实测滞后在 anchor_drift 内，
        # 无缝衔接上次末帧，避免首帧与下游 ControlSink 产生超步长跳变
        if arm_name:
            with self._lock:
                last_item = self._last_sent_arm.get(arm_name)
            if last_item is not None:
                last_frame, last_mono = last_item
                anchor_drift = float(self._cfg.get("anchor_drift_rad", DEFAULT_ANCHOR_DRIFT))
                if (
                    len(last_frame) == solver.dof
                    and (time.monotonic() - last_mono) < 0.5
                    and (
                        measured_arm is None
                        or max(abs(a - b) for a, b in zip(last_frame, measured_arm)) <= anchor_drift
                    )
                ):
                    return last_frame, ""
        if measured_arm is not None:
            return measured_arm, ""
        return tuple(
            0.0 if (not math.isfinite(lo) or not math.isfinite(hi)) else 0.5 * (lo + hi)
            for lo, hi in zip(solver.lower, solver.upper)
        ), ""

    # ── ACP 非阻塞完成态回调 ─────────────────────────────────────────────────

    def _fail_acp_for_arms_locked(self, arm_names: list[str], *, reason: str) -> list[tuple[str, dict]]:
        """在持 self._lock 下移除受影响的活跃 ACP action，返回需在锁外上报的 (action_id, result)。"""
        affected_ids: list[str] = []
        for arm_name in arm_names:
            aid = self._arm_action_id.pop(arm_name, "")
            if aid and aid not in affected_ids:
                affected_ids.append(aid)
        to_notify: list[tuple[str, dict]] = []
        for aid in affected_ids:
            entry = self._acp_actions.pop(aid, None)
            if entry is None:
                continue
            for a in entry["arms"]:
                if self._arm_action_id.get(a) == aid:
                    self._arm_action_id.pop(a, None)
            to_notify.append((aid, {"status": reason, "reason": reason, "arms": sorted(entry["arms"])}))
        return to_notify

    def _drain_acp_actions_locked(self, *, reason: str) -> list[tuple[str, dict]]:
        """在持 self._lock 下清空全部活跃 ACP action，返回需在锁外上报的列表。"""
        to_notify = [
            (aid, {"status": reason, "reason": reason, "arms": sorted(entry["arms"])})
            for aid, entry in self._acp_actions.items()
        ]
        self._acp_actions.clear()
        self._arm_action_id.clear()
        return to_notify

    def _complete_acp_for_arms_locked(self, finished_arms: list[str]) -> list[tuple[str, dict]]:
        """在持 self._lock 下标记已播完的臂，全部臂完成时返回需上报的 (action_id, result)。"""
        to_notify: list[tuple[str, dict]] = []
        for arm_name in finished_arms:
            aid = self._arm_action_id.pop(arm_name, "")
            if not aid:
                continue
            entry = self._acp_actions.get(aid)
            if entry is None:
                continue
            entry["remaining"].discard(arm_name)
            if not entry["remaining"]:
                self._acp_actions.pop(aid, None)
                to_notify.append((aid, {"status": "completed", "reason": "completed", "arms": sorted(entry["arms"])}))
        return to_notify

    def _fire_acp_async(self, action_id: str, status: str, result: dict) -> None:
        if not action_id:
            return
        threading.Thread(
            target=self._post_acp,
            args=(action_id, status, result),
            daemon=True,
            name="ik_acp",
        ).start()

    def _post_acp(self, action_id: str, status: str, result: dict) -> None:
        """向 Agent Core 上报 ACP 完成态（在独立守护线程执行，绝不阻塞控制定时线程）。"""
        post_acp(action_id, self.PREFIX, status, result)

    def _enqueue(
        self,
        arm_name: str,
        trajectory: tuple[tuple[float, ...], ...],
        *,
        loop_trajectory: tuple[tuple[float, ...], ...] | None = None,
    ) -> dict:
        """入队一条机械臂轨迹并立即返回 ACP action_id（repeat=-1 无限循环时返回 looping 不阻塞 barrier）。"""
        return self._enqueue_multi(
            {arm_name: trajectory},
            loop_trajectories=({arm_name: loop_trajectory} if loop_trajectory else None),
        )

    def _enqueue_multi(
        self,
        arm_trajectories: dict[str, tuple[tuple[float, ...], ...]],
        *,
        loop_trajectories: dict[str, tuple[tuple[float, ...], ...]] | None = None,
    ) -> dict:
        """原子化同时入队单臂或多臂轨迹；有限轨迹注册非阻塞 ACP action_id，无限循环返回 looping。"""
        is_loop = bool(loop_trajectories)
        non_empty = {arm: traj for arm, traj in arm_trajectories.items() if traj}
        action_id = ""
        preempted_acp: list[tuple[str, dict]] = []
        with self._lock:
            preempted_acp = self._fail_acp_for_arms_locked(list(arm_trajectories), reason="preempted")
            if non_empty and not is_loop:
                action_id = f"ik_{uuid.uuid4().hex[:12]}"
                self._acp_actions[action_id] = {
                    "arms": set(non_empty),
                    "remaining": set(non_empty),
                }
            for arm_name, trajectory in arm_trajectories.items():
                self._loop_trajs.pop(arm_name, None)
                if is_loop and loop_trajectories and arm_name in loop_trajectories and loop_trajectories[arm_name]:
                    self._loop_trajs[arm_name] = tuple(loop_trajectories[arm_name])
                    initial = list(trajectory) if trajectory else list(loop_trajectories[arm_name])
                    self._queues[arm_name] = initial
                    self._queue_indices[arm_name] = 0
                else:
                    self._queues[arm_name] = list(trajectory)
                    self._queue_indices[arm_name] = 0
                    if action_id and arm_name in non_empty:
                        self._arm_action_id[arm_name] = action_id

        for aid, res in preempted_acp:
            self._fire_acp_async(aid, "failed", res)

        if is_loop:
            return {"looping": True, "status": "looping"}
        if action_id:
            return {"action_id": action_id, "status": "running"}
        return {}

    def _check_multi_trajectory_collision(
        self,
        arm_plans: dict[str, tuple[IKSolver, tuple[tuple[float, ...], ...]]],
        *,
        extra_joints: dict[str, float] | None = None,
    ) -> tuple[bool, float, str]:
        """按时间步联合检查多臂同步轨迹的自碰撞（含双臂互碰与臂-躯干碰撞）。"""
        if self._collision_checker is None or not arm_plans:
            return True, math.inf, ""
        max_len = max((len(traj) for _, traj in arm_plans.values()), default=0)
        if max_len == 0:
            return True, math.inf, ""

        base_jmap: dict[str, float] = {}
        all_names = list(self._descriptor.get("joint_names") or [])
        with self._obs_lock:
            if self._full_joint_map:
                base_jmap.update(self._full_joint_map)
            state = list(self._joint_state) if self._joint_state is not None else None
        if state is not None and len(state) >= len(all_names):
            for n, v in zip(all_names, state):
                base_jmap[n] = float(v)
        if isinstance(extra_joints, dict):
            for n, v in extra_joints.items():
                base_jmap[str(n)] = float(v)

        # 逐帧检查同步多臂全轨迹，不抽帧跳过（防止瞬时双臂互碰漏检）
        def _iter_jmaps():
            for idx in range(max_len):
                jmap = dict(base_jmap)
                for _, (solver, traj) in arm_plans.items():
                    if not traj:
                        continue
                    q = traj[min(idx, len(traj) - 1)]
                    for n, v in zip(solver.joint_names, q):
                        jmap[n] = float(v)
                yield idx, jmap

        active_joints = tuple(jn for s, _ in arm_plans.values() for jn in s.joint_names)
        return self._evaluate_collision_stream(_iter_jmaps(), prefix="同步双臂轨迹", active_joints=active_joints)

    def _evaluate_collision_stream(
        self,
        step_jmaps,
        *,
        prefix: str = "",
        active_joints: tuple[str, ...] | None = None,
    ) -> tuple[bool, float, str]:
        """逐帧执行自碰撞检测：若起点已在安全余量内，允许不加深穿透且终点完全脱离余量（end_clear >= 0）的脱困轨迹。"""
        checker = self._collision_checker
        if checker is None:
            return True, math.inf, ""
        use_active = active_joints is not None and isinstance(checker, SelfCollisionChecker)
        min_clear = math.inf
        start_clear: float | None = None
        escaped = False
        end_clear = math.inf
        # 几何余量下界自适应跳过（FCL/OMPL 标准 swept-volume 保守上界）：
        # 当余量 < 0.06m 时严格逐帧检测；在开阔空间（余量 >= 0.06m）时，只要距上次检测帧的
        # 关节累计变化量满足 cum_dq * 0.8 < (last_clear - 0.04)，物理上不可能跌破安全余量，
        # 从而将 50 Hz 长轨迹预检耗时降低 3~5 倍且零漏检（首帧与末帧必检）。
        items = list(step_jmaps)
        last_idx = len(items) - 1
        last_checked_jmap: dict[str, float] | None = None
        last_checked_clear = 0.0
        for pos_i, (step_idx, jmap) in enumerate(items):
            if (
                0 < pos_i < last_idx
                and last_checked_jmap is not None
                and last_checked_clear >= 0.06
            ):
                if active_joints:
                    cum_dq = sum(abs(jmap.get(jn, 0.0) - last_checked_jmap.get(jn, 0.0)) for jn in active_joints)
                else:
                    cum_dq = sum(abs(jmap.get(jn, 0.0) - last_checked_jmap.get(jn, 0.0)) for jn in jmap)
                if cum_dq * 0.8 < (last_checked_clear - 0.04):
                    continue
            res = checker.check(jmap, active_joints=active_joints) if use_active else checker.check(jmap)
            last_checked_jmap = jmap
            last_checked_clear = res.min_clearance_m
            c = res.min_clearance_m
            if c < min_clear:
                min_clear = c
            end_clear = c
            if pos_i == 0:
                start_clear = c
                if not res.colliding:
                    escaped = True
                continue
            if not res.colliding:
                escaped = True
                continue
            # 起点已在安全余量内（如重力下垂/转头轻擦）：允许非加深穿透的脱困过程，但禁止继续顶入或脱离后再撞
            if start_clear is not None and start_clear < 0.0 and not escaped and c >= start_clear:
                continue
            return False, c, f"{prefix}第 {step_idx} 步{res.reason}"
        if start_clear is not None and start_clear < 0.0 and end_clear < 0.0:
            return False, end_clear, f"{prefix}轨迹未能脱离初始自碰撞余量（终点余量 {end_clear * 1000:.1f} mm）"
        return True, min_clear, ""

    @staticmethod
    def _parse_speed_scale(raw_scale) -> tuple[float, str]:
        if raw_scale is None:
            return 1.0, ""
        if isinstance(raw_scale, bool):
            return 1.0, "speed_scale 必须为 (0.1, 1.0] 范围内的数值"
        try:
            s = float(raw_scale)
        except (TypeError, ValueError):
            return 1.0, f"speed_scale 必须为有限数值，收到 {raw_scale!r}"
        if not math.isfinite(s) or s < 0.1 or s > 1.0:
            return 1.0, f"speed_scale 必须在 [0.1, 1.0] 范围内（仅允许减速不超限速），收到 {raw_scale!r}"
        return s, ""

    def _scaled_velocity(self, arm_slice: dict, dof: int, speed_scale: float) -> list[float]:
        base = arm_slice.get("max_velocity") or [1.0] * dof
        max_delta = arm_slice.get("max_delta")
        if isinstance(max_delta, list) and len(max_delta) == dof and self._rate_hz > 0:
            # 规划速度不超过下游单帧步长上限（max_delta * rate_hz），避免正常运动触发下游硬限幅
            base = [min(float(v), float(d) * self._rate_hz) for v, d in zip(base, max_delta)]
        return [float(v) * speed_scale for v in base]

    def _current_arm_velocity(self, arm_name: str | None, dof: int) -> tuple[float, ...] | None:
        """若该臂正处于轨迹运动中途，估算当前指令关节速度（rad/s）用于非零初速 C² 在线改道。"""
        if not arm_name:
            return None
        with self._lock:
            active_traj = self._queues.get(arm_name)
            active_idx = self._queue_indices.get(arm_name, 0)
            if not active_traj or active_idx < 2:
                return None
            i1 = min(active_idx - 1, len(active_traj) - 1)
            i0 = max(0, i1 - 1)
            if i1 == i0 or len(active_traj[i1]) != dof or len(active_traj[i0]) != dof:
                return None
            f0, f1 = active_traj[i0], active_traj[i1]
        return tuple((float(b) - float(a)) * self._rate_hz for a, b in zip(f0, f1))

    def _plan_move_to(
        self,
        arm_name: str,
        solver: IKSolver,
        arm_slice: dict,
        pose,
        seed,
        *,
        mode: str = "auto",
        extra=None,
        elbow_pose=None,
        check_single_collision: bool = True,
        speed_scale: float = 1.0,
    ):
        """统一规划 move_to（支持 linear=MoveL、joint=MoveJ、auto=优先 MoveL 自动回退 MoveJ）。"""
        mode_key = str(mode or "auto").strip().lower()
        if mode_key not in ("auto", "linear", "joint"):
            return None, mode_key, f"mode 仅支持 auto / linear / joint，收到 {mode!r}"

        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        max_rot_step = float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP))
        max_joint_jump = float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP))
        max_vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
        col_checker = self._collision_checker
        col_jmap = (
            self._build_joint_map(arm_name, seed, solver=solver, extra_joints=extra)
            if col_checker is not None
            else None
        )
        init_vel = self._current_arm_velocity(arm_name, solver.dof)

        def _validate_plan(seq):
            if not seq.ok:
                return None, seq.reason
            if check_single_collision:
                col_ok, _, col_reason = self._check_trajectory_collision(
                    arm_name, seq.trajectory, solver=solver, extra_joints=extra
                )
                if not col_ok:
                    return None, col_reason
            return seq, ""

        def _try_linear():
            return _validate_plan(solve_point_path(
                solver, pose, seed,
                max_pos_step=max_pos_step,
                max_rot_step=max_rot_step,
                max_joint_jump=max_joint_jump,
                rate_hz=self._rate_hz,
                max_velocity=max_vel,
                extra_joints=extra,
                elbow_pose=elbow_pose,
                collision_checker=col_checker,
                collision_joint_map=col_jmap,
                initial_velocity=init_vel,
            ))

        def _try_joint():
            return _validate_plan(solve_joint_space_point(
                solver, pose, seed,
                rate_hz=self._rate_hz,
                max_velocity=max_vel,
                extra_joints=extra,
                elbow_pose=elbow_pose,
                collision_checker=col_checker,
                collision_joint_map=col_jmap,
                initial_velocity=init_vel,
            ))

        if mode_key == "linear":
            seq, err = _try_linear()
            return seq, "linear", err
        if mode_key == "joint":
            seq, err = _try_joint()
            return seq, "joint", err

        # auto: 大跨度到位（> MOVEJ_AUTO_DIST_M，如从垂臂抬到胸前/高举）优先自然快速的 MoveJ，
        # 中短距离优先精确直线 MoveL，遇奇异或自碰自动互为回退。
        dist_m = 0.0
        if isinstance(pose, (list, tuple)) and len(pose) >= 3:
            try:
                cur_xyz = solver.forward(seed, extra_joints=extra)[:3]
                dist_m = math.sqrt(
                    (float(pose[0]) - cur_xyz[0]) ** 2
                    + (float(pose[1]) - cur_xyz[1]) ** 2
                    + (float(pose[2]) - cur_xyz[2]) ** 2
                )
            except (KinematicsError, TypeError, ValueError):
                dist_m = 0.0

        if dist_m > MOVEJ_AUTO_DIST_M:
            seq_j, jnt_err = _try_joint()
            if seq_j is not None:
                return seq_j, "joint", ""
            seq, lin_err = _try_linear()
            if seq is not None:
                return seq, "linear", ""
            return None, "auto", f"{jnt_err}（自动回退 MoveL 亦失败：{lin_err}）"

        seq, lin_err = _try_linear()
        if seq is not None:
            return seq, "linear", ""
        seq_j, jnt_err = _try_joint()
        if seq_j is not None:
            return seq_j, "joint", ""
        return None, "auto", f"{lin_err}（自动回退 MoveJ 亦失败：{jnt_err}）"

    def _build_arc_waypoints(
        self,
        solver: IKSolver,
        seed,
        spec: dict,
        *,
        extra=None,
    ) -> tuple[list[tuple[float, float, float]] | None, str]:
        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        try:
            if spec.get("center") is not None and spec.get("radius") is not None:
                pts = generate_circle_waypoints(
                    spec["center"],
                    spec["radius"],
                    plane=str(spec.get("plane") or "yz"),
                    angle_deg=float(spec.get("angle_deg", 360.0)),
                    start_angle_deg=float(spec.get("start_angle_deg", 0.0)),
                    max_arc_step=max_pos_step,
                )
                return pts, ""
            via = spec.get("via")
            target = spec.get("target") if spec.get("target") is not None else spec.get("pose")
            if via is not None and target is not None:
                start_xyz = solver.forward(seed, extra_joints=extra)[:3]
                pts = generate_three_point_arc_waypoints(
                    start_xyz, via, target, max_arc_step=max_pos_step
                )
                return pts, ""
        except (KinematicsError, TypeError, ValueError) as exc:
            return None, str(exc)
        return None, "move_arc 需要提供 (center + radius) 画圆/圆弧，或 (via + target) 三点定弧"

    def _sync_arm_trajectories(
        self,
        arm_plans: dict[str, tuple[IKSolver, dict, tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]],
        *,
        speed_scale: float = 1.0,
    ) -> dict[str, tuple[tuple[float, ...], ...]]:
        """将多臂轨迹按最长一臂的时长对齐，使各臂同起同落（保持各自速度上限与拐角平滑）。"""
        max_len = max((len(traj) for _, _, _, traj in arm_plans.values()), default=0)
        if max_len <= 1 or len(arm_plans) <= 1:
            return {name: traj for name, (_, _, _, traj) in arm_plans.items()}
        target_duration_s = (max_len - 1) / max(1.0, self._rate_hz)
        synced: dict[str, tuple[tuple[float, ...], ...]] = {}
        for name, (solver, arm_slice, waypoints, traj) in arm_plans.items():
            if len(traj) < max_len and len(waypoints) >= 2:
                vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
                new_traj = resample_joint_trajectory(
                    list(waypoints),
                    rate_hz=self._rate_hz,
                    max_velocity=vel,
                    min_duration_s=target_duration_s,
                    smooth_passes=DEFAULT_SMOOTH_PASSES if len(waypoints) > 2 else 0,
                    initial_velocity=self._current_arm_velocity(name, solver.dof),
                    lower_limits=solver.lower,
                    upper_limits=solver.upper,
                )
                synced[name] = tuple(new_traj)
            else:
                synced[name] = traj
        return synced

    def _execute_multi_arm_action(
        self,
        arms_spec: dict,
        *,
        is_sequence: bool,
        args: dict,
        is_arc: bool = False,
    ) -> dict:
        if not arms_spec:
            return self._error("arms 参数不能为空字典")
        if not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划多臂运动")
        speed_scale, scale_err = self._parse_speed_scale(args.get("speed_scale"))
        if scale_err:
            return self._error(scale_err)
        repeat, rep_err = self._parse_repeat(args.get("repeat")) if is_sequence else (1, "")
        if rep_err:
            return self._error(rep_err)
        ping_pong = bool(args.get("ping_pong", False)) if is_sequence else False

        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        max_rot_step = float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP))
        max_joint_jump = float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP))
        extra = args.get("extra_joints")
        connect_from_current = bool(args.get("connect_from_current", True))
        mode = str(args.get("mode") or "auto")
        sync_duration = bool(args.get("sync_duration", True))

        planned_raw: dict[str, tuple[IKSolver, dict, tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]] = {}
        loop_raw: dict[str, tuple[IKSolver, dict, tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]] = {}
        arm_summaries: dict[str, dict] = {}

        for raw_arm, target_spec in arms_spec.items():
            arm_name, solver, arm_slice, err = self._select_arm({"arm": raw_arm})
            if err or solver is None:
                return self._error(f"arms[{raw_arm!r}] 无效：{err or '求解器未初始化'}")
            if arm_name in planned_raw:
                return self._error(f"arms 中重复指定了机械臂 {arm_name!r}")
            seed, seed_err = self._current_arm_seed(solver, None, arm_slice, arm_name=arm_name)
            if seed_err or seed is None:
                return self._error(f"{arm_name} seed 无效：{seed_err}")
            scaled_vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
            col_checker = self._collision_checker
            col_jmap = (
                self._build_joint_map(arm_name, seed, solver=solver, extra_joints=extra)
                if col_checker is not None
                else None
            )
            init_vel = self._current_arm_velocity(arm_name, solver.dof)

            used_mode = "linear"
            is_poses_dict = (
                is_sequence
                and isinstance(target_spec, dict)
                and isinstance(target_spec.get("poses"), list)
                and bool(target_spec.get("poses"))
            )
            if (is_arc or (is_sequence and isinstance(target_spec, dict))) and not is_poses_dict:
                # 支持 move_arc.arms 以及 execute_sequence.arms 混合传参（某臂传圆弧字典、另臂传折线列表或 {"poses": [...]}）
                if not isinstance(target_spec, dict):
                    return self._error(f"arms[{raw_arm!r}] 必须为圆弧参数字典（center+radius 或 via+target）")
                arc_spec = dict(target_spec)
                if repeat > 1 and not ping_pong and "center" in arc_spec:
                    arc_spec["angle_deg"] = float(arc_spec.get("angle_deg", 360.0)) * repeat
                arc_pts, arc_err = self._build_arc_waypoints(solver, seed, arc_spec, extra=extra)
                if arc_err or not arc_pts:
                    return self._error(f"{arm_name} 圆弧参数无效：{arc_err}")
                if repeat == -1:
                    cycle_pts = self._expand_sequence_poses(arc_pts, repeat=-1, ping_pong=ping_pong)
                    seq, loop_seq = self._plan_loop_sequence(
                        solver, cycle_pts, seed,
                        max_pos_step=max_pos_step, max_rot_step=max_rot_step,
                        max_joint_jump=max_joint_jump, max_velocity=scaled_vel,
                        extra=extra, col_checker=col_checker, col_jmap=col_jmap, init_vel=init_vel,
                    )
                    if not loop_seq.ok:
                        return {"ok": False, "arm": arm_name, "error": f"{arm_name} 循环周期规划失败：{loop_seq.reason}"}
                    loop_raw[arm_name] = (solver, arm_slice, loop_seq.waypoints, loop_seq.trajectory)
                else:
                    expanded_pts = (
                        self._expand_sequence_poses(arc_pts, repeat=repeat, ping_pong=ping_pong)
                        if (ping_pong or (repeat > 1 and "center" not in arc_spec))
                        else arc_pts
                    )
                    seq = solve_sequence(
                        solver,
                        expanded_pts,
                        seed,
                        max_pos_step=max_pos_step,
                        max_rot_step=max_rot_step,
                        max_joint_jump=max_joint_jump,
                        rate_hz=self._rate_hz,
                        max_velocity=scaled_vel,
                        extra_joints=extra,
                        connect_from_current=True,
                        collision_checker=col_checker,
                        collision_joint_map=col_jmap,
                        initial_velocity=init_vel,
                    )
                used_mode = "arc"
            elif is_sequence:
                seq_poses = target_spec["poses"] if is_poses_dict else target_spec
                if isinstance(seq_poses, list) and seq_poses:
                    if repeat == -1:
                        cycle_pts = self._expand_sequence_poses(seq_poses, repeat=-1, ping_pong=ping_pong)
                        seq, loop_seq = self._plan_loop_sequence(
                            solver, cycle_pts, seed,
                            max_pos_step=max_pos_step, max_rot_step=max_rot_step,
                            max_joint_jump=max_joint_jump, max_velocity=scaled_vel,
                            extra=extra, col_checker=col_checker, col_jmap=col_jmap, init_vel=init_vel,
                        )
                        if not loop_seq.ok:
                            return {"ok": False, "arm": arm_name, "error": f"{arm_name} 循环周期规划失败：{loop_seq.reason}"}
                        loop_raw[arm_name] = (solver, arm_slice, loop_seq.waypoints, loop_seq.trajectory)
                    else:
                        expanded_pts = self._expand_sequence_poses(seq_poses, repeat=repeat, ping_pong=ping_pong)
                        seq = solve_sequence(
                            solver,
                            expanded_pts,
                            seed,
                            max_pos_step=max_pos_step,
                            max_rot_step=max_rot_step,
                            max_joint_jump=max_joint_jump,
                            rate_hz=self._rate_hz,
                            max_velocity=scaled_vel,
                            extra_joints=extra,
                            connect_from_current=connect_from_current,
                            collision_checker=col_checker,
                            collision_joint_map=col_jmap,
                            initial_velocity=init_vel,
                        )
                else:
                    return self._error(f"arms[{raw_arm!r}] 必须为非空位姿列表或圆弧参数字典")
            else:
                if isinstance(target_spec, dict):
                    arm_pose = target_spec.get("pose")
                    if arm_pose is None:
                        return self._error(f"arms[{raw_arm!r}] 字典缺少必填字段 pose")
                    arm_elbow = target_spec.get("elbow_pose")
                    arm_mode = str(target_spec.get("mode") or mode)
                else:
                    arm_pose = target_spec
                    arm_elbow = None
                    arm_mode = mode
                seq, used_mode, plan_err = self._plan_move_to(
                    arm_name, solver, arm_slice, arm_pose, seed,
                    mode=arm_mode, extra=extra, elbow_pose=arm_elbow,
                    check_single_collision=True, speed_scale=speed_scale,
                )
                if seq is None:
                    return {"ok": False, "arm": arm_name, "error": f"{arm_name} 规划失败：{plan_err}"}

            if not seq.ok:
                return {
                    "ok": False,
                    "arm": arm_name,
                    "error": f"{arm_name} 规划失败：{seq.reason}",
                    "failed_index": seq.failed_index,
                    "max_position_error_m": seq.max_position_error_m,
                    "max_rotation_error_rad": seq.max_rotation_error_rad,
                    "max_joint_step_rad": seq.max_joint_step_rad,
                }
            planned_raw[arm_name] = (solver, arm_slice, seq.waypoints, seq.trajectory)
            end_xyz = [
                round(float(v), 4)
                for v in solver.forward(seq.trajectory[-1], extra_joints=extra)[:3]
            ] if seq.trajectory else []
            arm_summaries[arm_name] = {
                "motion_mode": used_mode,
                "end_pose": end_xyz,
                "steps": len(seq.trajectory),
                "duration_s": round(len(seq.trajectory) / self._rate_hz, 3),
                "max_position_error_m": seq.max_position_error_m,
                "max_rotation_error_rad": seq.max_rotation_error_rad,
                "max_joint_step_rad": seq.max_joint_step_rad,
            }

        if sync_duration and len(planned_raw) > 1:
            synced_trajs = self._sync_arm_trajectories(planned_raw, speed_scale=speed_scale)
        else:
            synced_trajs = {name: traj for name, (_, _, _, traj) in planned_raw.items()}

        synced_loops: dict[str, tuple[tuple[float, ...], ...]] | None = None
        if loop_raw:
            if sync_duration and len(loop_raw) > 1:
                synced_loops = self._sync_arm_trajectories(loop_raw, speed_scale=speed_scale)
            else:
                synced_loops = {name: traj for name, (_, _, _, traj) in loop_raw.items()}

        planned: dict[str, tuple[IKSolver, tuple[tuple[float, ...], ...]]] = {}
        for name, (solver, _, _, _) in planned_raw.items():
            traj = synced_trajs[name]
            planned[name] = (solver, traj)
            arm_summaries[name]["steps"] = len(traj)
            arm_summaries[name]["duration_s"] = round(len(traj) / self._rate_hz, 3)

        col_ok, min_clear, col_reason = self._check_multi_trajectory_collision(
            planned, extra_joints=extra
        )
        if not col_ok:
            return {
                "ok": False,
                "arms": list(planned),
                "self_collision": True,
                "error": col_reason,
                "min_clearance_m": round(min_clear, 4),
            }
        if synced_loops:
            loop_planned = {name: (loop_raw[name][0], traj) for name, traj in synced_loops.items()}
            l_ok, l_clear, l_reason = self._check_multi_trajectory_collision(
                loop_planned, extra_joints=extra
            )
            if not l_ok:
                return {
                    "ok": False,
                    "arms": list(loop_planned),
                    "self_collision": True,
                    "error": f"循环周期段{l_reason}",
                    "min_clearance_m": round(l_clear, 4),
                }

        wait_meta = self._enqueue_multi(
            {name: traj for name, (_, traj) in planned.items()},
            loop_trajectories=synced_loops,
        )
        max_steps = max((s["steps"] for s in arm_summaries.values()), default=0)
        return {
            "ok": True,
            "arms": arm_summaries,
            "sync_duration": sync_duration,
            "accepted": True,
            "self_collision": False,
            **wait_meta,
            "steps": max_steps,
            "duration_s": round(max_steps / self._rate_hz, 3),
        }

    def _has_live_joint_state(self) -> bool:
        with self._obs_lock:
            return self._joint_state is not None

    def _build_joint_map(
        self,
        arm_name: str,
        arm_joints,
        *,
        solver: IKSolver,
        extra_joints: dict[str, float] | None = None,
        other_arm_targets: dict[str, tuple[tuple[str, ...], tuple[float, ...]]] | None = None,
        descriptor_joint_names: list[str] | None = None,
    ) -> dict[str, float]:
        """组装全机关节角字典用于自碰撞检测（包含其它臂的实时/在途状态）。"""
        jmap: dict[str, float] = {}
        all_names = (
            list(descriptor_joint_names)
            if descriptor_joint_names is not None
            else list(self._descriptor.get("joint_names") or [])
        )
        with self._obs_lock:
            if self._full_joint_map:
                jmap.update(self._full_joint_map)
            state = list(self._joint_state) if self._joint_state is not None else None
        if state is not None and len(state) >= len(all_names):
            for n, v in zip(all_names, state):
                jmap[n] = float(v)
        # 若另一只手正在执行队列轨迹，同步考虑其在途目标位置
        if other_arm_targets is not None:
            for other_arm, (jnames, target_q) in other_arm_targets.items():
                if other_arm == arm_name:
                    continue
                for n, v in zip(jnames, target_q):
                    jmap[n] = float(v)
        else:
            with self._lock:
                for other_arm, traj in self._queues.items():
                    if other_arm == arm_name or not traj:
                        continue
                    other_solver = self._solvers.get(other_arm)
                    if other_solver is not None:
                        for n, v in zip(other_solver.joint_names, traj[-1]):
                            jmap[n] = float(v)
        if isinstance(extra_joints, dict):
            for n, v in extra_joints.items():
                try:
                    fv = float(v) if not isinstance(v, bool) else float("nan")
                except (TypeError, ValueError, OverflowError):
                    fv = float("nan")
                jmap[str(n)] = fv
        for n, v in zip(solver.joint_names, arm_joints):
            jmap[n] = float(v)
        return jmap

    def _check_trajectory_collision(
        self,
        arm_name: str,
        trajectory,
        *,
        solver: IKSolver,
        extra_joints: dict[str, float] | None = None,
    ) -> tuple[bool, float, str]:
        """对整条关节轨迹逐帧做自碰撞检测；若对侧臂正在执行轨迹，按时间对齐联合逐帧预检。"""
        if self._collision_checker is None or not trajectory:
            return True, math.inf, ""
        # 收集其他正在执行中的机械臂剩余轨迹，按时间步对齐联合预检，避免错峰跨臂碰撞漏检
        other_active: dict[str, tuple[IKSolver, tuple[tuple[float, ...], ...]]] = {}
        with self._lock:
            for other_name, q_traj in self._queues.items():
                if other_name == arm_name or not q_traj:
                    continue
                other_solver = self._solvers.get(other_name)
                if other_solver is None:
                    continue
                idx = self._queue_indices.get(other_name, 0)
                rem = tuple(q_traj[idx:]) if idx < len(q_traj) else (q_traj[-1],)
                other_active[other_name] = (other_solver, rem)
        if other_active:
            arm_plans = {arm_name: (solver, tuple(trajectory)), **other_active}
            return self._check_multi_trajectory_collision(arm_plans, extra_joints=extra_joints)
        step_jmaps = (
            (step_idx, self._build_joint_map(arm_name, q, solver=solver, extra_joints=extra_joints))
            for step_idx, q in enumerate(trajectory)
        )
        return self._evaluate_collision_stream(step_jmaps, active_joints=solver.joint_names)

    def _move_to_action(self, args: dict) -> dict:
        if not self._running or not self._solvers:
            return self._error("IK 卡片尚未启动，无法执行 move_to")
        if isinstance(args.get("arms"), dict):
            return self._execute_multi_arm_action(args["arms"], is_sequence=False, args=args)
        arm_name, solver, arm_slice, err = self._select_arm(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        pose = args.get("pose")
        if pose is None:
            return self._error("缺少必填参数 pose")
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（sensor/skeleton），拒绝盲目规划 move_to")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"), arm_slice, arm_name=arm_name)
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")
        speed_scale, scale_err = self._parse_speed_scale(args.get("speed_scale"))
        if scale_err:
            return self._error(scale_err)

        seq, used_mode, plan_err = self._plan_move_to(
            arm_name,
            solver,
            arm_slice,
            pose,
            seed,
            mode=str(args.get("mode") or "auto"),
            extra=args.get("extra_joints"),
            elbow_pose=args.get("elbow_pose"),
            check_single_collision=True,
            speed_scale=speed_scale,
        )
        if seq is None:
            return self._error(plan_err)

        wait_meta = self._enqueue(arm_name, seq.trajectory)
        end_xyz = [
            round(float(v), 4)
            for v in solver.forward(seq.trajectory[-1], extra_joints=args.get("extra_joints"))[:3]
        ] if seq.trajectory else []
        return {
            "ok": True,
            "arm": arm_name,
            "motion_mode": used_mode,
            "accepted": True,
            "self_collision": False,
            **wait_meta,
            "end_pose": end_xyz,
            "steps": len(seq.trajectory),
            "duration_s": round(len(seq.trajectory) / self._rate_hz, 3),
            "max_position_error_m": seq.max_position_error_m,
            "max_rotation_error_rad": seq.max_rotation_error_rad,
            "max_joint_step_rad": seq.max_joint_step_rad,
        }

    def _move_arc_action(self, args: dict) -> dict:
        if not self._running or not self._solvers:
            return self._error("IK 卡片尚未启动，无法执行 move_arc")
        if isinstance(args.get("arms"), dict):
            return self._execute_multi_arm_action(args["arms"], is_sequence=False, args=args, is_arc=True)
        arm_name, solver, arm_slice, err = self._select_arm(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（sensor/skeleton），拒绝盲目规划 move_arc")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"), arm_slice, arm_name=arm_name)
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        extra = args.get("extra_joints")
        speed_scale, scale_err = self._parse_speed_scale(args.get("speed_scale"))
        if scale_err:
            return self._error(scale_err)
        arc_pts, arc_err = self._build_arc_waypoints(solver, seed, args, extra=extra)
        if arc_err or not arc_pts:
            return self._error(arc_err)

        seq = solve_sequence(
            solver,
            arc_pts,
            seed,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            rate_hz=self._rate_hz,
            max_velocity=self._scaled_velocity(arm_slice, solver.dof, speed_scale),
            extra_joints=extra,
            connect_from_current=True,
            collision_checker=self._collision_checker,
            collision_joint_map=(
                self._build_joint_map(arm_name, seed, solver=solver, extra_joints=extra)
                if self._collision_checker is not None
                else None
            ),
            initial_velocity=self._current_arm_velocity(arm_name, solver.dof),
        )
        if not seq.ok:
            return self._error(seq.reason)
        col_ok, min_clear, col_reason = self._check_trajectory_collision(
            arm_name, seq.trajectory, solver=solver, extra_joints=extra
        )
        if not col_ok:
            return {
                "ok": False,
                "arm": arm_name,
                "self_collision": True,
                "error": col_reason,
                "min_clearance_m": round(min_clear, 4),
            }

        wait_meta = self._enqueue(arm_name, seq.trajectory)
        end_xyz = [
            round(float(v), 4)
            for v in solver.forward(seq.trajectory[-1], extra_joints=extra)[:3]
        ] if seq.trajectory else []
        return {
            "ok": True,
            "arm": arm_name,
            "motion_mode": "arc",
            "accepted": True,
            "self_collision": False,
            **wait_meta,
            "arc_points": len(arc_pts),
            "end_pose": end_xyz,
            "steps": len(seq.trajectory),
            "duration_s": round(len(seq.trajectory) / self._rate_hz, 3),
            "max_position_error_m": seq.max_position_error_m,
            "max_rotation_error_rad": seq.max_rotation_error_rad,
            "max_joint_step_rad": seq.max_joint_step_rad,
        }

    def _resolve_joint_target(
        self,
        solver: IKSolver,
        seed: tuple[float, ...],
        spec: dict,
    ) -> tuple[tuple[float, ...] | None, str]:
        """解析 move_joints 的关节目标（支持 targets_deg / deltas_deg / targets / deltas / joints），严格校验限位。"""
        targets_deg = spec.get("targets_deg")
        deltas_deg = spec.get("deltas_deg")
        targets_rad = spec.get("targets") if spec.get("targets") is not None else spec.get("joints")
        deltas_rad = spec.get("deltas")
        if all(x is None for x in (targets_deg, deltas_deg, targets_rad, deltas_rad)):
            return None, "move_joints 至少需要提供 targets_deg、deltas_deg、targets 或 deltas 之一"

        name_to_idx = {n: i for i, n in enumerate(solver.joint_names)}
        target = list(seed)

        def _apply(raw, *, is_deg: bool, is_delta: bool, field: str) -> str:
            if raw is None:
                return ""
            scale = math.pi / 180.0 if is_deg else 1.0
            if isinstance(raw, dict):
                if not raw:
                    return f"{field} 不能为空字典"
                for jname, jval in raw.items():
                    key = str(jname)
                    if key not in name_to_idx:
                        return f"未知关节名 {key!r}（当前臂可用关节：{list(solver.joint_names)}）"
                    try:
                        fv = float(jval)
                    except (TypeError, ValueError):
                        return f"{field}[{key!r}] 必须为有限数值"
                    if not math.isfinite(fv):
                        return f"{field}[{key!r}] 包含 NaN 或 Inf"
                    idx = name_to_idx[key]
                    target[idx] = (target[idx] + fv * scale) if is_delta else (fv * scale)
                return ""
            if isinstance(raw, (list, tuple)):
                if len(raw) != solver.dof:
                    return f"{field} 数组长度必须为 {solver.dof}（当前收到 {len(raw)}）"
                for idx, jval in enumerate(raw):
                    try:
                        fv = float(jval)
                    except (TypeError, ValueError):
                        return f"{field}[{idx}] 必须为有限数值"
                    if not math.isfinite(fv):
                        return f"{field}[{idx}] 包含 NaN 或 Inf"
                    target[idx] = (target[idx] + fv * scale) if is_delta else (fv * scale)
                return ""
            return f"{field} 必须为关节名字典或长度为 {solver.dof} 的数组"

        for raw, is_deg, is_delta, field in (
            (targets_rad, False, False, "targets"),
            (targets_deg, True, False, "targets_deg"),
            (deltas_rad, False, True, "deltas"),
            (deltas_deg, True, True, "deltas_deg"),
        ):
            err = _apply(raw, is_deg=is_deg, is_delta=is_delta, field=field)
            if err:
                return None, err

        for idx, (val, lo, hi, jname) in enumerate(zip(target, solver.lower, solver.upper, solver.joint_names)):
            if math.isfinite(lo) and val < lo - 1e-4:
                return None, (
                    f"关节 {jname} 目标角 {math.degrees(val):.1f}° 低于下限 {math.degrees(lo):.1f}°"
                )
            if math.isfinite(hi) and val > hi + 1e-4:
                return None, (
                    f"关节 {jname} 目标角 {math.degrees(val):.1f}° 超过上限 {math.degrees(hi):.1f}°"
                )
            if math.isfinite(lo) and val < lo:
                target[idx] = lo
            if math.isfinite(hi) and val > hi:
                target[idx] = hi

        return tuple(float(v) for v in target), ""

    def _move_joints_action(self, args: dict) -> dict:
        if not self._running or not self._solvers:
            return self._error("IK 卡片尚未启动，无法执行 move_joints")
        speed_scale, scale_err = self._parse_speed_scale(args.get("speed_scale"))
        if scale_err:
            return self._error(scale_err)
        extra = args.get("extra_joints")

        if isinstance(args.get("arms"), dict):
            arms_spec = args["arms"]
            if not arms_spec:
                return self._error("arms 参数不能为空字典")
            if not self._has_live_joint_state():
                return self._error("尚未收到实时关节状态（sensor/skeleton），拒绝盲目规划 move_joints")
            sync_duration = bool(args.get("sync_duration", True))
            planned_raw: dict[str, tuple[IKSolver, dict, tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]] = {}
            arm_summaries: dict[str, dict] = {}
            for raw_arm, spec in arms_spec.items():
                arm_name, solver, arm_slice, err = self._select_arm({"arm": raw_arm})
                if err or solver is None:
                    return self._error(f"arms[{raw_arm!r}] 无效：{err or '求解器未初始化'}")
                if arm_name in planned_raw:
                    return self._error(f"arms 中重复指定了机械臂 {arm_name!r}")
                if not isinstance(spec, dict):
                    return self._error(f"arms[{raw_arm!r}] 必须为字典（含 targets_deg / deltas_deg / targets / deltas）")
                seed, seed_err = self._current_arm_seed(solver, None, arm_slice, arm_name=arm_name)
                if seed_err or seed is None:
                    return self._error(f"{arm_name} seed 无效：{seed_err}")
                target_q, t_err = self._resolve_joint_target(solver, seed, spec)
                if t_err or target_q is None:
                    return self._error(f"{arm_name} {t_err}")
                vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
                waypoints = (seed, target_q)
                traj = tuple(resample_joint_trajectory(
                    list(waypoints),
                    rate_hz=self._rate_hz,
                    max_velocity=vel,
                    min_duration_s=DEFAULT_MIN_DURATION_S,
                    initial_velocity=self._current_arm_velocity(arm_name, solver.dof),
                    lower_limits=solver.lower,
                    upper_limits=solver.upper,
                ))
                planned_raw[arm_name] = (solver, arm_slice, waypoints, traj)
                end_q = traj[-1] if traj else target_q
                end_xyz = [round(float(v), 4) for v in solver.forward(end_q, extra_joints=extra)[:3]]
                arm_summaries[arm_name] = {
                    "motion_mode": "move_joints",
                    "end_pose": end_xyz,
                    "end_joints_deg": {
                        n: round(math.degrees(v), 1) for n, v in zip(solver.joint_names, end_q)
                    },
                    "steps": len(traj),
                    "duration_s": round(len(traj) / self._rate_hz, 3),
                }

            if sync_duration and len(planned_raw) > 1:
                synced_trajs = self._sync_arm_trajectories(planned_raw, speed_scale=speed_scale)
            else:
                synced_trajs = {name: traj for name, (_, _, _, traj) in planned_raw.items()}

            planned: dict[str, tuple[IKSolver, tuple[tuple[float, ...], ...]]] = {}
            for name, (solver, _, _, _) in planned_raw.items():
                traj = synced_trajs[name]
                planned[name] = (solver, traj)
                arm_summaries[name]["steps"] = len(traj)
                arm_summaries[name]["duration_s"] = round(len(traj) / self._rate_hz, 3)

            col_ok, min_clear, col_reason = self._check_multi_trajectory_collision(
                planned, extra_joints=extra
            )
            if not col_ok:
                return {
                    "ok": False,
                    "arms": list(planned),
                    "self_collision": True,
                    "error": col_reason,
                    "min_clearance_m": round(min_clear, 4),
                }
            wait_meta = self._enqueue_multi(
                {name: traj for name, (_, traj) in planned.items()},
            )
            max_steps = max((s["steps"] for s in arm_summaries.values()), default=0)
            return {
                "ok": True,
                "arms": arm_summaries,
                "sync_duration": sync_duration,
                "accepted": True,
                "self_collision": False,
                **wait_meta,
                "steps": max_steps,
                "duration_s": round(max_steps / self._rate_hz, 3),
            }

        arm_name, solver, arm_slice, err = self._select_arm(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（sensor/skeleton），拒绝盲目规划 move_joints")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"), arm_slice, arm_name=arm_name)
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        target_q, t_err = self._resolve_joint_target(solver, seed, args)
        if t_err or target_q is None:
            return self._error(t_err)

        vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
        traj = tuple(resample_joint_trajectory(
            [seed, target_q],
            rate_hz=self._rate_hz,
            max_velocity=vel,
            min_duration_s=DEFAULT_MIN_DURATION_S,
            initial_velocity=self._current_arm_velocity(arm_name, solver.dof),
            lower_limits=solver.lower,
            upper_limits=solver.upper,
        ))
        col_ok, min_clear, col_reason = self._check_trajectory_collision(
            arm_name, traj, solver=solver, extra_joints=extra
        )
        if not col_ok:
            return {
                "ok": False,
                "arm": arm_name,
                "self_collision": True,
                "error": col_reason,
                "min_clearance_m": round(min_clear, 4),
            }

        wait_meta = self._enqueue(arm_name, traj)
        end_q = traj[-1] if traj else target_q
        end_xyz = [round(float(v), 4) for v in solver.forward(end_q, extra_joints=extra)[:3]]
        return {
            "ok": True,
            "arm": arm_name,
            "motion_mode": "move_joints",
            "accepted": True,
            "self_collision": False,
            **wait_meta,
            "end_pose": end_xyz,
            "end_joints_deg": {
                n: round(math.degrees(v), 1) for n, v in zip(solver.joint_names, end_q)
            },
            "steps": len(traj),
            "duration_s": round(len(traj) / self._rate_hz, 3),
        }

    def _move_by_action(self, args: dict) -> dict:
        if not self._running or not self._solvers:
            return self._error("IK 卡片尚未启动，无法执行 move_by")
        arm_name, solver, arm_slice, err = self._select_arm(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划 move_by")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"), arm_slice, arm_name=arm_name)
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        try:
            dx = float(args.get("dx") or 0.0)
            dy = float(args.get("dy") or 0.0)
            dz = float(args.get("dz") or 0.0)
            droll = float(args.get("droll") or 0.0)
            dpitch = float(args.get("dpitch") or 0.0)
            dyaw = float(args.get("dyaw") or 0.0)
        except (TypeError, ValueError):
            return self._error("move_by 位移/角度增量必须为有限数值")

        if not all(math.isfinite(v) for v in (dx, dy, dz, droll, dpitch, dyaw)):
            return self._error("move_by 位移/角度增量包含 NaN 或 Inf")
        if all(abs(v) < 1e-9 for v in (dx, dy, dz, droll, dpitch, dyaw)):
            return self._error("move_by 至少需要一个非零的位移（dx/dy/dz）或角度（droll/dpitch/dyaw）增量")

        extra = args.get("extra_joints")
        speed_scale, scale_err = self._parse_speed_scale(args.get("speed_scale"))
        if scale_err:
            return self._error(scale_err)
        cur_pose = solver.forward(seed, extra_joints=extra)
        target_xyz = [cur_pose[0] + dx, cur_pose[1] + dy, cur_pose[2] + dz]
        has_rot = any(abs(v) >= 1e-9 for v in (droll, dpitch, dyaw))
        if has_rot or bool(args.get("keep_orientation", False)):
            rot_delta = _rpy_to_matrix((droll, dpitch, dyaw))
            target_rot = rot_delta @ quat_to_matrix(cur_pose[3:7])
            qx, qy, qz, qw = matrix_to_quat(target_rot)
            target_pose = target_xyz + [qx, qy, qz, qw]
        else:
            target_pose = target_xyz

        seq = solve_point_path(
            solver,
            target_pose,
            seed,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            rate_hz=self._rate_hz,
            max_velocity=self._scaled_velocity(arm_slice, solver.dof, speed_scale),
            extra_joints=extra,
            collision_checker=self._collision_checker,
            collision_joint_map=(
                self._build_joint_map(arm_name, seed, solver=solver, extra_joints=extra)
                if self._collision_checker is not None
                else None
            ),
            initial_velocity=self._current_arm_velocity(arm_name, solver.dof),
        )
        if not seq.ok:
            return self._error(seq.reason)
        col_ok, _, col_reason = self._check_trajectory_collision(
            arm_name, seq.trajectory, solver=solver, extra_joints=extra
        )
        if not col_ok:
            return self._error(col_reason)

        wait_meta = self._enqueue(arm_name, seq.trajectory)
        end_xyz = [
            round(float(v), 4)
            for v in solver.forward(seq.trajectory[-1], extra_joints=extra)[:3]
        ] if seq.trajectory else []
        return {
            "ok": True,
            "arm": arm_name,
            "accepted": True,
            "self_collision": False,
            **wait_meta,
            "target_pose": target_pose,
            "end_pose": end_xyz,
            "steps": len(seq.trajectory),
            "duration_s": round(len(seq.trajectory) / self._rate_hz, 3),
            "max_position_error_m": seq.max_position_error_m,
            "max_rotation_error_rad": seq.max_rotation_error_rad,
            "max_joint_step_rad": seq.max_joint_step_rad,
        }

    @staticmethod
    def _parse_repeat(raw_repeat) -> tuple[int, str]:
        if raw_repeat is None:
            return 1, ""
        if isinstance(raw_repeat, bool):
            return 1, "repeat 必须为 -1（无限循环）或 1~20 的整数"
        try:
            r = int(raw_repeat)
        except (TypeError, ValueError):
            return 1, f"repeat 必须为 -1（无限循环）或 1~20 的整数，收到 {raw_repeat!r}"
        if (isinstance(raw_repeat, float) and raw_repeat != float(r)) or (r != -1 and (r < 1 or r > 20)):
            return 1, f"repeat 必须为 -1（无限循环）或 1~20 的整数，收到 {raw_repeat!r}"
        return r, ""

    @staticmethod
    def _expand_sequence_poses(poses: list, *, repeat: int, ping_pong: bool) -> list:
        """根据 repeat（-1 或 1~20）与 ping_pong（是否原路往返）展开单周期或多周期航点序列。"""
        pts = list(poses)
        if not pts:
            return pts
        if ping_pong and len(pts) >= 2:
            # A -> B -> C -> B -> A 闭环往返
            cycle = pts + list(reversed(pts[:-1]))
            if repeat == -1 or repeat == 1:
                return cycle
            return cycle + cycle[1:] * (repeat - 1)
        if repeat == 1:
            return pts
        # 单向循环：若首尾不重合，自动闭合回起点，避免循环接缝跳变
        first_xyz = pts[0][:3] if isinstance(pts[0], (list, tuple)) and len(pts[0]) >= 3 else None
        last_xyz = pts[-1][:3] if isinstance(pts[-1], (list, tuple)) and len(pts[-1]) >= 3 else None
        if first_xyz is not None and last_xyz is not None:
            try:
                closed_gap = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(first_xyz, last_xyz)))
            except (TypeError, ValueError, OverflowError):
                closed_gap = 0.0
        else:
            closed_gap = 0.0
        cycle = pts + ([pts[0]] if math.isfinite(closed_gap) and closed_gap > 1e-4 else [])
        if repeat == -1:
            return cycle
        return cycle + cycle[1:] * (repeat - 1)

    def _plan_loop_sequence(
        self,
        solver: IKSolver,
        cycle_poses: list,
        seed: tuple[float, ...],
        *,
        max_pos_step: float,
        max_rot_step: float,
        max_joint_jump: float,
        max_velocity: list[float],
        extra=None,
        col_checker=None,
        col_jmap=None,
        init_vel=None,
    ):
        """为 repeat=-1 无限循环规划「起手过渡段 + 单周期闭环段」，零内存膨胀且首尾无缝衔接。"""
        approach = solve_sequence(
            solver,
            [cycle_poses[0]],
            seed,
            max_pos_step=max_pos_step,
            max_rot_step=max_rot_step,
            max_joint_jump=max_joint_jump,
            rate_hz=self._rate_hz,
            max_velocity=max_velocity,
            extra_joints=extra,
            connect_from_current=True,
            collision_checker=col_checker,
            collision_joint_map=col_jmap,
            initial_velocity=init_vel,
        )
        if not approach.ok:
            return approach, approach
        loop_seed = approach.trajectory[-1] if approach.trajectory else seed
        loop_targets = cycle_poses[1:] if len(cycle_poses) > 1 else [cycle_poses[0]]
        loop_seq = solve_sequence(
            solver,
            loop_targets,
            loop_seed,
            max_pos_step=max_pos_step,
            max_rot_step=max_rot_step,
            max_joint_jump=max_joint_jump,
            rate_hz=self._rate_hz,
            max_velocity=max_velocity,
            extra_joints=extra,
            connect_from_current=True,
            collision_checker=col_checker,
            collision_joint_map=col_jmap,
        )
        return approach, loop_seq

    def _execute_sequence_action(self, args: dict) -> dict:
        if not self._running or not self._solvers:
            return self._error("IK 卡片尚未启动，无法执行 execute_sequence")
        if isinstance(args.get("arms"), dict):
            return self._execute_multi_arm_action(args["arms"], is_sequence=True, args=args)
        arm_name, solver, arm_slice, err = self._select_arm(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        poses = args.get("poses")
        if not isinstance(poses, list) or not poses:
            return self._error("缺少必填参数 poses（非空位姿列表）")
        repeat, rep_err = self._parse_repeat(args.get("repeat"))
        if rep_err:
            return self._error(rep_err)
        ping_pong = bool(args.get("ping_pong", False))
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划序列")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"), arm_slice, arm_name=arm_name)
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")
        speed_scale, scale_err = self._parse_speed_scale(args.get("speed_scale"))
        if scale_err:
            return self._error(scale_err)

        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        max_rot_step = float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP))
        max_joint_jump = float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP))
        scaled_vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
        col_jmap = (
            self._build_joint_map(arm_name, seed, solver=solver, extra_joints=args.get("extra_joints"))
            if self._collision_checker is not None
            else None
        )
        init_vel = self._current_arm_velocity(arm_name, solver.dof)
        loop_traj: tuple[tuple[float, ...], ...] | None = None

        if repeat == -1:
            cycle_pts = self._expand_sequence_poses(poses, repeat=-1, ping_pong=ping_pong)
            seq, loop_seq = self._plan_loop_sequence(
                solver, cycle_pts, seed,
                max_pos_step=max_pos_step, max_rot_step=max_rot_step,
                max_joint_jump=max_joint_jump, max_velocity=scaled_vel,
                extra=args.get("extra_joints"), col_checker=self._collision_checker,
                col_jmap=col_jmap, init_vel=init_vel,
            )
            if not seq.ok:
                return {"ok": False, "arm": arm_name, "error": seq.reason, "failed_index": seq.failed_index}
            if not loop_seq.ok:
                return {"ok": False, "arm": arm_name, "error": f"循环周期规划失败：{loop_seq.reason}", "failed_index": loop_seq.failed_index}
            loop_traj = loop_seq.trajectory
        else:
            expanded_poses = self._expand_sequence_poses(poses, repeat=repeat, ping_pong=ping_pong)
            seq = solve_sequence(
                solver,
                expanded_poses,
                seed,
                max_pos_step=max_pos_step,
                max_rot_step=max_rot_step,
                max_joint_jump=max_joint_jump,
                rate_hz=self._rate_hz,
                max_velocity=scaled_vel,
                extra_joints=args.get("extra_joints"),
                connect_from_current=bool(args.get("connect_from_current", True)),
                collision_checker=self._collision_checker,
                collision_joint_map=col_jmap,
                initial_velocity=init_vel,
            )
        if not seq.ok:
            return {
                "ok": False,
                "arm": arm_name,
                "error": seq.reason,
                "failed_index": seq.failed_index,
                "max_position_error_m": seq.max_position_error_m,
                "max_rotation_error_rad": seq.max_rotation_error_rad,
                "max_joint_step_rad": seq.max_joint_step_rad,
            }
        col_ok, min_clear, col_reason = self._check_trajectory_collision(
            arm_name, seq.trajectory, solver=solver, extra_joints=args.get("extra_joints")
        )
        if not col_ok:
            return {
                "ok": False,
                "arm": arm_name,
                "self_collision": True,
                "error": col_reason,
                "min_clearance_m": round(min_clear, 4),
            }
        if loop_traj is not None:
            l_ok, l_clear, l_reason = self._check_trajectory_collision(
                arm_name, loop_traj, solver=solver, extra_joints=args.get("extra_joints")
            )
            if not l_ok:
                return {
                    "ok": False,
                    "arm": arm_name,
                    "self_collision": True,
                    "error": f"循环周期段{l_reason}",
                    "min_clearance_m": round(l_clear, 4),
                }

        wait_meta = self._enqueue(arm_name, seq.trajectory, loop_trajectory=loop_traj)
        end_xyz = [
            round(float(v), 4)
            for v in solver.forward(seq.trajectory[-1], extra_joints=args.get("extra_joints"))[:3]
        ] if seq.trajectory else []
        return {
            "ok": True,
            "arm": arm_name,
            "accepted": True,
            **wait_meta,
            "end_pose": end_xyz,
            "steps": len(seq.trajectory),
            "duration_s": round(len(seq.trajectory) / self._rate_hz, 3),
            "max_position_error_m": seq.max_position_error_m,
            "max_rotation_error_rad": seq.max_rotation_error_rad,
            "max_joint_step_rad": seq.max_joint_step_rad,
        }

    # ── ROS 订阅与定时发布 ───────────────────────────────────────────────────

    def _on_json_input(self, message):
        """统一分派 String 话题：按载荷结构自动区分 state/joint 与 control/eef。"""
        try:
            payload = json.loads(message.data)
        except Exception:      # noqa: BLE001
            return
        if not isinstance(payload, dict):
            return

        schema = str(payload.get("schema") or "")
        mode = str(payload.get("mode") or "")

        def _parse_obs_stamp(raw_val) -> int:
            if raw_val is None or isinstance(raw_val, bool):
                return 0
            try:
                fval = float(raw_val)
                if not math.isfinite(fval):
                    return 0
                val = int(fval)
            except (TypeError, ValueError, OverflowError):
                return 0
            return val if val > 0 else 0

        # 1. 在线末端位姿流（严格匹配 motus.control/1 eef_pose）
        if schema == "motus.control/1" and mode == "eef_pose":
            raw_pose = payload.get("pose") if "pose" in payload else payload.get("values")
            if isinstance(raw_pose, list) and len(raw_pose) >= 7:
                try:
                    pose = validate_pose(raw_pose[:7])
                except KinematicsError as exc:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = str(exc)
                    return
                now_ms = int(time.time() * 1000)
                now_mono = time.monotonic()
                # Prefer command generation stamp_ms for relay freshness (so slow upstream
                # 1-4 Hz VOP obs_stamp_ms does not falsely trip the 300 ms joint-servo sink);
                # callers that only send obs_stamp_ms still flow through transparently.
                stamp_ms = _parse_obs_stamp(
                    payload.get("stamp_ms") or payload.get("obs_stamp_ms") or payload.get("timestamp_ms")
                )
                upstream_obs_ms = _parse_obs_stamp(payload.get("obs_stamp_ms"))
                if stamp_ms <= 0:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = "control/eef 缺少有效时间戳（obs_stamp_ms/stamp_ms），fail-closed 丢弃"
                    return
                raw_ttl = payload.get("ttl_ms")
                ttl_ms = (
                    int(raw_ttl)
                    if type(raw_ttl) is not bool and isinstance(raw_ttl, (int, float)) and math.isfinite(float(raw_ttl)) and raw_ttl > 0
                    else 250
                )
                target_arm = str(payload.get("arm") or "").strip()
                has_scene_key = "scene" in payload
                raw_scene = payload.get("scene")
                valid_scene = (
                    raw_scene
                    if isinstance(raw_scene, dict) and (raw_scene.get("table") or raw_scene.get("obstacles"))
                    else None
                )
                with self._obs_lock:
                    self._stream_eef_pose = pose
                    self._stream_eef_arm = target_arm
                    self._stream_eef_ms = stamp_ms
                    self._stream_eef_obs_ms = upstream_obs_ms
                    self._stream_eef_recv_ms = now_ms
                    self._stream_eef_recv_mono = now_mono
                    self._stream_eef_ttl_ms = max(120, min(1000, ttl_ms))
                    self._stream_eef_seq += 1
                    if has_scene_key and (raw_scene is None or isinstance(raw_scene, dict)):
                        self._stream_scene = valid_scene
                        self._stream_scene_recv_ms = now_ms if valid_scene is not None else 0
                        self._stream_scene_recv_mono = now_mono if valid_scene is not None else 0.0
            return

        # 2. 实时关节状态（兼容 sensor/skeleton、带 names 的 state/joint、以及纯数组 state/joint）
        name_map: dict[str, float] | None = None
        if isinstance(payload.get("joints"), list):
            if payload.get("valid") is False:
                return
            parsed_map: dict[str, float] = {}
            for item in payload["joints"]:
                if not isinstance(item, dict):
                    continue
                jname = item.get("name")
                jval = item.get("q") if "q" in item else item.get("position")
                if not jname or jval is None:
                    continue
                try:
                    fv = float(jval)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    # Skip non-finite unrelated joints (e.g. phantom/unmapped motor IDs
                    # reporting `inf` in whole-body `sensor/skeleton` payloads); any
                    # controlled joint in `target_names` omitted here still fails closed
                    # in the `missing` check immediately below.
                    continue
                parsed_map[str(jname)] = fv
            if parsed_map:
                name_map = parsed_map
        else:
            raw_names = payload.get("names")
            if not isinstance(raw_names, list):
                raw_names = payload.get("joint_names")
            raw_vals = payload.get("values")
            if not isinstance(raw_vals, list):
                raw_vals = payload.get("positions")
            if not isinstance(raw_vals, list):
                raw_vals = payload.get("q")
            if isinstance(raw_names, list) and isinstance(raw_vals, list) and raw_names and len(raw_names) == len(raw_vals):
                parsed_map = {}
                for jname, jval in zip(raw_names, raw_vals):
                    try:
                        fv = float(jval)
                    except (TypeError, ValueError):
                        return
                    if not math.isfinite(fv):
                        return
                    parsed_map[str(jname)] = fv
                name_map = parsed_map

        if name_map is not None:
            target_names = list(self._descriptor.get("joint_names") or [])
            if target_names:
                missing = [n for n in target_names if n not in name_map]
                if missing:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = f"sensor/skeleton 缺少下游声明的关节：{missing}"
                    return
                aligned = [name_map[n] for n in target_names]
            else:
                aligned = list(name_map.values())
            stamp_ms = _parse_obs_stamp(
                payload.get("stamp_ms") or payload.get("obs_stamp_ms") or payload.get("timestamp_ms")
            )
            if stamp_ms <= 0:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "sensor/skeleton 缺少有效时间戳（stamp_ms），fail-closed 丢弃"
                return
            with self._obs_lock:
                self._full_joint_map = name_map
                self._joint_state = aligned
                self._joint_state_ms = stamp_ms
                self._joint_state_recv_mono = time.monotonic()
                self._record_joint_history_locked(stamp_ms, aligned)
            return

        values = payload.get("values")
        if not isinstance(values, list):
            values = payload.get("positions")
        if isinstance(values, list) and values:
            try:
                parsed = [float(v) for v in values]
            except (TypeError, ValueError):
                return
            if not all(math.isfinite(v) for v in parsed):
                return
            expected_dof = int(self._descriptor.get("dof") or 0)
            if expected_dof > 0 and len(parsed) != expected_dof:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = (
                        f"无名关节数组长度（{len(parsed)}）与下游 descriptor.dof（{expected_dof}）不匹配，fail-closed 丢弃"
                    )
                return
            stamp_ms = _parse_obs_stamp(
                payload.get("stamp_ms") or payload.get("obs_stamp_ms") or payload.get("timestamp_ms")
            )
            if stamp_ms <= 0:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "state/joint 缺少有效时间戳（stamp_ms），fail-closed 丢弃"
                return
            with self._obs_lock:
                self._full_joint_map = {}
                self._joint_state = parsed
                self._joint_state_ms = stamp_ms
                self._joint_state_recv_mono = time.monotonic()
                self._record_joint_history_locked(stamp_ms, parsed)

    def _record_joint_history_locked(self, stamp_ms: int, values: list[float]) -> None:
        """在 _obs_lock 内记录带时间戳的关节环形历史（用于视觉曝光时刻插值）。"""
        if stamp_ms <= 0 or not values:
            return
        if self._joint_history and stamp_ms < self._joint_history[-1][0]:
            # 时钟回跳时清空旧历史，保持严格单调
            self._joint_history.clear()
        elif self._joint_history and stamp_ms == self._joint_history[-1][0]:
            self._joint_history[-1] = (stamp_ms, tuple(values))
            return
        self._joint_history.append((stamp_ms, tuple(values)))

    def _interpolate_joint_state(
        self, at_stamp_ms: int, max_gap_ms: int = 200
    ) -> tuple[list[float] | None, str]:
        """按图像曝光时间戳在关节环形缓冲区做线性插值（超范围 fail-closed，不做盲目外推）。"""
        with self._obs_lock:
            hist = list(self._joint_history)
        if not hist:
            return None, "关节历史缓冲区为空，无法按 at_stamp_ms 插值"
        oldest_ms, oldest_q = hist[0]
        newest_ms, newest_q = hist[-1]
        if at_stamp_ms < oldest_ms or at_stamp_ms > newest_ms:
            return None, (
                f"at_stamp_ms={at_stamp_ms} 超出关节历史范围 [{oldest_ms}, {newest_ms}]，fail-closed 拒绝外推"
            )
        if at_stamp_ms == oldest_ms:
            return list(oldest_q), ""
        if at_stamp_ms == newest_ms:
            return list(newest_q), ""
        # 二分查找包围区间 [t0, t1]
        lo, hi = 0, len(hist) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if hist[mid][0] <= at_stamp_ms:
                lo = mid
            else:
                hi = mid
        t0, q0 = hist[lo]
        t1, q1 = hist[hi]
        gap = t1 - t0
        if gap <= 0 or gap > max_gap_ms or len(q0) != len(q1):
            return None, f"包围区间异常（gap={gap}ms > {max_gap_ms}ms），fail-closed 拒绝插值"
        alpha = (at_stamp_ms - t0) / float(gap)
        return [a + alpha * (b - a) for a, b in zip(q0, q1)], ""

    def _assemble_full_command(
        self,
        arm_updates: dict[str, tuple[float, ...]],
        live_state: list[float] | None,
    ) -> list[float] | None:
        """将一条或多条活跃臂的关节角合并填回下游完整 dof 向量（fail-closed：无实测状态绝不伪造非活跃关节）。"""
        ref_sl = self._arm_slice or next(iter(self._arm_slices.values()), {})
        dof = int(ref_sl.get("dof", sum(len(v) for v in arm_updates.values())))
        if live_state is None or len(live_state) < dof:
            return None

        full = list(live_state[:dof])
        for arm_name, joints in arm_updates.items():
            sl = self._arm_slices.get(arm_name) or ref_sl
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", len(joints)))
            full[offset:offset + count] = [float(v) for v in joints]
        return full

    def next_command(self) -> dict | None:
        """产出下一拍 motus.control/1 指令字典；无可发指令、无实测关节状态或求解失败返回 None（fail-closed）。"""
        if not self._running or not self._solvers:
            return None

        with self._obs_lock:
            live_state = list(self._joint_state) if self._joint_state is not None else None
            live_obs_ms = self._joint_state_ms
            live_recv_mono = self._joint_state_recv_mono

        ref_sl = self._arm_slice or next(iter(self._arm_slices.values()), {})
        dof = int(ref_sl.get("dof", 0))
        if live_state is None or live_obs_ms <= 0 or (dof > 0 and len(live_state) < dof):
            with self._lock:
                has_pending = bool(self._queues)
                if has_pending:
                    self._reject_count += 1
                    self._last_reject_reason = "缺少实时关节状态（sensor/skeleton），拒绝下发未观测的关节指令"
            return None

        # 用本机单调接收时钟判定观测新鲜度，避免跨机/周期时钟偏移导致误判，同时指令里仍透传生产者原始 obs_stamp_ms；
        # 若下游未声明 rate.max_obs_age_ms，回退至 rate.watchdog_ms（绝不静默关闭新鲜度门禁）。
        rate_cfg = self._descriptor.get("rate") or {}
        max_obs_age_ms = int(rate_cfg.get("max_obs_age_ms") or rate_cfg.get("watchdog_ms") or 0)
        obs_age_ms = int((time.monotonic() - live_recv_mono) * 1000.0) if live_recv_mono > 0.0 else 0
        if max_obs_age_ms <= 0:
            acp_missing: list[tuple[str, dict]] = []
            with self._lock:
                if self._queues or self._loop_trajs:
                    self._queues.clear()
                    self._queue_indices.clear()
                    self._loop_trajs.clear()
                    self._reject_count += 1
                    self._last_reject_reason = (
                        "下游 descriptor 未声明 rate.max_obs_age_ms 或 rate.watchdog_ms，fail-closed 停止下发"
                    )
                    acp_missing = self._drain_acp_actions_locked(reason="missing_rate_guard")
            for aid, res in acp_missing:
                self._fire_acp_async(aid, "failed", res)
            return None
        if live_recv_mono > 0.0 and obs_age_ms > max_obs_age_ms:
            acp_stale: list[tuple[str, dict]] = []
            with self._lock:
                if self._queues or self._loop_trajs:
                    self._queues.clear()
                    self._queue_indices.clear()
                    self._loop_trajs.clear()
                    self._reject_count += 1
                    self._last_reject_reason = (
                        f"实时关节状态过期（recv_age={obs_age_ms}ms > max_obs_age_ms={max_obs_age_ms}ms），fail-closed 停止下发"
                    )
                    acp_stale = self._drain_acp_actions_locked(reason="stale_joint_state")
            for aid, res in acp_stale:
                self._fire_acp_async(aid, "failed", res)
            return None

        arm_updates: dict[str, tuple[float, ...]] = {}
        obs_ms = live_obs_ms
        acp_completed: list[tuple[str, dict]] = []

        # 1. 合并消费所有活跃臂的轨迹队列（支持双臂同步并发执行与 repeat=-1 无缝无限循环）
        now_mono = time.monotonic()
        with self._lock:
            finished: list[str] = []
            for arm_name, traj in list(self._queues.items()):
                idx = self._queue_indices.get(arm_name, 0)
                if idx < len(traj):
                    frame = traj[idx]
                    arm_updates[arm_name] = frame
                    self._last_sent_arm[arm_name] = (frame, now_mono)
                    idx += 1
                    self._queue_indices[arm_name] = idx
                    if idx >= len(traj):
                        loop_t = self._loop_trajs.get(arm_name)
                        if loop_t:
                            self._queues[arm_name] = list(loop_t)
                            self._queue_indices[arm_name] = 1 if len(loop_t) > 1 else 0
                        else:
                            finished.append(arm_name)
                else:
                    loop_t = self._loop_trajs.get(arm_name)
                    if loop_t:
                        self._queues[arm_name] = list(loop_t)
                        self._queue_indices[arm_name] = 0
                    else:
                        finished.append(arm_name)
            for arm_name in finished:
                self._queues.pop(arm_name, None)
                self._queue_indices.pop(arm_name, None)
            if finished:
                acp_completed = self._complete_acp_for_arms_locked(finished)
            # 当仍有其他臂在流式下发时，已播完的臂继续保持上次下发末帧，避免回退到滞后的实测角造成回拉跳变
            if arm_updates:
                for other_name, (last_frame, last_mono) in self._last_sent_arm.items():
                    if other_name not in arm_updates and (now_mono - last_mono) < 2.0:
                        arm_updates[other_name] = last_frame
        for aid, res in acp_completed:
            self._fire_acp_async(aid, "completed", res)

        # 2. 若无队列任务，处理在线流式 control/eef
        if not arm_updates:
            now_ms = int(time.time() * 1000)
            with self._obs_lock:
                has_new = (
                    self._stream_eef_pose is not None
                    and self._stream_eef_seq != self._last_stream_eef_seq
                )
                if self._stream_eef_recv_mono > 0.0:
                    eef_age_ms = (now_mono - self._stream_eef_recv_mono) * 1000.0
                elif self._stream_eef_recv_ms > 0:
                    eef_age_ms = float(now_ms - self._stream_eef_recv_ms)
                else:
                    eef_age_ms = float("inf")
                stream_fresh = (
                    self._stream_eef_pose is not None
                    and eef_age_ms <= max(250, self._stream_eef_ttl_ms * 2)
                )
                if has_new and not stream_fresh:
                    self._last_stream_eef_seq = self._stream_eef_seq
                    target_pose = None
                    requested_arm = ""
                else:
                    target_pose = self._stream_eef_pose if stream_fresh else None
                    requested_arm = self._stream_eef_arm if stream_fresh else ""
                eef_ms = self._stream_eef_ms
                eef_seq = self._stream_eef_seq
                stream_extra = dict(self._full_joint_map) if self._full_joint_map else None
                if self._stream_scene_recv_mono > 0.0:
                    scene_age_ms = (now_mono - self._stream_scene_recv_mono) * 1000.0
                elif self._stream_scene_recv_ms > 0:
                    scene_age_ms = float(now_ms - self._stream_scene_recv_ms)
                else:
                    scene_age_ms = float("inf")
                scene_fresh = (
                    self._stream_scene is not None
                    and scene_age_ms <= 2500.0
                )
                active_scene = dict(self._stream_scene) if scene_fresh else None

            if target_pose is None:
                # 流式输入静默/过期后重置跟踪器锚点，确保下一次新任务从实时实测关节角干净起步
                with self._lock:
                    all_trackers = list(self._trackers.values())
                if all_trackers:
                    with self._tracker_lock:
                        for tr in all_trackers:
                            if tr.last_q is not None:
                                tr.reset()
                return None

            # 在获取 _tracker_lock 之前统一在 _lock 下完成快照，严格保持锁序
            # `_lock -> _tracker_lock`（禁止在 `_tracker_lock` 内反向申请 `_lock`，消除 AB-BA 死锁）。
            with self._lock:
                if not self._solvers:
                    return None
                arm_name = self._default_arm
                if requested_arm:
                    if requested_arm in self._solvers:
                        arm_name = requested_arm
                    else:
                        aliased = self._match_arm_alias(requested_arm, list(self._solvers))
                        if aliased is not None:
                            arm_name = aliased
                        else:
                            with self._obs_lock:
                                self._last_stream_eef_seq = eef_seq
                            self._reject_count += 1
                            self._last_reject_reason = f"在线流指定了未知臂段 {requested_arm!r}"
                            return None
                solver = self._solvers.get(arm_name)
                tracker = self._trackers.get(arm_name) or (self._tracker if arm_name == self._default_arm else None)
                arm_slice = self._arm_slices.get(arm_name) or self._arm_slice
                collision_checker = self._collision_checker
                descriptor_joint_names = list(self._descriptor.get("joint_names") or [])
                if solver is None or tracker is None:
                    return None
                arm_links = self._arm_link_sets.get(arm_name)
                if arm_links is None and isinstance(collision_checker, SelfCollisionChecker):
                    arm_links = collision_checker.arm_links_for_joints(
                        solver.joint_names, solver.tip_link
                    )
                    self._arm_link_sets[arm_name] = arm_links
                other_arm_targets: dict[str, tuple[tuple[str, ...], tuple[float, ...]]] = {}
                for other_arm, traj in self._queues.items():
                    if other_arm == arm_name or not traj:
                        continue
                    other_solver = self._solvers.get(other_arm)
                    if other_solver is not None:
                        other_arm_targets[other_arm] = (
                            tuple(other_solver.joint_names),
                            tuple(traj[-1]),
                        )

            offset = int(arm_slice.get("offset", 0))
            count = int(arm_slice.get("count", solver.dof))
            if len(live_state) < offset + count:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "在线流模式缺少实时关节状态（state/joint），静默保持"
                return None

            measured_arm = live_state[offset:offset + count]
            measured_jmap = (
                self._build_joint_map(
                    arm_name,
                    tuple(measured_arm),
                    solver=solver,
                    extra_joints=stream_extra,
                    other_arm_targets=other_arm_targets,
                    descriptor_joint_names=descriptor_joint_names,
                )
                if (isinstance(collision_checker, SelfCollisionChecker) and active_scene is not None)
                else None
            )

            def _accept_collision_free(cand_q: tuple[float, ...]) -> tuple[bool, str]:
                if collision_checker is None:
                    return True, ""
                jmap = self._build_joint_map(
                    arm_name,
                    cand_q,
                    solver=solver,
                    extra_joints=stream_extra,
                    other_arm_targets=other_arm_targets,
                    descriptor_joint_names=descriptor_joint_names,
                )
                col = (
                    collision_checker.check(jmap, active_joints=solver.joint_names)
                    if isinstance(collision_checker, SelfCollisionChecker)
                    else collision_checker.check(jmap)
                )
                if col.colliding:
                    return False, col.reason
                if active_scene is not None and isinstance(collision_checker, SelfCollisionChecker):
                    scene_frame = str(active_scene.get("frame") or "").strip()
                    if not scene_frame or scene_frame == solver.base_link:
                        env_col = collision_checker.check_environment(
                            jmap,
                            base_link=solver.base_link,
                            active_links=arm_links,
                            table=active_scene.get("table"),
                            obstacles=active_scene.get("obstacles"),
                            recovery_from_joint_map=measured_jmap,
                        )
                        if env_col.colliding:
                            return False, env_col.reason
                return True, ""

            with self._tracker_lock:
                # Between upstream 15 Hz control/eef updates, continue stepping at 30 Hz ONLY
                # while the arm is still converging toward the active target_pose (with
                # optional bounded velocity feedforward upsampling from PR #544).
                is_extrapolated = False
                eff_target = target_pose
                if not has_new:
                    cur_q = tracker.last_q if tracker.last_q is not None else measured_arm
                    cur_pose = solver.forward(cur_q, extra_joints=stream_extra)
                    p_err = math.sqrt(sum((cur_pose[i] - target_pose[i]) ** 2 for i in range(3)))
                    q_dot = abs(sum(cur_pose[3 + i] * target_pose[3 + i] for i in range(4)))
                    r_err = 2.0 * math.acos(max(0.0, min(1.0, q_dot)))
                    if p_err <= 1e-3 and r_err <= 5e-3:
                        return None
                    pred_pose = tracker.predict_target(now_mono)
                    if pred_pose is not None and len(pred_pose) == len(target_pose):
                        eff_target = pred_pose
                        is_extrapolated = True

                solved, reason = tracker.step(
                    eff_target,
                    measured_arm,
                    extra_joints=stream_extra,
                    accept_fn=_accept_collision_free,
                    timestamp_s=now_mono,
                    is_extrapolated=is_extrapolated,
                )
            if not is_extrapolated:
                with self._obs_lock:
                    self._last_stream_eef_seq = eef_seq
            if solved is None:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = reason
                return None
            if eef_ms <= 0:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "control/eef 缺少有效时间戳，静默保持"
                return None
            arm_updates[arm_name] = solved
            # 在线流式控制同时依赖实时关节角与目标末端位姿，取二者较旧时间戳以防隐藏陈旧观测
            obs_ms = min(eef_ms, live_obs_ms)

        full_values = self._assemble_full_command(arm_updates, live_state)
        if full_values is None:
            return None
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._published += 1

        pub_ms = int(time.time() * 1000)
        return build_message(
            seq=seq,
            values=full_values,
            mode="joint_position",
            dof=len(full_values),
            source="actucore:ik",
            stamp_ms=pub_ms,
            obs_stamp_ms=min(pub_ms, obs_ms),
            ttl_ms=self._ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
        )

    def _publish_pose_status(self):
        with self._lock:
            if not self._running:
                return
            pose_pub = self._pose_publisher
            solver = self._solver
            default_arm = self._default_arm
            solvers_copy = dict(self._solvers)
            slices_copy = dict(self._arm_slices)
            pose_rate_hz = self._pose_rate_hz
        if pose_pub is None or solver is None or pose_rate_hz <= 0:
            return
        now = time.monotonic()
        if self._last_pose_pub_mono and (now - self._last_pose_pub_mono) < (1.0 / pose_rate_hz):
            return
        try:
            data = self._current_pose_payload(
                solver, arm_slice=slices_copy.get(default_arm), include_workspace=True
            )
        except KinematicsError:
            return
        if data is None:
            return
        data["arm"] = default_arm
        if len(solvers_copy) > 1:
            arms_data = {}
            for name, s in solvers_copy.items():
                try:
                    p = self._current_pose_payload(
                        s, arm_slice=slices_copy.get(name), include_workspace=False
                    )
                except KinematicsError:
                    p = None
                if p is not None:
                    arms_data[name] = p
            if arms_data:
                data["arms"] = arms_data
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(data, separators=(",", ":"))
        try:
            if self._running:
                pose_pub.publish(msg)
                self._last_pose_pub_mono = now
        except Exception:  # noqa: BLE001
            log.debug("ik pose_pub.publish skipped during teardown", exc_info=True)

    def _tick(self):
        with self._lock:
            publisher = self._publisher
            running = self._running
        if publisher is None or not running:
            return
        self._publish_pose_status()
        cmd = self.next_command()
        if cmd is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(cmd, separators=(",", ":"))
        try:
            if self._running:
                publisher.publish(msg)
        except Exception:  # noqa: BLE001
            log.debug("ik publisher.publish skipped during teardown", exc_info=True)

    def _error(self, message: str) -> dict:
        with self._lock:
            self._last_error = str(message)
        return {"ok": False, "error": str(message)}
