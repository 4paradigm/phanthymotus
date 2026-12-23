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

import json
import logging
import math
import threading
import time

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
DEFAULT_POSE_RATE_HZ = 15.0
URDF_FETCH_TIMEOUT_S = 3.0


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


def _make_slice(descriptor: dict, dof: int, joint_names: list, offset: int, count: int, name: str, tip_link: str = "") -> dict:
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
        "tip_link": tip_link,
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
    selected: list[tuple[int, int, str, str]] = []
    if arm_group:
        if not groups:
            return [], f"配置指定了 arm_group={arm_group!r}，但下游 descriptor 未声明 groups"
        matched = [g for g in groups if isinstance(g, dict) and g.get("name") == arm_group]
        if not matched:
            avail = [g.get("name") for g in groups if isinstance(g, dict)]
            return [], f"下游 descriptor.groups 中不存在 {arm_group!r}（可选：{avail}）"
        g = matched[0]
        selected.append((int(g.get("offset", 0)), int(g.get("count", 0)), arm_group, str(g.get("tip_link") or "")))
    elif groups:
        # 留空时自动选中全部机械臂段（角度单位、非 advisory、自由度 >= 3，跳过夹爪和 2-DoF 头部）
        rad_groups = [
            g for g in groups
            if isinstance(g, dict)
            and str(g.get("unit") or "").lower() in ("rad", "deg", "")
            and not g.get("advisory")
        ]
        arm_groups = [g for g in rad_groups if int(g.get("count", 0)) >= 3] or rad_groups
        for idx, g in enumerate(arm_groups):
            name = str(g.get("name") or f"arm_{idx}")
            selected.append((int(g.get("offset", 0)), int(g.get("count", 0)), name, str(g.get("tip_link") or "")))
    else:
        selected.append((0, dof, "default", ""))

    slices: list[dict] = []
    for offset, count, name, tip_link in selected:
        if count <= 0 or offset < 0 or offset + count > dof:
            return [], f"无效的关节段范围：name={name!r}, offset={offset}, count={count}, dof={dof}"
        slices.append(_make_slice(descriptor, dof, joint_names, offset, count, name, tip_link))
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
        self._tracker_lock = threading.Lock()

        self._descriptor: dict = {}
        self._arm_slices: dict[str, dict] = {}
        self._solvers: dict[str, IKSolver] = {}
        self._trackers: dict[str, StreamTracker] = {}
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
        self._rate_hz = 30.0
        self._ttl_ms = 100
        self._seq = 0
        self._published = 0
        self._reject_count = 0
        self._last_reject_reason = ""
        self._last_error = ""

        # 待下发的按臂独立定频关节轨迹队列（支持双臂同步并发执行）
        self._queues: dict[str, list[tuple[float, ...]]] = {}
        self._queue_indices: dict[str, int] = {}
        self._queue_events: dict[str, tuple[threading.Event, list[str]]] = {}

        # 实时观测（由 ROS 订阅回调更新）
        self._joint_state: list[float] | None = None
        self._joint_state_ms = 0
        self._joint_state_recv_ms = 0
        self._full_joint_map: dict[str, float] = {}
        self._stream_eef_pose: tuple[float, ...] | None = None
        self._stream_eef_arm: str = ""
        self._stream_eef_ms = 0
        self._stream_eef_obs_ms = 0
        self._stream_eef_recv_ms = 0
        self._stream_eef_ttl_ms = 250
        self._stream_eef_seq = 0
        self._last_stream_eef_seq = 0
        self._stream_scene: dict | None = None
        self._stream_scene_recv_ms = 0
        self._arm_link_sets: dict[str, set[str]] = {}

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
                "通用机械臂逆运动学（IK）卡片：支持 3 维仅位置 [x,y,z] 或 7 维完整位姿 "
                "[x,y,z,qx,qy,qz,qw] 的单点与连续序列求解，支持双臂并发执行；"
                "移动前建议先无参调用 get_pose 查看全部机械臂名称、当前末端位姿与可达范围。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start", "stop", "info", "config",
                            "get_pose", "move_to", "move_by", "move_arc", "move_joints",
                            "execute_sequence", "interrupt",
                        ],
                    },
                    "joints": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选关节角列表（用于 get_pose 离线正解查询；缺省使用当前实时关节角）",
                    },
                    "arm": arm_prop,
                    "pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": (
                            "目标末端位姿：3 维 [x,y,z]（仅约束位置，不限手腕朝向，推荐用于抬手/平举/伸手）"
                            "或 7 维 [x,y,z,qx,qy,qz,qw]（ROS 约定 qw 在最后，无旋转为 [0,0,0,1]，切勿写成 [qw,qx,qy,qz]）"
                        ),
                    },
                    "poses": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": (
                            "目标末端位姿序列，每项为 3 维 [x,y,z] 或 7 维 [x,y,z,qx,qy,qz,qw]"
                            "（注意 qw 在最后，无旋转为 [0,0,0,1]）"
                        ),
                    },
                    "dx": {"type": "number", "description": "相对当前末端的前后位移增量（米，+X 向前）"},
                    "dy": {"type": "number", "description": "相对当前末端的左右位移增量（米，+Y 向左）"},
                    "dz": {"type": "number", "description": "相对当前末端的上下位移增量（米，+Z 向上）"},
                    "droll": {"type": "number", "description": "相对当前末端的绕 X 轴旋转增量（弧度）"},
                    "dpitch": {"type": "number", "description": "相对当前末端的绕 Y 轴旋转增量（弧度）"},
                    "dyaw": {"type": "number", "description": "相对当前末端的绕 Z 轴旋转增量（弧度）"},
                    "keep_orientation": {
                        "type": "boolean",
                        "description": "move_by 仅平移时是否锁定当前手腕姿态（默认 false，自由适配姿态更易收敛）",
                    },
                    "seed": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选初值关节角（缺省使用当前实时关节角）",
                    },
                    "extra_joints": {
                        "type": "object",
                        "description": "链上非活跃关节的当前角度映射（如腰部关节）",
                    },
                    "connect_from_current": {
                        "type": "boolean",
                        "description": "序列执行时是否先从当前末端平滑过渡到序列首点（默认 true）",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "linear", "joint"],
                        "description": "move_to 规划模式：auto（默认，优先笛卡尔直线 MoveL，遇奇异或自碰自动切关节空间 MoveJ）、linear（严格直线 MoveL）、joint（大跨度关节空间 MoveJ）",
                    },
                    "elbow_pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选肘部目标 3D 位置 [x,y,z]（米，仅在 7-DoF 等冗余臂零空间生效：不破坏末端精度，将肘部拉向该方向，如敬礼时将肘部往肩外侧抬平）",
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
                        "description": "move_arc 画圆所在平面：yz（默认，身前竖直画布）、xy（水平桌面）、xz（侧面竖直面）",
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
                        "description": "move_arc 三点定弧途经点 [x,y,z]（与 target 配合，从当前末端经 via 弧线到达 target）",
                    },
                    "target": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "move_arc 三点定弧终点 [x,y,z]",
                    },
                    "arms": {
                        "type": "object",
                        "description": (
                            "多臂同步目标字典（推荐用于双臂同时运动，一次调用即可同拍同步起跑并做双臂互碰联合预检）："
                            "move_to 时为 {\"arm_l\": [x,y,z], \"arm_r\": [x,y,z]}；"
                            "execute_sequence 时为 {\"arm_l\": [[...],...], \"arm_r\": [[...],...]}；"
                            "move_arc 时为 {\"arm_l\": {\"center\":[...],\"radius\":0.1}, \"arm_r\": {...}}；"
                            "move_joints 时为 {\"arm_l\": {\"deltas_deg\": {...}}, \"arm_r\": {\"targets_deg\": {...}}}"
                        ),
                    },
                    "targets_deg": {
                        "type": ["object", "array"],
                        "description": "move_joints 绝对目标关节角（单位：度）。支持按关节名字典（如 {\"joint_4\": -90}，未列关节保持当前角）或完整自由度数组",
                    },
                    "deltas_deg": {
                        "type": ["object", "array"],
                        "description": "move_joints 相对关节角增量（单位：度）。支持按关节名字典（如 {\"joint_7\": 30} 仅微调手腕 30°）或完整自由度数组",
                    },
                    "targets": {
                        "type": ["object", "array"],
                        "description": "move_joints 绝对目标关节角（单位：弧度，支持字典或完整自由度数组）",
                    },
                    "deltas": {
                        "type": ["object", "array"],
                        "description": "move_joints 相对关节角增量（单位：弧度，支持字典或完整自由度数组）",
                    },
                    "sync_duration": {
                        "type": "boolean",
                        "description": "多臂同步（传 arms）时是否将各臂轨迹自动对齐到同一运动时长、同起同落（默认 true；传 false 则各臂按自身最快速度独立完成）",
                    },
                    "wait": {
                        "type": "boolean",
                        "description": "move_to / move_by / move_arc / move_joints / execute_sequence 是否等待轨迹下发完成后再返回（默认 true，防止连续调用中途互相打断；双臂并发或流式控制可传 false）",
                    },
                    "input_topic": {"type": "string"},
                    "input_topics": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "control_interface": {"type": "object"},
                    "urdf_xml": {"type": "string"},
                },
                "required": ["action"],
                "x-action-params": {
                    "get_pose": {
                        "params": ["arm", "joints"],
                        "description": "移动前建议先无参调用：一次性获取全部可用机械臂名称、当前末端位姿及工作空间（不动真机）；传入 joints 可离线计算指定关节角的正向运动学",
                    },
                    "move_to": {
                        "params": ["pose", "arm", "arms", "mode", "elbow_pose", "sync_duration", "wait"],
                        "description": "先做逆解与全程自碰撞预检，通过后 S 曲线平滑一步到位移动到 3 维 [x,y,z] 或 7 维位姿（失败不动真机，默认 mode=auto 优先直线 MoveL、遇奇异/自碰自动切关节空间 MoveJ，也可显式指定 linear/joint）；需要控制整臂姿态风格（如抬肘敬礼）时可额外传 elbow_pose=[x,y,z] 在零空间引导肘部位置；双臂同步传 arms={\"arm_l\": ..., \"arm_r\": ...}（默认 sync_duration=true 同起同落）；大范围动作（如平举/高举/放下）直接用 get_pose 返回的 recommended_poses_m（如 down_rest 自然下垂；注意坐标原点在 base_link 而非地面，下垂时 z 可为负值），勿把 z=0 当最低点，也勿拆成多次 move_by",
                    },
                    "move_by": {
                        "params": ["arm", "dx", "dy", "dz", "droll", "dpitch", "dyaw", "keep_orientation", "wait"],
                        "description": "仅用于小幅局部微调（米/弧度，+X前/+Y左/+Z上，内部先预检后执行，默认等播完返回）；大跨度目标请直接一次调用 move_to",
                    },
                    "move_arc": {
                        "params": ["arm", "center", "radius", "plane", "angle_deg", "start_angle_deg", "via", "target", "arms", "sync_duration", "wait"],
                        "description": "标准圆弧/整圆轨迹（MoveC，自动按 2cm 弧长采样并做自碰撞与 S 曲线平滑，勿用 execute_sequence 手算圆周点）：画圆/半圆传 center+radius（可选 plane 默认 yz 身前平面、angle_deg 默认 360）；绕障三点弧传 via+target；双臂同步画圆传 arms",
                    },
                    "move_joints": {
                        "params": ["arm", "targets_deg", "deltas_deg", "targets", "deltas", "arms", "sync_duration", "wait"],
                        "description": "直接按关节角（推荐用度：targets_deg 绝对角 / deltas_deg 相对增量，支持只改单个或几个关节，如微调手腕/肘部/肩部）做 S 曲线平滑运动，自动做关节限位与全程自碰撞预检；关节名与合法角度范围可先通过 get_pose 的 joints_deg / joint_limits_deg 查看；双臂同步传 arms",
                    },
                    "execute_sequence": {
                        "params": ["poses", "arm", "arms", "sync_duration", "wait"],
                        "description": "先做全序列逆解与全程自碰撞预检，通过后单次连续平滑执行一组 3 维或 7 维位姿序列（失败不动真机，默认等播完并返回 end_pose）；ROS REP-103 坐标系 +X前/-X后、+Y左/-Y右、+Z上/-Z下，身前画图/摆动应在 Y-Z 平面（固定 x，变化 y 左右和 z 上下，勿把 x 当左右）；画折线/字母只需传关键顶点（如 V 仅需 3 点、方形 5 点），内部已自动按 2cm 直线插值并做拐角平滑；双臂同步直接传 arms={\"arm_l\": [...], \"arm_r\": [...]}",
                    },
                    "interrupt": {
                        "params": ["arm"],
                        "description": "立即停止当前轨迹下发并保持（不传 arm 停止全部臂）",
                    },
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
            return None
        args = args or {}
        action = args.get("action")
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
        if action == "interrupt":
            return self._interrupt(args)
        return self._error(f"未知动作：{action!r}")

    # ── 生命周期 ─────────────────────────────────────────────────────────────

    def _fetch_urdf_from_topic(self, urdf_topic: str, timeout_s: float = URDF_FETCH_TIMEOUT_S) -> str:
        """从驱动侧 TRANSIENT_LOCAL ROS 2 话题一次性拉取 URDF XML。"""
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
        ignore_cfg_tip: bool = False,
    ) -> IKSolver:
        if urdf_xml is None and urdf_path is None:
            urdf_xml, urdf_path = self._resolve_urdf_xml()
        base_link = str(self._cfg.get("base_link") or "").strip() or (
            str(self._descriptor.get("frame") or "").strip() or None
        )
        joint_names = (arm_slice or {}).get("joint_names") or self._cfg.get("joint_names") or None
        lower = (arm_slice or {}).get("lower")
        upper = (arm_slice or {}).get("upper")

        # tip_link 优先级：用户手填（仅单臂场景生效） > descriptor.groups[].tip_link > URDF 自动推导
        cfg_tip = "" if ignore_cfg_tip else str(self._cfg.get("tip_link") or "").strip()
        slice_tip = str((arm_slice or {}).get("tip_link") or "").strip()
        tip_link = cfg_tip or slice_tip or None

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
        raw_ttl = negotiate.ttl_ms(rate_hz, descriptor)
        watchdog_ms = int((descriptor.get("rate") or {}).get("watchdog_ms") or 0)
        # Cross-container DDS + socket-bridge latency on Jetson regularly reaches 65-80 ms;
        # keep ttl_ms >= 150 ms (strictly below watchdog_ms when declared) so valid 30 Hz
        # frames are not dropped at 68 ms and falsely trigger watchdog holds.
        if watchdog_ms > 0:
            ttl_ms = min(max(raw_ttl, 150), max(raw_ttl, watchdog_ms - 20))
        else:
            ttl_ms = max(raw_ttl, 150)

        prev_descriptor = self._descriptor
        self._descriptor = dict(descriptor)
        try:
            xml_text, urdf_path = self._resolve_urdf_xml(args.get("urdf_xml"))
            urdf_for_col = xml_text
            if urdf_for_col is None and urdf_path:
                with open(urdf_path, "r", encoding="utf-8") as fh:
                    urdf_for_col = fh.read()
            solvers: dict[str, IKSolver] = {}
            trackers: dict[str, StreamTracker] = {}
            slices_map: dict[str, dict] = {}
            # 多臂自动加载时，仅当配置显式限定单条 arm_group 才用全局 tip_link 覆盖
            for sl in arm_slices:
                arm_name = sl["group_name"]
                solver = self._build_solver(
                    urdf_xml=xml_text,
                    urdf_path=urdf_path,
                    arm_slice=sl,
                    ignore_cfg_tip=(len(arm_slices) > 1 and not arm_group),
                )
                solvers[arm_name] = solver
                slices_map[arm_name] = sl
                # 预留 15% 定时抖动裕量：真实 30 Hz ROS 回调周期常落在 28~33 ms，
                # 按 1.0× max_velocity / rate_hz 满载步进时轻微提前到达就会被下游 ControlSink 判超速拒收。
                vel_delta = [
                    max(1e-4, float(v) / max(rate_hz, 1.0))
                    for v in sl["max_velocity"]
                ]
                raw_delta = (
                    [min(float(a), float(b)) for a, b in zip(sl["max_delta"], vel_delta)]
                    if sl["max_delta"] is not None
                    else vel_delta
                )
                stream_max_delta = [d * 0.85 for d in raw_delta]
                trackers[arm_name] = StreamTracker(
                    solver,
                    max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
                    max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
                    max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
                    max_delta_per_step=stream_max_delta,
                    anchor_drift=float(self._cfg.get("anchor_drift_rad", DEFAULT_ANCHOR_DRIFT)),
                )
            tool_envelopes = self._resolve_tool_envelopes(solvers, args.get("eef_profile"))
            collision_checker = (
                SelfCollisionChecker(
                    urdf_for_col,
                    arm_link_radius_m=float(self._cfg.get("arm_link_radius_m", DEFAULT_ARM_LINK_RADIUS_M)),
                    body_link_radius_m=float(self._cfg.get("body_link_radius_m", DEFAULT_BODY_LINK_RADIUS_M)),
                    safety_margin_m=float(self._cfg.get("collision_margin_m", DEFAULT_SAFETY_MARGIN_M)),
                    tool_envelopes=tool_envelopes,
                )
                if urdf_for_col and bool(self._cfg.get("self_collision_check", True))
                else None
            )
        except (KinematicsError, OSError, ValueError, TypeError) as exc:
            self._descriptor = prev_descriptor
            return self._error(f"初始化 IK 求解器失败：{exc}")

        default_arm = arm_slices[0]["group_name"]

        # 先清理旧实例（锁外）
        self._stop()

        with self._lock:
            self._descriptor = dict(descriptor)
            self._arm_slices = slices_map
            self._solvers = solvers
            self._trackers = trackers
            self._collision_checker = collision_checker
            self._default_arm = default_arm
            self._arm_slice = slices_map[default_arm]
            self._solver = solvers[default_arm]
            self._tracker = trackers[default_arm]
            self._rate_hz = rate_hz
            self._ttl_ms = ttl_ms
            self._seq = 0
            self._published = 0
            self._reject_count = 0
            self._last_reject_reason = ""
            self._last_error = ""
            self._queues = {}
            self._queue_indices = {}

        # 5. 建立 ROS 节点、发布器、订阅器，最后再挂到 executor
        try:
            self._open_ros(topics)
        except Exception as exc:      # noqa: BLE001
            self._stop()
            return self._error(f"启动 ROS 节点失败：{exc}")

        with self._lock:
            self._running = True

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
            for ev, box in self._queue_events.values():
                box[0] = "interrupted"
                ev.set()
            self._queue_events = {}
            self._arm_link_sets = {}
            trackers_to_reset = list(self._trackers.values())
        with self._obs_lock:
            self._stream_scene = None
            self._stream_scene_recv_ms = 0
        with self._tracker_lock:
            for tr in trackers_to_reset:
                tr.reset()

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

    def _interrupt(self, args: dict | None = None) -> dict:
        raw_arm = str((args or {}).get("arm") or "").strip()
        trackers_to_reset: list[StreamTracker] = []
        resolved_arm = ""
        with self._lock:
            if raw_arm:
                if raw_arm in self._solvers:
                    resolved_arm = raw_arm
                else:
                    aliased = self._match_arm_alias(raw_arm, list(self._solvers))
                    if aliased is not None:
                        resolved_arm = aliased
            if resolved_arm and resolved_arm in self._solvers:
                self._queues.pop(resolved_arm, None)
                self._queue_indices.pop(resolved_arm, None)
                item = self._queue_events.pop(resolved_arm, None)
                if item is not None:
                    item[1][0] = "interrupted"
                    item[0].set()
                if resolved_arm in self._trackers:
                    trackers_to_reset.append(self._trackers[resolved_arm])
            else:
                self._queues = {}
                self._queue_indices = {}
                for ev, box in self._queue_events.values():
                    box[0] = "interrupted"
                    ev.set()
                self._queue_events = {}
                trackers_to_reset.extend(self._trackers.values())
            default_arm = self._default_arm
            available_arms = list(self._solvers)
        with self._tracker_lock:
            for tr in trackers_to_reset:
                tr.reset()
        with self._obs_lock:
            clear_stream = not resolved_arm
            if not clear_stream and self._stream_eef_pose is not None:
                s_arm = self._stream_eef_arm
                if not s_arm:
                    clear_stream = (resolved_arm == default_arm)
                elif s_arm == resolved_arm:
                    clear_stream = True
                else:
                    s_alias = self._match_arm_alias(s_arm, available_arms)
                    clear_stream = (s_alias == resolved_arm)
            if clear_stream:
                self._stream_eef_pose = None
                self._last_stream_eef_seq = self._stream_eef_seq
        return {"state": "running" if self._running else "idle", "interrupted": True}

    def _config(self, args: dict) -> dict:
        updated = {}
        allowed = {
            "urdf_path", "urdf_xml", "tip_link", "base_link", "arm_group",
            "topic", "pose_topic", "pose_rate_hz", "rate_hz", "priority", "max_pos_step_m", "max_rot_step_rad",
            "max_joint_jump_rad", "position_tolerance_m", "rotation_tolerance_rad",
            "damping", "damping_singular", "nullspace_gain", "max_iterations",
            "anchor_drift_rad", "resource", "tool_tcp_offset", "tool_envelope_radius_m",
            "tool_envelopes",
        }
        positive_floats = {
            "pose_rate_hz", "rate_hz", "max_pos_step_m", "max_rot_step_rad",
            "max_joint_jump_rad", "position_tolerance_m", "rotation_tolerance_rad",
            "damping", "damping_singular", "anchor_drift_rad",
        }
        validated: dict = {}
        for k, v in (args or {}).items():
            if k not in allowed or v is None:
                continue
            if k in ("topic", "pose_topic"):
                s = str(v).strip()
                if not s.startswith("/"):
                    return self._error(f"{k} 必须是以 '/' 开头的绝对 ROS 话题路径，收到 {v!r}")
                validated[k] = s
            elif k in positive_floats:
                if type(v) is bool:
                    return self._error(f"{k} 不接受布尔值")
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    return self._error(f"{k} 必须为正有限数值，收到 {v!r}")
                if not math.isfinite(fv) or fv <= 0.0:
                    return self._error(f"{k} 必须为正有限数值，收到 {v!r}")
                validated[k] = fv
            elif k in ("max_iterations", "priority"):
                if type(v) is bool:
                    return self._error(f"{k} 不接受布尔值")
                try:
                    iv = int(v)
                except (TypeError, ValueError):
                    return self._error(f"{k} 必须为整数，收到 {v!r}")
                if k == "max_iterations" and iv <= 0:
                    return self._error(f"max_iterations 必须 > 0，收到 {v!r}")
                validated[k] = iv
            else:
                validated[k] = v

        with self._lock:
            if self._running and any(k in validated for k in ("topic", "pose_topic")):
                return self._error("ik 运行中禁止修改 topic / pose_topic，请先 stop 后再配置")
            for k, v in validated.items():
                self._cfg[k] = v
                updated[k] = v
            if "topic" in updated:
                self._topic = str(self._cfg["topic"])
            if "pose_topic" in updated:
                self._pose_topic = str(self._cfg["pose_topic"])
            if "pose_rate_hz" in updated:
                self._pose_rate_hz = float(self._cfg["pose_rate_hz"])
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
                        return "", None, {}, f"未知的臂段 {arm_name!r}（可选：{list(self._solvers)}）"
                return arm_name, self._solvers[arm_name], self._arm_slices[arm_name], ""
        try:
            solver = self._build_solver(urdf_xml=(args or {}).get("urdf_xml"))
            return requested or "default", solver, {}, ""
        except KinematicsError as exc:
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
        if explicit_joints is not None:
            arm_q = [float(v) for v in explicit_joints]
            stamp_ms = int(time.time() * 1000)
        else:
            with self._obs_lock:
                state = list(self._joint_state) if self._joint_state is not None else None
                stamp_ms = self._joint_state_ms or int(time.time() * 1000)
            if state is None:
                return None
            sl = arm_slice if arm_slice is not None else self._arm_slice
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", solver.dof))
            if len(state) < offset + count:
                return None
            arm_q = [float(v) for v in state[offset:offset + count]]
        merged_extra = self._merged_extra_joints(extra_joints)
        pose = solver.forward(arm_q, extra_joints=merged_extra)
        if not include_workspace:
            return {
                "frame": solver.base_link,
                "tip_link": solver.tip_link,
                "pose": list(pose),
                "joints": arm_q,
                "joint_names": list(solver.joint_names),
                "stamp_ms": stamp_ms,
            }
        workspace = solver.workspace_summary(extra_joints=merged_extra)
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
        return {
            "frame": solver.base_link,
            "tip_link": solver.tip_link,
            "pose": list(pose),
            "reach_ratio": reach_ratio,
            "joints": arm_q,
            "joints_deg": joints_deg,
            "joint_names": list(solver.joint_names),
            "joint_limits_deg": joint_limits_deg,
            "workspace": workspace,
            "stamp_ms": stamp_ms,
        }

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
        """面向画布上游（如 armnavi / vla）声明本卡片接受的 control/eef 动作空间。

        必须在卡片尚未 start 时也能回答（agent-core 在启动上游卡片前就会调 info()
        拿下游 control_interface 做协商）。启动后会用实测 URDF 工作空间与帧名刷新。
        """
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
            # 留出适当安全余量，多臂时取全部臂的并集包络（避免左臂范围挡住右臂指令）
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
                "state": "running" if self._running else "idle",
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
        try:
            data = self._current_pose_payload(
                solver,
                arm_slice=arm_slice,
                explicit_joints=args.get("joints"),
                extra_joints=args.get("extra_joints"),
            )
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
        if state is not None:
            sl = arm_slice if arm_slice is not None else self._arm_slice
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", solver.dof))
            if len(state) >= offset + count:
                return tuple(float(v) for v in state[offset:offset + count]), ""
        return tuple(
            0.0 if (not math.isfinite(lo) or not math.isfinite(hi)) else 0.5 * (lo + hi)
            for lo, hi in zip(solver.lower, solver.upper)
        ), ""

    def _enqueue_and_maybe_wait(
        self,
        arm_name: str,
        trajectory: tuple[tuple[float, ...], ...],
        *,
        wait: bool = True,
    ) -> dict:
        """入队一条机械臂轨迹；在线定时器运行时默认阻塞等待播完（可被 interrupt 立刻唤醒）。"""
        ev = threading.Event()
        box = ["completed"]
        with self._lock:
            prev = self._queue_events.pop(arm_name, None)
            if prev is not None:
                prev[1][0] = "preempted"
                prev[0].set()
            self._queues[arm_name] = list(trajectory)
            self._queue_indices[arm_name] = 0
            self._queue_events[arm_name] = (ev, box)
            has_live_timer = self._timer is not None

        if wait and has_live_timer and trajectory:
            duration_s = len(trajectory) / max(1.0, self._rate_hz)
            finished = ev.wait(timeout=duration_s + 2.0)
            status = box[0] if finished else "timeout"
            return {
                "completed": status == "completed",
                "interrupted": status in ("interrupted", "preempted"),
                "status": status,
            }
        return {}

    def _enqueue_multi_and_maybe_wait(
        self,
        arm_trajectories: dict[str, tuple[tuple[float, ...], ...]],
        *,
        wait: bool = True,
    ) -> dict:
        """原子化同时入队多臂轨迹，保证同拍同步起跑；在线模式下默认等待全部臂播完。"""
        events: list[tuple[str, threading.Event, list[str]]] = []
        max_len = max((len(t) for t in arm_trajectories.values()), default=0)
        with self._lock:
            for arm_name, trajectory in arm_trajectories.items():
                prev = self._queue_events.pop(arm_name, None)
                if prev is not None:
                    prev[1][0] = "preempted"
                    prev[0].set()
                ev = threading.Event()
                box = ["completed"]
                self._queues[arm_name] = list(trajectory)
                self._queue_indices[arm_name] = 0
                self._queue_events[arm_name] = (ev, box)
                events.append((arm_name, ev, box))
            has_live_timer = self._timer is not None

        if wait and has_live_timer and max_len > 0:
            deadline = time.monotonic() + (max_len / max(1.0, self._rate_hz)) + 2.0
            statuses: dict[str, str] = {}
            for arm_name, ev, box in events:
                remaining = max(0.0, deadline - time.monotonic())
                finished = ev.wait(timeout=remaining)
                statuses[arm_name] = box[0] if finished else "timeout"
            all_completed = all(st == "completed" for st in statuses.values())
            any_interrupted = any(st in ("interrupted", "preempted") for st in statuses.values())
            status = "completed" if all_completed else ("interrupted" if any_interrupted else "timeout")
            return {
                "completed": all_completed,
                "interrupted": any_interrupted,
                "status": status,
            }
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

        stride = max(1, max_len // 60)
        indices = list(range(0, max_len, stride))
        if indices[-1] != max_len - 1:
            indices.append(max_len - 1)

        min_clear = math.inf
        for idx in indices:
            jmap = dict(base_jmap)
            for _, (solver, traj) in arm_plans.items():
                if not traj:
                    continue
                q = traj[min(idx, len(traj) - 1)]
                for n, v in zip(solver.joint_names, q):
                    jmap[n] = float(v)
            res = self._collision_checker.check(jmap)
            if res.min_clearance_m < min_clear:
                min_clear = res.min_clearance_m
            if res.colliding:
                return False, res.min_clearance_m, f"同步双臂轨迹第 {idx} 步{res.reason}"
        return True, min_clear, ""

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
    ):
        """统一规划 move_to（支持 linear=MoveL、joint=MoveJ、auto=优先 MoveL 自动回退 MoveJ）。"""
        mode_key = str(mode or "auto").strip().lower()
        if mode_key not in ("auto", "linear", "joint"):
            return None, mode_key, f"mode 仅支持 auto / linear / joint，收到 {mode!r}"

        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        max_rot_step = float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP))
        max_joint_jump = float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP))
        max_vel = self._effective_queue_max_vel(arm_slice)
        extra = self._merged_extra_joints(extra)

        def _try_linear():
            seq = solve_point_path(
                solver, pose, seed,
                max_pos_step=max_pos_step,
                max_rot_step=max_rot_step,
                max_joint_jump=max_joint_jump,
                rate_hz=self._rate_hz,
                max_velocity=max_vel,
                extra_joints=extra,
                elbow_pose=elbow_pose,
            )
            if not seq.ok:
                return None, seq.reason
            if check_single_collision:
                col_ok, _, col_reason = self._check_trajectory_collision(
                    arm_name, seq.trajectory, solver=solver, extra_joints=extra
                )
                if not col_ok:
                    return None, col_reason
            return seq, ""

        def _try_joint():
            seq = solve_joint_space_point(
                solver, pose, seed,
                rate_hz=self._rate_hz,
                max_velocity=max_vel,
                extra_joints=extra,
                elbow_pose=elbow_pose,
            )
            if not seq.ok:
                return None, seq.reason
            if check_single_collision:
                col_ok, _, col_reason = self._check_trajectory_collision(
                    arm_name, seq.trajectory, solver=solver, extra_joints=extra
                )
                if not col_ok:
                    return None, col_reason
            return seq, ""

        if mode_key == "linear":
            seq, err = _try_linear()
            return seq, "linear", err
        if mode_key == "joint":
            seq, err = _try_joint()
            return seq, "joint", err

        # auto: 优先直线 MoveL，遇中间奇异/自碰自动回退 MoveJ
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
    ) -> dict[str, tuple[tuple[float, ...], ...]]:
        """将多臂轨迹按最长一臂的时长对齐，使各臂同起同落（保持各自速度上限与拐角平滑）。"""
        max_len = max((len(traj) for _, _, _, traj in arm_plans.values()), default=0)
        if max_len <= 1 or len(arm_plans) <= 1:
            return {name: traj for name, (_, _, _, traj) in arm_plans.items()}
        target_duration_s = (max_len - 1) / max(1.0, self._rate_hz)
        synced: dict[str, tuple[tuple[float, ...], ...]] = {}
        for name, (solver, arm_slice, waypoints, traj) in arm_plans.items():
            if len(traj) < max_len and len(waypoints) >= 2:
                vel = arm_slice.get("max_velocity") or [1.0] * solver.dof
                new_traj = resample_joint_trajectory(
                    list(waypoints),
                    rate_hz=self._rate_hz,
                    max_velocity=vel,
                    min_duration_s=target_duration_s,
                    smooth_passes=DEFAULT_SMOOTH_PASSES if len(waypoints) > 2 else 0,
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
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划多臂运动")

        max_pos_step = float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP))
        max_rot_step = float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP))
        max_joint_jump = float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP))
        extra = args.get("extra_joints")
        connect_from_current = bool(args.get("connect_from_current", True))
        mode = str(args.get("mode") or "auto")
        sync_duration = bool(args.get("sync_duration", True))

        planned_raw: dict[str, tuple[IKSolver, dict, tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]] = {}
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

            used_mode = "linear"
            if is_arc:
                if not isinstance(target_spec, dict):
                    return self._error(f"arms[{raw_arm!r}] 必须为圆弧参数字典（center+radius 或 via+target）")
                arc_pts, arc_err = self._build_arc_waypoints(solver, seed, target_spec, extra=extra)
                if arc_err or not arc_pts:
                    return self._error(f"{arm_name} 圆弧参数无效：{arc_err}")
                seq = solve_sequence(
                    solver,
                    arc_pts,
                    seed,
                    max_pos_step=max_pos_step,
                    max_rot_step=max_rot_step,
                    max_joint_jump=max_joint_jump,
                    rate_hz=self._rate_hz,
                    max_velocity=self._effective_queue_max_vel(arm_slice),
                    extra_joints=self._merged_extra_joints(extra),
                    connect_from_current=True,
                )
                used_mode = "arc"
            elif is_sequence:
                if not isinstance(target_spec, list) or not target_spec:
                    return self._error(f"arms[{raw_arm!r}] 必须为非空位姿列表")
                seq = solve_sequence(
                    solver,
                    target_spec,
                    seed,
                    max_pos_step=max_pos_step,
                    max_rot_step=max_rot_step,
                    max_joint_jump=max_joint_jump,
                    rate_hz=self._rate_hz,
                    max_velocity=self._effective_queue_max_vel(arm_slice),
                    extra_joints=self._merged_extra_joints(extra),
                    connect_from_current=connect_from_current,
                )
            else:
                seq, used_mode, plan_err = self._plan_move_to(
                    arm_name, solver, arm_slice, target_spec, seed,
                    mode=mode, extra=extra, check_single_collision=False,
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
            synced_trajs = self._sync_arm_trajectories(planned_raw)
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

        wait_meta = self._enqueue_multi_and_maybe_wait(
            {name: traj for name, (_, traj) in planned.items()},
            wait=bool(args.get("wait", True)),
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

    def _merged_extra_joints(self, explicit_extra: dict[str, float] | None = None) -> dict[str, float] | None:
        """Merge live non-active full-body joints (e.g. waist/torso) with optional explicit overrides."""
        with self._obs_lock:
            base = dict(self._full_joint_map) if self._full_joint_map else {}
        if isinstance(explicit_extra, dict) and explicit_extra:
            base.update({str(k): float(v) for k, v in explicit_extra.items()})
        return base if base else None

    def _effective_queue_max_vel(self, arm_slice: dict | None) -> list[float] | None:
        """Apply both max_velocity and max_delta_per_step * rate_hz with a 15% ROS timer jitter margin."""
        if not arm_slice:
            return None
        raw_vel = arm_slice.get("max_velocity")
        raw_delta = arm_slice.get("max_delta")
        rate_hz = max(1.0, float(self._rate_hz))
        if raw_vel is not None and raw_delta is not None:
            return [
                max(1e-3, 0.85 * min(float(v), float(d) * rate_hz))
                for v, d in zip(raw_vel, raw_delta)
            ]
        if raw_vel is not None:
            return [max(1e-3, 0.85 * float(v)) for v in raw_vel]
        if raw_delta is not None:
            return [max(1e-3, 0.85 * float(d) * rate_hz) for d in raw_delta]
        return None

    @staticmethod
    def _safe_int_ms(raw, fallback: int) -> int:
        if raw is None or type(raw) is bool:
            return fallback
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return fallback
        if not math.isfinite(fv) or fv <= 0:
            return fallback
        return int(fv)

    def _build_joint_map(
        self,
        arm_name: str,
        arm_joints,
        *,
        solver: IKSolver,
        extra_joints: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """组装全机关节角字典用于自碰撞检测（包含其它臂的实时/在途状态）。"""
        jmap: dict[str, float] = {}
        all_names = list(self._descriptor.get("joint_names") or [])
        with self._obs_lock:
            if self._full_joint_map:
                jmap.update(self._full_joint_map)
            state = list(self._joint_state) if self._joint_state is not None else None
        if state is not None and len(state) >= len(all_names):
            for n, v in zip(all_names, state):
                jmap[n] = float(v)
        # 若另一只手正在执行队列轨迹，同步考虑其在途目标位置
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
                jmap[str(n)] = float(v)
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
        """对整条关节轨迹逐帧做自碰撞检测。返回 (ok, min_clearance_m, reason)。"""
        checker = self._collision_checker
        if checker is None or not trajectory:
            return True, math.inf, ""
        min_clear = math.inf
        for step_idx, q in enumerate(trajectory):
            jmap = self._build_joint_map(arm_name, q, solver=solver, extra_joints=extra_joints)
            col = checker.check(jmap)
            if col.min_clearance_m < min_clear:
                min_clear = col.min_clearance_m
            if col.colliding:
                return False, col.min_clearance_m, f"第 {step_idx} 步{col.reason}"
        return True, min_clear, ""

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
        )
        if seq is None:
            return self._error(plan_err)

        wait_meta = self._enqueue_and_maybe_wait(
            arm_name, seq.trajectory, wait=bool(args.get("wait", True))
        )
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

        extra = self._merged_extra_joints(args.get("extra_joints"))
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
            max_velocity=self._effective_queue_max_vel(arm_slice),
            extra_joints=extra,
            connect_from_current=True,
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

        wait_meta = self._enqueue_and_maybe_wait(
            arm_name, seq.trajectory, wait=bool(args.get("wait", True))
        )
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
        extra = args.get("extra_joints")
        wait = bool(args.get("wait", True))

        if isinstance(args.get("arms"), dict):
            arms_spec = args["arms"]
            if not arms_spec:
                return self._error("arms 参数不能为空字典")
            if args.get("seed") is None and not self._has_live_joint_state():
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
                vel = self._effective_queue_max_vel(arm_slice) or [1.0] * solver.dof
                waypoints = (seed, target_q)
                traj = tuple(resample_joint_trajectory(
                    list(waypoints),
                    rate_hz=self._rate_hz,
                    max_velocity=vel,
                    min_duration_s=DEFAULT_MIN_DURATION_S,
                ))
                planned_raw[arm_name] = (solver, arm_slice, waypoints, traj)
                end_q = traj[-1] if traj else target_q
                end_xyz = [round(float(v), 4) for v in solver.forward(end_q, extra_joints=self._merged_extra_joints(extra))[:3]]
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
                synced_trajs = self._sync_arm_trajectories(planned_raw)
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
            wait_meta = self._enqueue_multi_and_maybe_wait(
                {name: traj for name, (_, traj) in planned.items()},
                wait=wait,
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

        vel = self._effective_queue_max_vel(arm_slice) or [1.0] * solver.dof
        traj = tuple(resample_joint_trajectory(
            [seed, target_q],
            rate_hz=self._rate_hz,
            max_velocity=vel,
            min_duration_s=DEFAULT_MIN_DURATION_S,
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

        wait_meta = self._enqueue_and_maybe_wait(arm_name, traj, wait=wait)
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

        delta = args.get("delta")
        try:
            if isinstance(delta, (list, tuple)) and len(delta) in (3, 6):
                dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
                if len(delta) == 6:
                    droll, dpitch, dyaw = float(delta[3]), float(delta[4]), float(delta[5])
                else:
                    droll = float(args.get("droll") or 0.0)
                    dpitch = float(args.get("dpitch") or 0.0)
                    dyaw = float(args.get("dyaw") or 0.0)
            else:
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

        extra = self._merged_extra_joints(args.get("extra_joints"))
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
            max_velocity=self._effective_queue_max_vel(arm_slice),
            extra_joints=extra,
        )
        if not seq.ok:
            return self._error(seq.reason)
        col_ok, _, col_reason = self._check_trajectory_collision(
            arm_name, seq.trajectory, solver=solver, extra_joints=extra
        )
        if not col_ok:
            return self._error(col_reason)

        wait_meta = self._enqueue_and_maybe_wait(
            arm_name, seq.trajectory, wait=bool(args.get("wait", True))
        )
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
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划序列")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"), arm_slice, arm_name=arm_name)
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        extra_seq = self._merged_extra_joints(args.get("extra_joints"))
        seq = solve_sequence(
            solver,
            poses,
            seed,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            rate_hz=self._rate_hz,
            max_velocity=self._effective_queue_max_vel(arm_slice),
            extra_joints=extra_seq,
            connect_from_current=bool(args.get("connect_from_current", True)),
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

        wait_meta = self._enqueue_and_maybe_wait(
            arm_name, seq.trajectory, wait=bool(args.get("wait", True))
        )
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

        now_ms = int(time.time() * 1000)
        schema = str(payload.get("schema") or "")
        mode = str(payload.get("mode") or "")

        # 1. 在线末端位姿流（motus.control/1 eef_pose 或显式 pose 字段）
        if (schema == "motus.control/1" and mode == "eef_pose") or "pose" in payload:
            raw_pose = payload.get("pose") if "pose" in payload else payload.get("values")
            if isinstance(raw_pose, list) and len(raw_pose) >= 7:
                try:
                    pose = validate_pose(raw_pose[:7])
                except KinematicsError as exc:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = str(exc)
                    return
                raw_cmd_stamp = payload.get("stamp_ms")
                raw_obs_stamp = payload.get("obs_stamp_ms")
                stamp_ms = self._safe_int_ms(raw_cmd_stamp, self._safe_int_ms(raw_obs_stamp, now_ms))
                upstream_obs_ms = self._safe_int_ms(raw_obs_stamp, 0)
                raw_ttl = payload.get("ttl_ms")
                ttl_ms = (
                    int(raw_ttl)
                    if type(raw_ttl) is not bool and isinstance(raw_ttl, (int, float)) and math.isfinite(float(raw_ttl)) and raw_ttl > 0
                    else 250
                )
                target_arm = str(payload.get("arm") or "").strip()
                raw_scene = payload.get("scene")
                valid_scene = raw_scene if isinstance(raw_scene, dict) and (raw_scene.get("table") or raw_scene.get("obstacles")) else None
                with self._obs_lock:
                    self._stream_eef_pose = pose
                    self._stream_eef_arm = target_arm
                    self._stream_eef_ms = stamp_ms
                    self._stream_eef_obs_ms = upstream_obs_ms
                    self._stream_eef_recv_ms = now_ms
                    self._stream_eef_ttl_ms = max(120, min(1000, ttl_ms))
                    self._stream_eef_seq += 1
                    if valid_scene is not None:
                        self._stream_scene = valid_scene
                        self._stream_scene_recv_ms = now_ms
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
                    return
                if not math.isfinite(fv):
                    return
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
                if not all(n in name_map for n in target_names):
                    return
                aligned = [name_map[n] for n in target_names]
            else:
                aligned = list(name_map.values())
            stamp_ms = self._safe_int_ms(
                payload.get("stamp_ms"),
                self._safe_int_ms(payload.get("timestamp_ms"), now_ms),
            )
            with self._obs_lock:
                self._full_joint_map = name_map
                self._joint_state = aligned
                self._joint_state_ms = stamp_ms
                self._joint_state_recv_ms = now_ms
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
            stamp_ms = self._safe_int_ms(
                payload.get("stamp_ms"),
                self._safe_int_ms(payload.get("timestamp_ms"), now_ms),
            )
            with self._obs_lock:
                self._joint_state = parsed
                self._joint_state_ms = stamp_ms
                self._joint_state_recv_ms = now_ms

    def _assemble_full_command(self, arm_updates: dict[str, tuple[float, ...]]) -> list[float]:
        """将一条或多条活跃臂的关节角合并填回下游完整 dof 向量（其余保持实测值）。"""
        ref_sl = self._arm_slice or next(iter(self._arm_slices.values()), {})
        dof = int(ref_sl.get("dof", sum(len(v) for v in arm_updates.values())))

        with self._obs_lock:
            state = list(self._joint_state) if self._joint_state is not None else None

        if state is not None and len(state) >= dof:
            full = list(state[:dof])
        else:
            all_lo = ref_sl.get("all_lower")
            all_hi = ref_sl.get("all_upper")
            if all_lo and all_hi:
                full = [
                    0.0 if (not math.isfinite(lo) or not math.isfinite(hi)) else 0.5 * (lo + hi)
                    for lo, hi in zip(all_lo, all_hi)
                ]
            else:
                full = [0.0] * dof

        for arm_name, joints in arm_updates.items():
            sl = self._arm_slices.get(arm_name) or ref_sl
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", len(joints)))
            full[offset:offset + count] = [float(v) for v in joints]
        return full

    def next_command(self) -> dict | None:
        """产出下一拍 motus.control/1 指令字典；无可发指令或求解失败返回 None（静默）。"""
        if not self._running or not self._solvers:
            return None

        now_ms = int(time.time() * 1000)
        arm_updates: dict[str, tuple[float, ...]] = {}
        obs_ms = now_ms

        # 1. 合并消费所有活跃臂的轨迹队列（支持双臂同步并发执行）
        with self._lock:
            finished: list[str] = []
            for arm_name, traj in list(self._queues.items()):
                idx = self._queue_indices.get(arm_name, 0)
                if idx < len(traj):
                    arm_updates[arm_name] = traj[idx]
                    idx += 1
                    self._queue_indices[arm_name] = idx
                    if idx >= len(traj):
                        finished.append(arm_name)
                else:
                    finished.append(arm_name)
            for arm_name in finished:
                self._queues.pop(arm_name, None)
                self._queue_indices.pop(arm_name, None)
                item = self._queue_events.pop(arm_name, None)
                if item is not None:
                    item[1][0] = "completed"
                    item[0].set()

        # 2. 若无队列任务，处理在线流式 control/eef
        if not arm_updates:
            with self._obs_lock:
                has_new = (
                    self._stream_eef_pose is not None
                    and self._stream_eef_seq != self._last_stream_eef_seq
                )
                stream_fresh = (
                    self._stream_eef_pose is not None
                    and self._stream_eef_recv_ms > 0
                    and (now_ms - self._stream_eef_recv_ms) <= max(250, self._stream_eef_ttl_ms * 2)
                )
                # Never execute an expired control/eef frame even if `has_new` is True
                # (e.g. arrived before/during a queued move_to that finished seconds later).
                if has_new and not stream_fresh:
                    self._last_stream_eef_seq = self._stream_eef_seq
                    target_pose = None
                    requested_arm = ""
                else:
                    target_pose = self._stream_eef_pose if stream_fresh else None
                    requested_arm = self._stream_eef_arm if stream_fresh else ""
                eef_ms = self._stream_eef_ms
                eef_seq = self._stream_eef_seq
                live_state = list(self._joint_state) if self._joint_state is not None else None
                live_state_ms = self._joint_state_ms
                live_state_recv_ms = self._joint_state_recv_ms
                stream_extra = dict(self._full_joint_map) if self._full_joint_map else None
                scene_fresh = (
                    self._stream_scene is not None
                    and self._stream_scene_recv_ms > 0
                    and (now_ms - self._stream_scene_recv_ms) <= 2500
                )
                active_scene = dict(self._stream_scene) if scene_fresh else None

            if target_pose is None or not self._solvers:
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
                        with self._lock:
                            self._reject_count += 1
                            self._last_reject_reason = f"在线流指定了未知臂段 {requested_arm!r}"
                        return None
            solver = self._solvers.get(arm_name)
            tracker = self._trackers.get(arm_name)
            arm_slice = self._arm_slices.get(arm_name) or self._arm_slice
            if solver is None or tracker is None:
                return None

            offset = int(arm_slice.get("offset", 0))
            count = int(arm_slice.get("count", solver.dof))
            if live_state is None or len(live_state) < offset + count:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "在线流模式缺少实时关节状态（sensor/skeleton），静默保持"
                return None

            # Fail closed when live joint feedback is stale so IK never solves from a frozen seed.
            joint_max_age_ms = int((self._descriptor.get("rate") or {}).get("max_obs_age_ms") or 300)
            recv_stale = live_state_recv_ms > 0 and (now_ms - live_state_recv_ms) > joint_max_age_ms
            # Also check source stamp age when it shares wall-clock epoch with now_ms (within 1 day).
            src_same_epoch = live_state_ms > 0 and abs(now_ms - live_state_ms) < 86_400_000
            src_stale = src_same_epoch and (now_ms - live_state_ms) > joint_max_age_ms
            if recv_stale or src_stale:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = (
                        f"在线流实时关节状态已过期（超过 {joint_max_age_ms} ms，fail-closed），静默保持"
                    )
                return None

            measured_arm = live_state[offset:offset + count]
            arm_links = self._arm_link_sets.get(arm_name)
            if arm_links is None and self._collision_checker is not None:
                arm_links = self._collision_checker.arm_links_for_joints(
                    solver.joint_names, solver.tip_link
                )
                self._arm_link_sets[arm_name] = arm_links
            measured_jmap = (
                self._build_joint_map(arm_name, tuple(measured_arm), solver=solver, extra_joints=stream_extra)
                if (self._collision_checker is not None and active_scene is not None)
                else None
            )

            def _accept_collision_free(cand_q: tuple[float, ...]) -> tuple[bool, str]:
                if self._collision_checker is None:
                    return True, ""
                jmap = self._build_joint_map(arm_name, cand_q, solver=solver, extra_joints=stream_extra)
                col = (
                    self._collision_checker.check(jmap, active_links=arm_links)
                    if isinstance(self._collision_checker, SelfCollisionChecker)
                    else self._collision_checker.check(jmap)
                )
                if col.colliding:
                    return False, col.reason
                if active_scene is not None:
                    scene_frame = str(active_scene.get("frame") or "").strip()
                    if not scene_frame or scene_frame == solver.base_link:
                        env_col = self._collision_checker.check_environment(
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
                # while the arm is still converging toward the active target_pose.
                if not has_new:
                    cur_q = tracker.last_q if tracker.last_q is not None else measured_arm
                    cur_pose = solver.forward(cur_q, extra_joints=stream_extra)
                    p_err = math.sqrt(sum((cur_pose[i] - target_pose[i]) ** 2 for i in range(3)))
                    q_dot = abs(sum(cur_pose[3 + i] * target_pose[3 + i] for i in range(4)))
                    r_err = 2.0 * math.acos(max(0.0, min(1.0, q_dot)))
                    if p_err <= 1e-3 and r_err <= 5e-3:
                        return None

                solved, reason = tracker.step(
                    target_pose,
                    measured_arm,
                    extra_joints=stream_extra,
                    accept_fn=_accept_collision_free,
                )
            with self._obs_lock:
                self._last_stream_eef_seq = eef_seq
            if solved is None:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = reason
                return None
            arm_updates[arm_name] = solved
            # Report the OLDEST live IK-input stamp (joint feedback vs control/eef command stamp)
            # so downstream ControlSink (300 ms max_obs_age_ms) catches stale joint feedback or
            # stale control/eef relay frames. Note: armnavi's upstream vision obs_stamp_ms (which
            # has its own 1500 ms perception freshness gate in armnavi) is tracked in
            # `_stream_eef_obs_ms` / `info().upstream_obs_age_ms` rather than forwarded verbatim
            # here, so slow 1-2 Hz VOP frames don't falsely trip the 300 ms joint-servo ControlSink;
            # callers that only send `obs_stamp_ms` without `stamp_ms` still flow through `eef_ms`.
            stamps = [s for s in (live_state_ms, eef_ms) if s and s > 0]
            obs_ms = min(now_ms, min(stamps)) if stamps else now_ms

        full_values = self._assemble_full_command(arm_updates)
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._published += 1

        # Stamp generation time AFTER solving so downstream ttl_ms measures transport age
        # rather than pre-solve compute time, while `obs_stamp_ms` stays anchored to the
        # actual input observation timestamps (`live_state_ms` / `eef_ms`).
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
            # Guard against InvalidHandle when stop() destroys the node mid-tick.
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
