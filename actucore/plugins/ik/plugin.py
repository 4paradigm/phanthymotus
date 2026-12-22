"""通用逆运动学（IK）卡片：末端单点/连续序列 → 下游驱动 servo 关节位置指令流。

设计契约：
- 输出标准 `motus.control/1`（`mode: "joint_position"`, `format: "control/joint"`），
  直接复用现有驱动的 `servo` 卡片与 `ControlSink` 安全检查链。
- 支持两种控制来源：
  1. MCP 动作：`solve` / `solve_sequence`（纯求解不动真机）、`move_to`（单点 SE(3)
     细分平滑到位）、`execute_sequence`（批量末端位姿序列连续执行，fail-closed）。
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
from .solver import (
    DAMPING_BASE,
    DAMPING_SINGULAR,
    IKSolver,
    KinematicsError,
    MAX_ITERATIONS,
    NULLSPACE_GAIN,
    POSITION_TOLERANCE,
    ROTATION_TOLERANCE,
    validate_pose,
)
from .trajectory import (
    DEFAULT_ANCHOR_DRIFT,
    DEFAULT_MAX_JOINT_JUMP,
    DEFAULT_MAX_POS_STEP,
    DEFAULT_MAX_ROT_STEP,
    StreamTracker,
    solve_point_path,
    solve_sequence,
)

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/ik/cmd"
DEFAULT_POSE_TOPIC = "/actucore/ik/eef_pose"
DEFAULT_POSE_RATE_HZ = 5.0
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


def _resolve_arm_slice(descriptor: dict, arm_group: str) -> tuple[dict | None, str]:
    """从下游 motus.control/1 descriptor 解析活跃机械臂关节段与限位。"""
    dof = int(descriptor.get("dof") or 0)
    if dof <= 0:
        return None, f"下游 descriptor.dof 无效：{dof}"

    joint_names = list(descriptor.get("joint_names") or [])
    if len(joint_names) != dof:
        return None, (
            f"下游 descriptor.joint_names 长度（{len(joint_names)}）"
            f"与 dof（{dof}）不一致"
        )

    limits = descriptor.get("limits") or {}
    lower = limits.get("lower")
    upper = limits.get("upper")
    max_vel = limits.get("max_velocity")
    max_delta = limits.get("max_delta_per_step")

    groups = descriptor.get("groups") or []
    offset, count = 0, dof
    selected_name = ""
    if arm_group:
        if not groups:
            return None, f"配置指定了 arm_group={arm_group!r}，但下游 descriptor 未声明 groups"
        matched = [g for g in groups if isinstance(g, dict) and g.get("name") == arm_group]
        if not matched:
            avail = [g.get("name") for g in groups if isinstance(g, dict)]
            return None, f"下游 descriptor.groups 中不存在 {arm_group!r}（可选：{avail}）"
        g = matched[0]
        offset = int(g.get("offset", 0))
        count = int(g.get("count", 0))
        selected_name = arm_group
    elif groups:
        # 未指定 arm_group 时，若只有一个角度（rad）段则自动选中，否则要求显式指定
        rad_groups = [
            g for g in groups
            if isinstance(g, dict) and str(g.get("unit") or "").lower() in ("rad", "deg", "")
            and not g.get("advisory")
        ]
        if len(rad_groups) == 1:
            offset = int(rad_groups[0].get("offset", 0))
            count = int(rad_groups[0].get("count", 0))
            selected_name = str(rad_groups[0].get("name") or "")
        elif len(rad_groups) > 1:
            names = [g.get("name") for g in rad_groups]
            return None, (
                f"下游包含多个机械臂关节段（{names}），请在卡片配置中指定 arm_group"
            )

    if count <= 0 or offset < 0 or offset + count > dof:
        return None, f"无效的关节段范围：offset={offset}, count={count}, dof={dof}"

    sl = slice(offset, offset + count)
    return {
        "dof": dof,
        "offset": offset,
        "count": count,
        "group_name": selected_name,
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
    }, ""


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

        self._descriptor: dict = {}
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

        # 待下发的定频关节轨迹队列（move_to / execute_sequence）
        self._queue: list[tuple[float, ...]] = []
        self._queue_index = 0
        self._queue_obs_ms = 0

        # 实时观测（由 ROS 订阅回调更新）
        self._joint_state: list[float] | None = None
        self._joint_state_ms = 0
        self._stream_eef_pose: tuple[float, ...] | None = None
        self._stream_eef_ms = 0
        self._stream_eef_seq = 0
        self._last_stream_eef_seq = 0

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
        return [{
            "name": "ik",
            "type": "processor",
            "multiInstance": False,
            "description": (
                "通用机械臂逆运动学（IK）卡片：支持末端单点与连续位姿序列求解，"
                "输出 motus.control/1 关节位置流到现有驱动 servo 卡片"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start", "stop", "info", "config",
                            "get_pose", "solve", "solve_sequence",
                            "move_to", "execute_sequence", "interrupt",
                        ],
                    },
                    "joints": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选关节角列表（用于 get_pose 离线正解查询；缺省使用当前实时关节角）",
                    },
                    "pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "目标末端位姿 [x, y, z, qx, qy, qz, qw]（米 + 单位四元数）",
                    },
                    "poses": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "目标末端位姿序列，每项为 [x, y, z, qx, qy, qz, qw]",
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
                        "params": [],
                        "description": "查询当前末端 7 维位姿 [x,y,z,qx,qy,qz,qw] 及可达工作空间摘要（不动真机）",
                    },
                    "solve": {
                        "params": ["pose", "seed"],
                        "description": "单点逆解查询（只计算返回关节角与残差，不动真机）",
                    },
                    "solve_sequence": {
                        "params": ["poses", "seed"],
                        "description": "连续位姿序列逆解查询（返回完整连续关节轨迹，不动真机）",
                    },
                    "move_to": {
                        "params": ["pose"],
                        "description": "平滑插值并将机械臂末端移动到指定 7 维位姿",
                    },
                    "execute_sequence": {
                        "params": ["poses"],
                        "description": "连续执行一组末端位姿序列（任意点不收敛或跳变则整条拒收）",
                    },
                    "interrupt": {
                        "params": [],
                        "description": "立即停止当前轨迹下发并保持",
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
                    "urdf_path": {"type": "string", "default": "", "scope": "shared"},
                    "tip_link": {"type": "string", "default": "", "scope": "shared"},
                    "base_link": {"type": "string", "default": "", "scope": "shared"},
                    "arm_group": {"type": "string", "default": "", "scope": "instance"},
                    "topic": {"type": "string", "default": DEFAULT_TOPIC, "scope": "instance"},
                    "pose_topic": {"type": "string", "default": DEFAULT_POSE_TOPIC, "scope": "instance"},
                    "pose_rate_hz": {"type": "number", "default": DEFAULT_POSE_RATE_HZ, "scope": "instance"},
                    "rate_hz": {"type": "number", "scope": "instance"},
                    "priority": {"type": "integer", "default": 50, "scope": "instance"},
                    "max_pos_step_m": {"type": "number", "default": DEFAULT_MAX_POS_STEP, "scope": "shared"},
                    "max_rot_step_rad": {"type": "number", "default": DEFAULT_MAX_ROT_STEP, "scope": "shared"},
                    "max_joint_jump_rad": {"type": "number", "default": DEFAULT_MAX_JOINT_JUMP, "scope": "shared"},
                    "position_tolerance_m": {"type": "number", "default": POSITION_TOLERANCE, "scope": "shared"},
                    "rotation_tolerance_rad": {"type": "number", "default": ROTATION_TOLERANCE, "scope": "shared"},
                    "damping": {"type": "number", "default": DAMPING_BASE, "scope": "shared"},
                    "damping_singular": {"type": "number", "default": DAMPING_SINGULAR, "scope": "shared"},
                    "nullspace_gain": {"type": "number", "default": NULLSPACE_GAIN, "scope": "shared"},
                    "max_iterations": {"type": "integer", "default": MAX_ITERATIONS, "scope": "shared"},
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
                    "format": "data/json",
                    "desc": "当前末端位姿与可达范围摘要（FK）",
                },
            ],
            "topic_in": [
                {"format": "state/joint", "desc": "实时关节状态（seed 与实测锚点）"},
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
        if action == "solve":
            return self._solve_action(args)
        if action == "solve_sequence":
            return self._solve_sequence_action(args)
        if action == "move_to":
            return self._move_to_action(args)
        if action == "execute_sequence":
            return self._execute_sequence_action(args)
        if action == "interrupt":
            return self._interrupt()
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

    def _build_solver(self, *, urdf_xml: str | None = None, arm_slice: dict | None = None) -> IKSolver:
        tip_link = str(self._cfg.get("tip_link") or "").strip()
        if not tip_link:
            raise KinematicsError("未配置 tip_link（请在 config 中指定末端 link 名称）")
        base_link = str(self._cfg.get("base_link") or "").strip() or (
            str(self._descriptor.get("frame") or "").strip() or None
        )
        xml_text = urdf_xml or self._cfg.get("urdf_xml") or None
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

        joint_names = (arm_slice or {}).get("joint_names") or self._cfg.get("joint_names") or None
        lower = (arm_slice or {}).get("lower")
        upper = (arm_slice or {}).get("upper")

        return IKSolver(
            urdf_xml=xml_text,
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

        # 1. 解析并校验下游关节段
        arm_group = str(self._cfg.get("arm_group") or "").strip()
        arm_slice, slice_err = _resolve_arm_slice(descriptor, arm_group)
        if slice_err or arm_slice is None:
            return self._error(slice_err or "无法解析下游关节空间")

        # 2. 用通用 control_stream.negotiate 核对动作空间、总维度和频率
        capabilities = {
            "control_mode": "joint_position",
            "action_dim": arm_slice["dof"],
            "control_hz": self._cfg.get("rate_hz") or (descriptor.get("rate") or {}).get("expected_hz") or 30.0,
        }
        problems = negotiate.check(capabilities, descriptor, label="IK 卡片")
        if problems:
            return self._error("与下游动作空间不匹配：" + "；".join(problems))

        # 3. 校验输入话题（禁止相对路径）
        topics, topic_err = _collect_input_topics(args)
        if topic_err:
            return self._error(topic_err)

        # 4. 构建运动学求解器与流式跟踪器
        rate_hz = negotiate.effective_rate(capabilities, descriptor, self._cfg.get("rate_hz"))
        ttl_ms = negotiate.ttl_ms(rate_hz, descriptor)

        prev_descriptor = self._descriptor
        self._descriptor = dict(descriptor)
        try:
            solver = self._build_solver(
                urdf_xml=args.get("urdf_xml"),
                arm_slice=arm_slice,
            )
        except KinematicsError as exc:
            self._descriptor = prev_descriptor
            return self._error(f"初始化 IK 求解器失败：{exc}")

        tracker = StreamTracker(
            solver,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            max_delta_per_step=arm_slice["max_delta"],
            anchor_drift=float(self._cfg.get("anchor_drift_rad", DEFAULT_ANCHOR_DRIFT)),
        )

        # 先清理旧实例（锁外）
        self._stop()

        with self._lock:
            self._descriptor = dict(descriptor)
            self._arm_slice = arm_slice
            self._solver = solver
            self._tracker = tracker
            self._rate_hz = rate_hz
            self._ttl_ms = ttl_ms
            self._seq = 0
            self._published = 0
            self._reject_count = 0
            self._last_reject_reason = ""
            self._last_error = ""
            self._queue = []
            self._queue_index = 0

        # 5. 建立 ROS 节点、发布器、订阅器，最后再挂到 executor
        try:
            self._open_ros(topics)
        except Exception as exc:      # noqa: BLE001
            self._stop()
            return self._error(f"启动 ROS 节点失败：{exc}")

        with self._lock:
            self._running = True

        return {
            "state": "running",
            "topic": self._topic,
            "rate_hz": self._rate_hz,
            "ttl_ms": self._ttl_ms,
            "base_link": solver.base_link,
            "tip_link": solver.tip_link,
            "joint_names": list(solver.joint_names),
            "dof": arm_slice["dof"],
            "arm_group": arm_slice["group_name"],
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
            self._node = None
            self._publisher = None
            self._pose_publisher = None
            self._timer = None
            self._subscriptions = []
            self._running = False
            self._queue = []
            self._queue_index = 0
            if self._tracker is not None:
                self._tracker.reset()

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

    def _interrupt(self) -> dict:
        with self._lock:
            self._queue = []
            self._queue_index = 0
            if self._tracker is not None:
                self._tracker.reset()
        with self._obs_lock:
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
            "anchor_drift_rad", "resource",
        }
        with self._lock:
            for k, v in args.items():
                if k in allowed and v is not None:
                    self._cfg[k] = v
                    updated[k] = v
            if "topic" in updated:
                self._topic = str(self._cfg["topic"])
            if "pose_topic" in updated:
                self._pose_topic = str(self._cfg["pose_topic"])
            if "pose_rate_hz" in updated:
                self._pose_rate_hz = float(self._cfg["pose_rate_hz"])
        return {"status": "ok", "updated": updated}

    def _current_pose_payload(self, solver: IKSolver, *, explicit_joints=None, extra_joints=None) -> dict | None:
        if explicit_joints is not None:
            arm_q = [float(v) for v in explicit_joints]
            stamp_ms = int(time.time() * 1000)
        else:
            with self._obs_lock:
                state = list(self._joint_state) if self._joint_state is not None else None
                stamp_ms = self._joint_state_ms or int(time.time() * 1000)
            if state is None:
                return None
            offset = int(self._arm_slice.get("offset", 0))
            count = int(self._arm_slice.get("count", solver.dof))
            if len(state) < offset + count:
                return None
            arm_q = [float(v) for v in state[offset:offset + count]]
        pose = solver.forward(arm_q, extra_joints=extra_joints)
        return {
            "frame": solver.base_link,
            "tip_link": solver.tip_link,
            "pose": list(pose),
            "joints": arm_q,
            "joint_names": list(solver.joint_names),
            "workspace": solver.workspace_summary(extra_joints=extra_joints),
            "stamp_ms": stamp_ms,
        }

    def _info(self) -> dict:
        with self._lock:
            solver = self._solver
            payload = {
                "state": "running" if self._running else "idle",
                "topic": self._topic,
                "pose_topic": self._pose_topic,
                "rate_hz": self._rate_hz,
                "ttl_ms": self._ttl_ms,
                "published": self._published,
                "reject_count": self._reject_count,
                "last_reject_reason": self._last_reject_reason,
                "error": self._last_error,
                "queue_remaining": max(0, len(self._queue) - self._queue_index),
                "base_link": solver.base_link if solver else "",
                "tip_link": solver.tip_link if solver else str(self._cfg.get("tip_link") or ""),
                "joint_names": list(solver.joint_names) if solver else [],
            }
        if solver is not None:
            payload["workspace"] = solver.workspace_summary()
            try:
                cur = self._current_pose_payload(solver)
            except KinematicsError:
                cur = None
            if cur is not None:
                payload["current_pose"] = cur["pose"]
        return payload

    def _get_pose_action(self, args: dict) -> dict:
        solver, err = self._ensure_solver(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        try:
            data = self._current_pose_payload(
                solver,
                explicit_joints=args.get("joints"),
                extra_joints=args.get("extra_joints"),
            )
        except KinematicsError as exc:
            return self._error(str(exc))
        if data is None:
            return self._error("尚未收到实时关节状态（state/joint），且未传入 joints 参数")
        return {"ok": True, **data}

    # ── 求解与执行动作 ───────────────────────────────────────────────────────

    def _ensure_solver(self, args: dict) -> tuple[IKSolver | None, str]:
        with self._lock:
            if self._solver is not None:
                return self._solver, ""
        try:
            solver = self._build_solver(urdf_xml=args.get("urdf_xml"))
            return solver, ""
        except KinematicsError as exc:
            return None, str(exc)

    def _current_arm_seed(self, solver: IKSolver, explicit_seed=None) -> tuple[tuple[float, ...] | None, str]:
        if explicit_seed is not None:
            if not isinstance(explicit_seed, (list, tuple)) or len(explicit_seed) != solver.dof:
                return None, f"seed 长度必须为 {solver.dof}"
            return tuple(float(v) for v in explicit_seed), ""
        with self._obs_lock:
            state = list(self._joint_state) if self._joint_state is not None else None
        if state is not None:
            offset = int(self._arm_slice.get("offset", 0))
            count = int(self._arm_slice.get("count", solver.dof))
            if len(state) >= offset + count:
                return tuple(float(v) for v in state[offset:offset + count]), ""
        # 纯离线求解未接 state/joint 时，允许以限位中点为默认 seed；在线控臂由调用方检查
        return tuple(
            0.0 if (not math.isfinite(lo) or not math.isfinite(hi)) else 0.5 * (lo + hi)
            for lo, hi in zip(solver.lower, solver.upper)
        ), ""

    def _has_live_joint_state(self) -> bool:
        with self._obs_lock:
            return self._joint_state is not None

    def _solve_action(self, args: dict) -> dict:
        solver, err = self._ensure_solver(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        pose = args.get("pose")
        if pose is None:
            return self._error("缺少必填参数 pose")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"))
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")
        try:
            res = solver.solve(pose, seed, extra_joints=args.get("extra_joints"))
        except KinematicsError as exc:
            return self._error(str(exc))
        return {
            "ok": res.converged,
            "converged": res.converged,
            "joints": list(res.joints),
            "joint_names": list(solver.joint_names),
            "position_error_m": res.position_error_m,
            "rotation_error_rad": res.rotation_error_rad,
            "iterations": res.iterations,
            "manipulability": res.manipulability,
        }

    def _solve_sequence_action(self, args: dict) -> dict:
        solver, err = self._ensure_solver(args)
        if err or solver is None:
            return self._error(err or "求解器未初始化")
        poses = args.get("poses")
        if not isinstance(poses, list) or not poses:
            return self._error("缺少必填参数 poses（非空位姿列表）")
        seed, seed_err = self._current_arm_seed(solver, args.get("seed"))
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        max_vel = self._arm_slice.get("max_velocity") or [1.0] * solver.dof
        seq = solve_sequence(
            solver,
            poses,
            seed,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            rate_hz=self._rate_hz,
            max_velocity=max_vel,
            extra_joints=args.get("extra_joints"),
            connect_from_current=bool(args.get("connect_from_current", True)),
        )
        if not seq.ok:
            return {
                "ok": False,
                "error": seq.reason,
                "failed_index": seq.failed_index,
                "max_position_error_m": seq.max_position_error_m,
                "max_rotation_error_rad": seq.max_rotation_error_rad,
                "max_joint_step_rad": seq.max_joint_step_rad,
            }
        return {
            "ok": True,
            "joint_names": list(solver.joint_names),
            "waypoints": [list(q) for q in seq.waypoints],
            "trajectory": [list(q) for q in seq.trajectory],
            "rate_hz": self._rate_hz,
            "max_position_error_m": seq.max_position_error_m,
            "max_rotation_error_rad": seq.max_rotation_error_rad,
            "max_joint_step_rad": seq.max_joint_step_rad,
        }

    def _move_to_action(self, args: dict) -> dict:
        if not self._running or self._solver is None:
            return self._error("IK 卡片尚未启动，无法执行 move_to")
        pose = args.get("pose")
        if pose is None:
            return self._error("缺少必填参数 pose")
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划 move_to")
        seed, seed_err = self._current_arm_seed(self._solver, args.get("seed"))
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        seq = solve_point_path(
            self._solver,
            pose,
            seed,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            rate_hz=self._rate_hz,
            max_velocity=self._arm_slice.get("max_velocity"),
            extra_joints=args.get("extra_joints"),
        )
        if not seq.ok:
            return self._error(seq.reason)

        now_ms = int(time.time() * 1000)
        with self._lock:
            self._queue = list(seq.trajectory)
            self._queue_index = 0
            self._queue_obs_ms = self._joint_state_ms or now_ms
        return {
            "ok": True,
            "accepted": True,
            "steps": len(seq.trajectory),
            "duration_s": round(len(seq.trajectory) / self._rate_hz, 3),
            "max_position_error_m": seq.max_position_error_m,
            "max_rotation_error_rad": seq.max_rotation_error_rad,
            "max_joint_step_rad": seq.max_joint_step_rad,
        }

    def _execute_sequence_action(self, args: dict) -> dict:
        if not self._running or self._solver is None:
            return self._error("IK 卡片尚未启动，无法执行 execute_sequence")
        poses = args.get("poses")
        if not isinstance(poses, list) or not poses:
            return self._error("缺少必填参数 poses（非空位姿列表）")
        if args.get("seed") is None and not self._has_live_joint_state():
            return self._error("尚未收到实时关节状态（state/joint），拒绝盲目规划序列")
        seed, seed_err = self._current_arm_seed(self._solver, args.get("seed"))
        if seed_err or seed is None:
            return self._error(seed_err or "无效的 seed")

        seq = solve_sequence(
            self._solver,
            poses,
            seed,
            max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
            max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
            max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
            rate_hz=self._rate_hz,
            max_velocity=self._arm_slice.get("max_velocity"),
            extra_joints=args.get("extra_joints"),
            connect_from_current=bool(args.get("connect_from_current", True)),
        )
        if not seq.ok:
            return {
                "ok": False,
                "error": seq.reason,
                "failed_index": seq.failed_index,
                "max_position_error_m": seq.max_position_error_m,
                "max_rotation_error_rad": seq.max_rotation_error_rad,
                "max_joint_step_rad": seq.max_joint_step_rad,
            }

        now_ms = int(time.time() * 1000)
        with self._lock:
            self._queue = list(seq.trajectory)
            self._queue_index = 0
            self._queue_obs_ms = self._joint_state_ms or now_ms
        return {
            "ok": True,
            "accepted": True,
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
                stamp_ms = int(payload.get("obs_stamp_ms") or payload.get("stamp_ms") or now_ms)
                with self._obs_lock:
                    self._stream_eef_pose = pose
                    self._stream_eef_ms = stamp_ms
                    self._stream_eef_seq += 1
            return

        # 2. 实时关节状态（state/joint）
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
            stamp_ms = int(payload.get("stamp_ms") or now_ms)
            with self._obs_lock:
                self._joint_state = parsed
                self._joint_state_ms = stamp_ms

    def _assemble_full_command(self, arm_joints: tuple[float, ...]) -> list[float]:
        """将活跃臂关节角填回下游完整的 dof 向量（非 IK 段保持当前实测或安全中位）。"""
        dof = int(self._arm_slice.get("dof", len(arm_joints)))
        offset = int(self._arm_slice.get("offset", 0))
        count = int(self._arm_slice.get("count", len(arm_joints)))

        with self._obs_lock:
            state = list(self._joint_state) if self._joint_state is not None else None

        if state is not None and len(state) >= dof:
            full = list(state[:dof])
        else:
            all_lo = self._arm_slice.get("all_lower")
            all_hi = self._arm_slice.get("all_upper")
            if all_lo and all_hi:
                full = [
                    0.0 if (not math.isfinite(lo) or not math.isfinite(hi)) else 0.5 * (lo + hi)
                    for lo, hi in zip(all_lo, all_hi)
                ]
            else:
                full = [0.0] * dof

        full[offset:offset + count] = [float(v) for v in arm_joints]
        return full

    def next_command(self) -> dict | None:
        """产出下一拍 motus.control/1 指令字典；无可发指令或求解失败返回 None（静默）。"""
        if not self._running or self._solver is None:
            return None

        now_ms = int(time.time() * 1000)
        arm_joints: tuple[float, ...] | None = None
        obs_ms = now_ms

        # 优先消费队列轨迹（move_to / execute_sequence）
        with self._lock:
            if self._queue_index < len(self._queue):
                arm_joints = self._queue[self._queue_index]
                self._queue_index += 1
                # 队列中每拍以当前观测时间戳（或发布时刻）作为新鲜基准
                obs_ms = now_ms
                if self._queue_index >= len(self._queue):
                    self._queue = []
                    self._queue_index = 0

        # 否则处理在线流式 control/eef
        if arm_joints is None:
            with self._obs_lock:
                has_new = (
                    self._stream_eef_pose is not None
                    and self._stream_eef_seq != self._last_stream_eef_seq
                )
                target_pose = self._stream_eef_pose if has_new else None
                eef_ms = self._stream_eef_ms
                eef_seq = self._stream_eef_seq
                live_state = list(self._joint_state) if self._joint_state is not None else None

            if target_pose is None or self._tracker is None:
                return None

            offset = int(self._arm_slice.get("offset", 0))
            count = int(self._arm_slice.get("count", self._solver.dof))
            if live_state is None or len(live_state) < offset + count:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "在线流模式缺少实时关节状态（state/joint），静默保持"
                return None

            measured_arm = live_state[offset:offset + count]
            solved, reason = self._tracker.step(target_pose, measured_arm)
            with self._obs_lock:
                self._last_stream_eef_seq = eef_seq
            if solved is None:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = reason
                return None
            arm_joints = solved
            obs_ms = eef_ms or now_ms

        full_values = self._assemble_full_command(arm_joints)
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._published += 1

        return build_message(
            seq=seq,
            values=full_values,
            mode="joint_position",
            dof=len(full_values),
            source="actucore:ik",
            stamp_ms=now_ms,
            obs_stamp_ms=obs_ms,
            ttl_ms=self._ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
        )

    def _publish_pose_status(self):
        pose_pub = self._pose_publisher
        solver = self._solver
        if pose_pub is None or solver is None or self._pose_rate_hz <= 0:
            return
        now = time.monotonic()
        if self._last_pose_pub_mono and (now - self._last_pose_pub_mono) < (1.0 / self._pose_rate_hz):
            return
        try:
            data = self._current_pose_payload(solver)
        except KinematicsError:
            return
        if data is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(data, separators=(",", ":"))
        pose_pub.publish(msg)
        self._last_pose_pub_mono = now

    def _tick(self):
        publisher = self._publisher
        if publisher is None or not self._running:
            return
        self._publish_pose_status()
        cmd = self.next_command()
        if cmd is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(cmd, separators=(",", ":"))
        publisher.publish(msg)

    def _error(self, message: str) -> dict:
        with self._lock:
            self._last_error = str(message)
        return {"ok": False, "error": str(message)}
