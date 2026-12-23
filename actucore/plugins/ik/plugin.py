"""通用逆运动学（IK）卡片：末端单点/连续序列 → 下游驱动 servo 关节位置指令流。

设计契约：
- 输出标准 `motus.control/1`（`mode: "joint_position"`, `format: "control/joint"`），
  直接复用现有驱动的 `servo` 卡片与 `ControlSink` 安全检查链。
- 支持两种控制来源：
  1. MCP 动作：`get_pose`（查询当前末端位姿与工作空间）、`move_to`（单点 SE(3) / 3D 平滑到位）、
     `move_by`（相对位移/角度微调）、`move_arc`（圆弧/整圆）、`move_joints`（关节角直控）、
     `execute_sequence`（批量/循环序列执行）、`stop_motion`（平滑停止）与 `interrupt`（系统急停钩子）；
     所有执行动作均先完成逆解与全程自碰撞预检，通过后才入队下发（fail-closed）。
  2. 在线流式输入：画布接入 `control/eef` 话题，由 `StreamTracker` 实时链式求解并
     按 `effective_rate` 输出关节指令（默认驱动默认臂）；无解或超门禁时静默不发，由下游 watchdog 保持。
- 多段混合驱动（如双臂+夹爪）：优先依据 `descriptor.groups[].resource` 自动选出机械臂段，
  或通过 `arm_group` 显式绑定单臂，其余非 IK 段自动保持当前 `state/joint` 实时值并拼回完整 `dof` 长度。
"""

from __future__ import annotations

from collections import deque
import logging
import math
import threading
import time

from ..control_stream import negotiate
from .collision import (
    DEFAULT_ARM_LINK_RADIUS_M,
    DEFAULT_BODY_LINK_RADIUS_M,
    DEFAULT_SAFETY_MARGIN_M,
    SelfCollisionChecker,
)
from .planning import _IKPlanningMixin
from .runtime import _IKRuntimeMixin
from .schema import build_ik_tools
from .solver import (
    DAMPING_BASE,
    DAMPING_SINGULAR,
    IKSolver,
    KinematicsError,
    MAX_ITERATIONS,
    NULLSPACE_GAIN,
    POSITION_TOLERANCE,
    ROTATION_TOLERANCE,
)
from .trajectory import (
    DEFAULT_ANCHOR_DRIFT,
    DEFAULT_MAX_JOINT_JUMP,
    DEFAULT_MAX_POS_STEP,
    DEFAULT_MAX_ROT_STEP,
    StreamTracker,
)

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/ik/cmd"
DEFAULT_POSE_TOPIC = "/actucore/ik/eef_pose"
DEFAULT_POSE_RATE_HZ = 5.0
URDF_FETCH_TIMEOUT_S = 3.0
_ACP_TIMEOUT_S = 180
# 仅允许运行中热更新非安全门禁配置；涉及碰撞/步长/限位/底面门禁的键均要求 stop 后重启生效
_HOT_CONFIG_KEYS = frozenset({
    "pose_rate_hz", "priority", "resource",
})
_ALL_CONFIG_KEYS = frozenset({
    "urdf_path", "urdf_xml", "urdf_topic", "tip_link", "base_link", "arm_group",
    "topic", "pose_topic", "pose_rate_hz", "rate_hz", "priority",
    "max_pos_step_m", "max_rot_step_rad", "max_joint_jump_rad",
    "position_tolerance_m", "rotation_tolerance_rad",
    "damping", "damping_singular", "nullspace_gain", "max_iterations",
    "anchor_drift_rad", "resource",
    "self_collision_check", "arm_link_radius_m", "body_link_radius_m", "collision_margin_m",
    "workspace_z_min_m",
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
        # 留空时优先依据下游 descriptor.groups[].resource 声明选出机械臂段（弧度单位、非 advisory、dof >= 3）；
        # 仅当所有分组均未声明 resource 字段时，才按 dof >= 3 兜底，不再用英文子串猜测臂名。
        rad_groups = [
            g for g in groups
            if isinstance(g, dict)
            and str(g.get("unit") or "").lower() in ("rad", "")
            and not g.get("advisory")
        ]
        has_declared_resource = any(str(g.get("resource") or "").strip() for g in rad_groups)

        def _is_arm_resource(res_str: str) -> bool:
            tokens = [t for t in res_str.strip().lower().replace("-", "_").split("_") if t]
            return "arm" in tokens

        if has_declared_resource:
            arm_groups = [
                g for g in rad_groups
                if int(g.get("count", 0)) >= 3 and _is_arm_resource(str(g.get("resource") or ""))
            ]
        else:
            arm_groups = [g for g in rad_groups if int(g.get("count", 0)) >= 3]
        if not arm_groups:
            return [], (
                "下游 descriptor.groups 中未找到声明为 arm 资源的机械臂关节段"
                "（自由度 >= 3，请检查 descriptor.groups[].resource 或显式配置 arm_group）"
            )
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


class IKPlugin(_IKPlanningMixin, _IKRuntimeMixin):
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
        self._arm_slices: dict[str, dict] = {}
        self._solvers: dict[str, IKSolver] = {}
        self._collision_checker: SelfCollisionChecker | None = None
        self._default_arm: str = ""
        # 指向默认臂（兼容单臂访问）
        self._arm_slice: dict = {}
        self._solver: IKSolver | None = None
        self._tracker: StreamTracker | None = None
        self._trackers: dict[str, StreamTracker] = {}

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
        self._stream_eef_ms = 0
        self._stream_eef_seq = 0
        self._last_stream_eef_seq = 0
        self._stream_eef_by_arm: dict[str, dict] = {}
        self._preview_solver_cache: tuple[tuple, IKSolver] | None = None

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
        return build_ik_tools(
            arm_names=list(self._solvers),
            topic=self._topic,
            pose_topic=self._pose_topic,
            resources=self._resources(),
            acp_timeout_s=_ACP_TIMEOUT_S,
        )

    def dispatch(self, name: str, args: dict):
        if name != self.PREFIX:
            return None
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
        """从驱动侧 TRANSIENT_LOCAL ROS 2 话题一次性拉取 URDF XML（有界阻塞 <= URDF_FETCH_TIMEOUT_S）。"""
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

        rate_desc = descriptor.get("rate") or {}
        if int(rate_desc.get("max_obs_age_ms") or rate_desc.get("watchdog_ms") or 0) <= 0:
            return self._error(
                "下游 descriptor.rate 必须声明正数的 max_obs_age_ms 或 watchdog_ms，拒绝启动"
            )

        # 3. 校验输入话题（禁止相对路径）
        topics, topic_err = _collect_input_topics(args)
        if topic_err:
            return self._error(topic_err)

        # 4. 拉取一次 URDF，为每条臂构建求解器与流式跟踪器
        rate_hz = negotiate.effective_rate(capabilities, descriptor, self._cfg.get("rate_hz"))
        ttl_ms = negotiate.ttl_ms(rate_hz, descriptor)
        watchdog_ms = int(rate_desc.get("watchdog_ms") or 0)
        max_cmd_ttl = int(rate_desc.get("max_command_ttl_ms") or watchdog_ms or 0)
        if watchdog_ms >= 160 and max_cmd_ttl >= 120:
            # 50–100 Hz 高频流预留 >=120ms OS 调度抖动余量（同时严守看门狗 75% 与 max_command_ttl_ms 上限）
            ttl_ms = min(max(ttl_ms, 120), int(watchdog_ms * 0.75), max_cmd_ttl)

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
                raw_min_z = self._cfg.get("workspace_z_min_m")
                min_z_m = None if raw_min_z in (None, "") else float(raw_min_z)
                collision_checker = (
                    SelfCollisionChecker(
                        xml_text,
                        arm_link_radius_m=float(self._cfg.get("arm_link_radius_m", DEFAULT_ARM_LINK_RADIUS_M)),
                        body_link_radius_m=float(self._cfg.get("body_link_radius_m", DEFAULT_BODY_LINK_RADIUS_M)),
                        safety_margin_m=float(self._cfg.get("collision_margin_m", DEFAULT_SAFETY_MARGIN_M)),
                        min_z_m=min_z_m,
                    )
                    if xml_text and bool(self._cfg.get("self_collision_check", True))
                    else None
                )
                solvers: dict[str, IKSolver] = {}
                slices_map: dict[str, dict] = {}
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
                default_arm = arm_slices[0]["group_name"]
                trackers: dict[str, StreamTracker] = {}
                for arm_name, slv in solvers.items():
                    sl = slices_map[arm_name]
                    # 在线流式跟踪按 0.80×max_delta 与 0.25×max_delta 加速度限幅，为 50Hz 定时器抖动留出充裕速度余量
                    raw_md = sl.get("max_delta")
                    stream_max_delta = [0.80 * float(v) for v in raw_md] if raw_md is not None else None
                    stream_max_accel = [0.25 * float(v) for v in raw_md] if raw_md is not None else None
                    trackers[arm_name] = StreamTracker(
                        slv,
                        max_pos_step=float(self._cfg.get("max_pos_step_m", DEFAULT_MAX_POS_STEP)),
                        max_rot_step=float(self._cfg.get("max_rot_step_rad", DEFAULT_MAX_ROT_STEP)),
                        max_joint_jump=float(self._cfg.get("max_joint_jump_rad", DEFAULT_MAX_JOINT_JUMP)),
                        max_delta_per_step=stream_max_delta,
                        max_accel_per_step=stream_max_accel,
                        anchor_drift=float(self._cfg.get("anchor_drift_rad", DEFAULT_ANCHOR_DRIFT)),
                        filter_min_cutoff=self._cfg.get("stream_filter_min_cutoff", 2.5),
                        filter_beta=float(self._cfg.get("stream_filter_beta", 0.05)),
                        max_extrapolate_s=float(self._cfg.get("stream_max_extrapolate_s", 0.08)),
                    )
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

            with self._lock:
                self._descriptor = dict(descriptor)
                self._arm_slices = slices_map
                self._solvers = solvers
                self._collision_checker = collision_checker
                self._default_arm = default_arm
                self._arm_slice = slices_map[default_arm]
                self._solver = solvers[default_arm]
                self._tracker = default_tracker
                self._trackers = trackers
                self._rate_hz = rate_hz
                self._ttl_ms = ttl_ms
                self._seq = 0
                self._published = 0
                self._reject_count = 0
                self._last_reject_reason = ""
                self._last_error = ""
                self._queues = {}
                self._queue_indices = {}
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
            for tr in self._trackers.values():
                tr.reset()
        with self._obs_lock:
            self._stream_eef_pose = None
            self._stream_eef_by_arm.clear()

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
                tr = self._trackers.get(target_arm)
                if tr is not None:
                    tr.reset()
            else:
                self._queues = {}
                self._queue_indices = {}
                self._loop_trajs = {}
                self._last_sent_arm = {}
                acp_to_fail.extend(self._drain_acp_actions_locked(reason=reason))
                for tr in self._trackers.values():
                    tr.reset()
        for aid, res in acp_to_fail:
            self._fire_acp_async(aid, "failed", res)
        with self._obs_lock:
            if target_arm:
                self._stream_eef_by_arm.pop(target_arm, None)
                if target_arm == self._default_arm:
                    self._stream_eef_pose = None
                    self._last_stream_eef_seq = self._stream_eef_seq
            else:
                self._stream_eef_by_arm.clear()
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
        updated = {}
        with self._lock:
            if self._running:
                blocked = sorted(
                    k for k, v in args.items()
                    if k in _RESTART_ONLY_CONFIG_KEYS and (v is not None or k == "workspace_z_min_m")
                )
                if blocked:
                    return self._error(
                        f"卡片运行中不支持热更新以下配置项，请先 stop 后再修改：{blocked}"
                    )
            for k, v in args.items():
                if k in _ALL_CONFIG_KEYS and v is not None:
                    self._cfg[k] = v
                    updated[k] = v
            if "topic" in updated:
                self._topic = str(self._cfg["topic"])
            if "pose_topic" in updated:
                self._pose_topic = str(self._cfg["pose_topic"])
            if "pose_rate_hz" in updated:
                self._pose_rate_hz = float(self._cfg["pose_rate_hz"])
            if "workspace_z_min_m" in args:
                raw_min_z = args["workspace_z_min_m"]
                val = None if raw_min_z in (None, "") else float(raw_min_z)
                self._cfg["workspace_z_min_m"] = val
                updated["workspace_z_min_m"] = val
                if self._collision_checker is not None:
                    self._collision_checker.set_min_z(val)
            if self._tracker is not None:
                self._tracker.configure(
                    max_pos_step=float(self._cfg["max_pos_step_m"]) if "max_pos_step_m" in updated else None,
                    max_rot_step=float(self._cfg["max_rot_step_rad"]) if "max_rot_step_rad" in updated else None,
                    max_joint_jump=float(self._cfg["max_joint_jump_rad"]) if "max_joint_jump_rad" in updated else None,
                    anchor_drift=float(self._cfg["anchor_drift_rad"]) if "anchor_drift_rad" in updated else None,
                )
            if updated:
                self._preview_solver_cache = None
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
        cache_key = (
            (args or {}).get("urdf_xml"),
            self._cfg.get("urdf_xml"),
            self._cfg.get("urdf_path"),
            self._cfg.get("urdf_topic"),
            self._cfg.get("base_link"),
            self._cfg.get("tip_link"),
        )
        with self._lock:
            cached = self._preview_solver_cache
            if cached is not None and cached[0] == cache_key:
                return requested or "default", cached[1], {}, ""
        try:
            solver = self._build_solver(urdf_xml=(args or {}).get("urdf_xml"))
            with self._lock:
                self._preview_solver_cache = (cache_key, solver)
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
    ) -> dict | None:
        if explicit_joints is not None:
            arm_q = [float(v) for v in explicit_joints]
            stamp_ms: int | None = None
        else:
            with self._obs_lock:
                state = list(self._joint_state) if self._joint_state is not None else None
                stamp_ms = self._joint_state_ms
            if state is None or stamp_ms <= 0:
                return None
            sl = arm_slice if arm_slice is not None else self._arm_slice
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", solver.dof))
            if len(state) < offset + count:
                return None
            arm_q = [float(v) for v in state[offset:offset + count]]
        raw_min_z = self._cfg.get("workspace_z_min_m")
        min_z_m = None if raw_min_z in (None, "") else float(raw_min_z)
        pose = solver.forward(arm_q, extra_joints=extra_joints)
        workspace = solver.workspace_summary(extra_joints=extra_joints, min_z_m=min_z_m)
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

    def _info(self) -> dict:
        with self._lock:
            solver = self._solver
            solvers_copy = dict(self._solvers)
            slices_copy = dict(self._arm_slices)
            payload = {
                "state": "starting" if self._starting else ("running" if self._running else "idle"),
                "topic": self._topic,
                "pose_topic": self._pose_topic,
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
        if explicit_joints is not None and at_stamp_ms is not None:
            return self._error("joints 与 at_stamp_ms 不能同时传入（离线正解请只传 joints，历史插值请只传 at_stamp_ms）")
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
        with self._lock:
            solvers_snap = dict(self._solvers)
            slices_snap = dict(self._arm_slices)
            checker = self._collision_checker
        # 多臂且未指定 arm 时，顺带返回全部臂的当前末端位姿
        if not args.get("arm") and len(solvers_snap) > 1 and args.get("joints") is None:
            arms_data = {}
            for name, s in solvers_snap.items():
                try:
                    p = self._current_pose_payload(s, arm_slice=slices_snap.get(name), extra_joints=args.get("extra_joints"))
                except KinematicsError:
                    p = None
                if p is not None:
                    arms_data[name] = p
            if arms_data:
                result["arms"] = arms_data
        # 附带全机关键部位实时 3D 坐标（头/肩/肘/末端/底盘），帮助 Agent 理解身体空间布局
        if checker is not None:
            jmap = self._build_joint_map(
                arm_name, data["joints"], solver=solver, extra_joints=args.get("extra_joints")
            )
            arm_chains = {
                name: (*s.joint_names, s.tip_link)
                for name, s in solvers_snap.items()
            }
            landmarks = checker.body_landmarks(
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

    def _error(self, message: str) -> dict:
        with self._lock:
            self._last_error = str(message)
        return {"ok": False, "error": str(message)}
