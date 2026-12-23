"""单点插值、批量序列连续 IK 与在线流式连续跟踪（纯计算，无 ROS 依赖）。

连续性四道保障：
1. 四元数双覆盖对齐（保证相邻姿态点积 >= 0，不绕 360° 翻转）
2. SE(3) 自适应细分（相邻位姿间距大于阈值时按位置线性 + 姿态 SLERP 插入过渡点）
3. Warm-Start 链式播种 + 在线实测锚定（锁定单一运动学解支，不跳变不漂移）
4. 关节跳变硬门禁 + 限速定频重采样（任意一点残差超限或发生分支跳变立即 fail-closed）
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .solver import (
    IKSolver,
    KinematicsError,
    interpolate_position,
    interpolate_se3,
    validate_pose,
    validate_target,
)

DEFAULT_MAX_POS_STEP = 0.02       # m (2 cm)
DEFAULT_MAX_ROT_STEP = 0.08       # rad (~4.6 deg)
# 完全伸直奇异位形缩进 2 cm 时，物理几何必经约 0.35~0.45 rad 屈肘；
# 0.65 rad (~37°) 既放行伸直起步，又拦住真正的分支翻转（>90°），且最终仍由重采样按 max_velocity 限速。
DEFAULT_MAX_JOINT_JUMP = 0.65     # rad / 单细分步允许的最大关节变化
DEFAULT_ANCHOR_DRIFT = 0.15       # rad / 在线流模式下与实测偏差超过此值则重新锚定
DEFAULT_MIN_DURATION_S = 0.4      # s / 短距离微调的最小 S 曲线缓冲时长，消除极短轨迹的机械冲击
DEFAULT_SMOOTH_PASSES = 2         # 零相位 [0.25, 0.5, 0.25] 拐角平滑轮数（严格保持起终点与限速）


@dataclass(frozen=True)
class SequenceResult:
    ok: bool
    waypoints: tuple[tuple[float, ...], ...]   # 解出的原始/细分关节序列
    trajectory: tuple[tuple[float, ...], ...]  # 按 rate_hz & max_velocity 重采样后的定频关节轨迹
    max_position_error_m: float
    max_rotation_error_rad: float
    max_joint_step_rad: float
    failed_index: int | None = None
    reason: str = ""


def _max_abs_diff(a, b) -> float:
    return max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)


def resample_joint_trajectory(
    joint_path: list[tuple[float, ...]],
    *,
    rate_hz: float,
    max_velocity: list[float] | tuple[float, ...],
    min_duration_s: float = 0.0,
    smooth_passes: int = 0,
) -> list[tuple[float, ...]]:
    """按各关节最大速度和目标控制频率，对连续关节路径做 S 曲线（Minimum-Jerk）定频重采样。

    使用整条路径统一的时间代价弧长参数化 + 五次多项式时间缩放：
        tau(u) = 10 u^3 - 15 u^4 + 6 u^5,  u in [0, 1]
    - 起步与刹停的速度、加速度均为 0，消除启停顿挫；
    - 中间细分节点无缝连续通过，并可选做零相位二项平滑（[0.25, 0.5, 0.25]）圆滑折线拐角；
    - 由中值定理 tau'(u) <= 1.875，总时长取 max(1.875 * T_linear, min_duration_s)，
      严格保证相邻两帧每关节增量不超过 max_velocity[i] / rate_hz，且短距离微调也有足够缓冲时长；
    - 零相位凸组合平滑严格保界（不越关节限位）且步长非增（不超 max_velocity），起终点严格锁定。
    """
    if not joint_path:
        return []
    pts = [tuple(float(v) for v in p) for p in joint_path]
    if len(pts) == 1 or rate_hz <= 0:
        return pts

    dt = 1.0 / float(rate_hz)
    vel = [max(1e-6, float(v)) for v in max_velocity]

    cum_t: list[float] = [0.0]
    for prev, nxt in zip(pts[:-1], pts[1:]):
        seg_t = max(
            abs(b - a) / v
            for a, b, v in zip(prev, nxt, vel)
        )
        cum_t.append(cum_t[-1] + seg_t)

    total_linear_t = cum_t[-1]
    if total_linear_t <= 1e-9:
        return [pts[0], pts[-1]] if pts[0] != pts[-1] else [pts[0]]

    # 五次多项式一阶导峰值 1.875；按此放大总时长即可严格满足峰值速度 <= max_velocity，
    # 同时支持 min_duration_s（用于短距离缓冲或多臂时长同步）
    total_t = max(1.875 * total_linear_t, max(0.0, float(min_duration_s)))
    steps = max(1, int(math.ceil(total_t / dt - 1e-9)))

    out: list[tuple[float, ...]] = [pts[0]]
    seg_idx = 0
    last_seg = len(pts) - 2
    for k in range(1, steps + 1):
        u = k / steps
        tau = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        target_s = tau * total_linear_t
        while seg_idx < last_seg and cum_t[seg_idx + 1] < target_s:
            seg_idx += 1
        s0 = cum_t[seg_idx]
        s1 = cum_t[seg_idx + 1]
        alpha = 1.0 if s1 <= s0 + 1e-12 else max(0.0, min(1.0, (target_s - s0) / (s1 - s0)))
        p0 = pts[seg_idx]
        p1 = pts[seg_idx + 1]
        out.append(tuple(
            float((1.0 - alpha) * a + alpha * b)
            for a, b in zip(p0, p1)
        ))

    passes = max(0, int(smooth_passes))
    if passes > 0 and len(out) >= 3:
        arr = np.array(out, dtype=np.float64)
        for _ in range(passes):
            interior = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
            arr[1:-1] = interior
        out = [tuple(float(v) for v in row) for row in arr]
        out[0] = pts[0]
        out[-1] = pts[-1]
    return out


def solve_point_path(
    solver: IKSolver,
    target_pose,
    seed_joints,
    *,
    max_pos_step: float = DEFAULT_MAX_POS_STEP,
    max_rot_step: float = DEFAULT_MAX_ROT_STEP,
    max_joint_jump: float = DEFAULT_MAX_JOINT_JUMP,
    rate_hz: float = 30.0,
    max_velocity: list[float] | tuple[float, ...] | None = None,
    extra_joints: dict[str, float] | None = None,
    elbow_pose=None,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    smooth_passes: int = DEFAULT_SMOOTH_PASSES,
) -> SequenceResult:
    """单点目标：支持 3 维 [x,y,z]（仅位置）或 7 维完整位姿，细分链式求解到位。"""
    target, _ = validate_target(target_pose)
    return solve_sequence(
        solver,
        [target],
        seed_joints,
        max_pos_step=max_pos_step,
        max_rot_step=max_rot_step,
        max_joint_jump=max_joint_jump,
        rate_hz=rate_hz,
        max_velocity=max_velocity,
        extra_joints=extra_joints,
        connect_from_current=True,
        elbow_pose=elbow_pose,
        min_duration_s=min_duration_s,
        smooth_passes=smooth_passes,
    )


def solve_sequence(
    solver: IKSolver,
    poses: list,
    seed_joints,
    *,
    max_pos_step: float = DEFAULT_MAX_POS_STEP,
    max_rot_step: float = DEFAULT_MAX_ROT_STEP,
    max_joint_jump: float = DEFAULT_MAX_JOINT_JUMP,
    rate_hz: float = 30.0,
    max_velocity: list[float] | tuple[float, ...] | None = None,
    extra_joints: dict[str, float] | None = None,
    connect_from_current: bool = True,
    elbow_pose=None,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    smooth_passes: int = DEFAULT_SMOOTH_PASSES,
) -> SequenceResult:
    """批量末端位姿序列的连续 IK 求解（fail-closed）。

    - `connect_from_current=True` 时，先从当前末端位姿平滑过渡到序列第 0 点，
      避免起点远离当前构型时第一步就发生跳变。
    - 任意一个 waypoint 不收敛或超过 `max_joint_jump`，立即中止并返回失败索引。
    """
    if not isinstance(poses, (list, tuple)) or not poses:
        return SequenceResult(
            ok=False, waypoints=(), trajectory=(),
            max_position_error_m=0.0, max_rotation_error_rad=0.0,
            max_joint_step_rad=0.0, failed_index=0,
            reason="位姿序列不能为空",
        )

    validated: list[tuple[tuple[float, ...], bool]] = []
    for idx, pose in enumerate(poses):
        try:
            validated.append(validate_target(pose))
        except KinematicsError as exc:
            return SequenceResult(
                ok=False, waypoints=(), trajectory=(),
                max_position_error_m=0.0, max_rotation_error_rad=0.0,
                max_joint_step_rad=0.0, failed_index=idx,
                reason=f"第 {idx} 个位姿无效：{exc}",
            )

    prev_q = tuple(float(v) for v in seed_joints)
    # 零空间回归使用求解器默认的自然舒适零位（而非锁死起始构型），防止大跨度切换时关节越绕越深
    q_nominal = None
    current_pose = solver.forward(prev_q, extra_joints=extra_joints)

    solved_waypoints: list[tuple[float, ...]] = [prev_q]
    max_pos_err = 0.0
    max_rot_err = 0.0
    max_step = 0.0

    # 构建 (所属原始 waypoint 下标, 起点, 终点, 是否仅位置) 段列表
    segments: list[tuple[int, tuple[float, ...], tuple[float, ...], bool]] = []
    wp0, pos_only0 = validated[0]
    if connect_from_current:
        segments.append((0, current_pose[:3] if pos_only0 else current_pose, wp0, pos_only0))
    else:
        # 第 0 点直接从 seed 求解
        res0 = solver.solve(wp0, prev_q, extra_joints=extra_joints, q_nominal=q_nominal)
        if not res0.converged:
            hint = "" if pos_only0 else "（若不限制手腕朝向，可改传 3 维 [x,y,z] 仅位置目标）"
            return SequenceResult(
                ok=False, waypoints=(), trajectory=(),
                max_position_error_m=res0.position_error_m,
                max_rotation_error_rad=res0.rotation_error_rad,
                max_joint_step_rad=0.0, failed_index=0,
                reason=(f"第 0 个位姿未收敛（位置残差 {res0.position_error_m * 1000:.2f} mm，"
                        f"姿态残差 {res0.rotation_error_rad:.4f} rad）{hint}"),
            )
        jump0 = _max_abs_diff(res0.joints, prev_q)
        if jump0 > max_joint_jump:
            return SequenceResult(
                ok=False, waypoints=(), trajectory=(),
                max_position_error_m=res0.position_error_m,
                max_rotation_error_rad=res0.rotation_error_rad,
                max_joint_step_rad=jump0, failed_index=0,
                reason=f"第 0 个位姿触发关节跳变门禁（{jump0:.3f} rad > {max_joint_jump:.3f} rad）",
            )
        prev_q = res0.joints
        solved_waypoints = [prev_q]
        max_pos_err = max(max_pos_err, res0.position_error_m)
        max_rot_err = max(max_rot_err, res0.rotation_error_rad)
        max_step = max(max_step, jump0)

    for idx in range(len(validated) - 1):
        wp_a, _ = validated[idx]
        wp_b, pos_only_b = validated[idx + 1]
        if pos_only_b:
            segments.append((idx + 1, wp_a[:3], wp_b, True))
        else:
            # 若 wp_a 为 3 维点，保留 3 维让求解循环内用当下最新的 prev_q 计算真实 7 维起点姿态
            segments.append((idx + 1, wp_a, wp_b, False))

    for wp_idx, pose_a, pose_b, pos_only in segments:
        if pos_only:
            sub_poses = interpolate_position(
                pose_a, pose_b,
                max_pos_step=max_pos_step,
                include_start=False,
            )
        else:
            start_7 = pose_a if len(pose_a) == 7 else solver.forward(prev_q, extra_joints=extra_joints)
            sub_poses = interpolate_se3(
                start_7, pose_b,
                max_pos_step=max_pos_step,
                max_rot_step=max_rot_step,
                include_start=False,
            )
        for sub_pose in sub_poses:
            res = solver.solve(
                sub_pose, prev_q,
                extra_joints=extra_joints,
                q_nominal=q_nominal,
                elbow_pose=elbow_pose,
            )
            if not res.converged:
                hint = "" if pos_only else "（若不限制手腕朝向，可改传 3 维 [x,y,z] 仅位置目标）"
                return SequenceResult(
                    ok=False, waypoints=(), trajectory=(),
                    max_position_error_m=max(max_pos_err, res.position_error_m),
                    max_rotation_error_rad=max(max_rot_err, res.rotation_error_rad),
                    max_joint_step_rad=max_step,
                    failed_index=wp_idx,
                    reason=(f"第 {wp_idx} 个位姿段求解未收敛（位置残差 "
                            f"{res.position_error_m * 1000:.2f} mm，"
                            f"姿态残差 {res.rotation_error_rad:.4f} rad）{hint}"),
                )
            jump = _max_abs_diff(res.joints, prev_q)
            if jump > max_joint_jump:
                return SequenceResult(
                    ok=False, waypoints=(), trajectory=(),
                    max_position_error_m=max(max_pos_err, res.position_error_m),
                    max_rotation_error_rad=max(max_rot_err, res.rotation_error_rad),
                    max_joint_step_rad=jump,
                    failed_index=wp_idx,
                    reason=(f"第 {wp_idx} 个位姿段发生关节分支跳变"
                            f"（{jump:.3f} rad > 上限 {max_joint_jump:.3f} rad）"),
                )
            prev_q = res.joints
            solved_waypoints.append(prev_q)
            max_pos_err = max(max_pos_err, res.position_error_m)
            max_rot_err = max(max_rot_err, res.rotation_error_rad)
            max_step = max(max_step, jump)

    vel = max_velocity if max_velocity is not None else [1.0] * solver.dof
    traj = resample_joint_trajectory(
        solved_waypoints,
        rate_hz=rate_hz,
        max_velocity=vel,
        min_duration_s=min_duration_s,
        smooth_passes=smooth_passes if len(solved_waypoints) > 2 else 0,
    )
    return SequenceResult(
        ok=True,
        waypoints=tuple(solved_waypoints),
        trajectory=tuple(traj),
        max_position_error_m=max_pos_err,
        max_rotation_error_rad=max_rot_err,
        max_joint_step_rad=max_step,
    )


def solve_joint_space_point(
    solver: IKSolver,
    target_pose,
    seed_joints,
    *,
    rate_hz: float = 30.0,
    max_velocity: list[float] | tuple[float, ...] | None = None,
    extra_joints: dict[str, float] | None = None,
    elbow_pose=None,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
) -> SequenceResult:
    """MoveJ：先求终点 IK，再在关节空间做 S 曲线平滑直达（绕过中间笛卡尔奇异区）。"""
    target, pos_only = validate_target(target_pose)
    seed_q = tuple(float(v) for v in seed_joints)

    res = solver.solve(target, seed_q, extra_joints=extra_joints, elbow_pose=elbow_pose)
    if not res.converged:
        # 起点位于 180° 对侧奇异构型时（如从垂臂直指头顶），用中位与屈肘多组种子重试终点 IK
        low = np.array([-math.pi if not math.isfinite(lo) else lo for lo in solver.lower], dtype=np.float64)
        high = np.array([math.pi if not math.isfinite(hi) else hi for hi in solver.upper], dtype=np.float64)
        mid = 0.5 * (low + high)
        span = high - low
        fallback_seeds = (
            solver.default_nominal,
            mid,
            low + 0.25 * span,
            low + 0.75 * span,
        )
        for fb in fallback_seeds:
            alt = solver.solve(target, fb, extra_joints=extra_joints, elbow_pose=elbow_pose)
            if alt.converged:
                res = alt
                break
    if not res.converged:
        hint = "" if pos_only else "（若不限制手腕朝向，可改传 3 维 [x,y,z] 仅位置目标）"
        return SequenceResult(
            ok=False, waypoints=(), trajectory=(),
            max_position_error_m=res.position_error_m,
            max_rotation_error_rad=res.rotation_error_rad,
            max_joint_step_rad=0.0, failed_index=0,
            reason=(f"终点 MoveJ 求解未收敛（位置残差 {res.position_error_m * 1000:.2f} mm，"
                    f"姿态残差 {res.rotation_error_rad:.4f} rad）{hint}"),
        )

    vel = max_velocity if max_velocity is not None else [1.0] * solver.dof
    waypoints = [seed_q, res.joints]
    traj = resample_joint_trajectory(
        waypoints,
        rate_hz=rate_hz,
        max_velocity=vel,
        min_duration_s=min_duration_s,
    )
    return SequenceResult(
        ok=True,
        waypoints=tuple(waypoints),
        trajectory=tuple(traj),
        max_position_error_m=res.position_error_m,
        max_rotation_error_rad=res.rotation_error_rad,
        max_joint_step_rad=_max_abs_diff(seed_q, res.joints),
    )


def _validate_xyz(pt, label: str) -> np.ndarray:
    if not isinstance(pt, (list, tuple, np.ndarray)) or len(pt) < 3:
        raise KinematicsError(f"{label} 必须为至少 3 维的坐标 [x, y, z]")
    arr = np.array([float(pt[0]), float(pt[1]), float(pt[2])], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise KinematicsError(f"{label} 包含 NaN 或 Inf")
    return arr


_ARC_PLANE_BASES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    # ROS REP-103: +X 前, +Y 左, +Z 上
    # yz: 身前竖直画布平面，u = 右(-Y), v = 上(+Z)
    "yz": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    # xy: 水平桌面平面，u = 前(+X), v = 左(+Y)
    "xy": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    # xz: 侧面竖直平面，u = 前(+X), v = 上(+Z)
    "xz": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
}


def generate_circle_waypoints(
    center,
    radius: float,
    *,
    plane: str = "yz",
    angle_deg: float = 360.0,
    start_angle_deg: float = 0.0,
    max_arc_step: float = DEFAULT_MAX_POS_STEP,
) -> list[tuple[float, float, float]]:
    """生成平面圆弧/整圆的均匀 3D 路点序列（用于 MoveC 圆心+半径模式）。"""
    c = _validate_xyz(center, "center")
    r = float(radius)
    if not math.isfinite(r) or r < 1e-3:
        raise KinematicsError(f"radius 必须为大于 0.001 m 的有限正数，收到 {radius!r}")
    sweep_deg = float(angle_deg)
    if not math.isfinite(sweep_deg) or abs(sweep_deg) < 1.0:
        raise KinematicsError(f"angle_deg 绝对值至少为 1°，收到 {angle_deg!r}")
    if abs(sweep_deg) > 1800.0:
        raise KinematicsError("angle_deg 绝对值不能超过 1800°（5 圈）")
    start_deg = float(start_angle_deg)
    if not math.isfinite(start_deg):
        raise KinematicsError("start_angle_deg 必须为有限数值")

    plane_key = str(plane or "yz").strip().lower()
    if plane_key not in _ARC_PLANE_BASES:
        raise KinematicsError(f"plane 仅支持 yz / xy / xz，收到 {plane!r}")
    u, v = _ARC_PLANE_BASES[plane_key]

    sweep_rad = math.radians(sweep_deg)
    start_rad = math.radians(start_deg)
    arc_len = abs(sweep_rad) * r
    min_segs = max(8, int(math.ceil(abs(sweep_deg) / 22.5)))
    segs = max(min_segs, int(math.ceil(arc_len / max(0.005, float(max_arc_step)))))

    pts: list[tuple[float, float, float]] = []
    for k in range(segs + 1):
        theta = start_rad + (k / segs) * sweep_rad
        p = c + r * (math.cos(theta) * u + math.sin(theta) * v)
        pts.append((float(p[0]), float(p[1]), float(p[2])))
    return pts


def generate_three_point_arc_waypoints(
    start_xyz,
    via_xyz,
    end_xyz,
    *,
    max_arc_step: float = DEFAULT_MAX_POS_STEP,
) -> list[tuple[float, float, float]]:
    """三点定弧（起点 → 途经点 via → 终点 target），生成均匀 3D 空间圆弧路点。"""
    a = _validate_xyz(start_xyz, "start")
    b = _validate_xyz(via_xyz, "via")
    c = _validate_xyz(end_xyz, "target")

    ab = b - a
    ac = c - a
    cross = np.cross(ab, ac)
    cross_norm = float(np.linalg.norm(cross))
    ab_norm = float(np.linalg.norm(ab))
    if ab_norm < 1e-4 or float(np.linalg.norm(c - b)) < 1e-4:
        raise KinematicsError("起点、via、target 不能重合")
    if cross_norm < 1e-6:
        raise KinematicsError("起点、via、target 三点共线，无法确定圆弧（请检查 via 点或改用 move_to）")

    normal = cross / cross_norm
    e1 = ab / ab_norm
    e2 = np.cross(normal, e1)

    bx = ab_norm
    cx = float(np.dot(ac, e1))
    cy = float(np.dot(ac, e2))
    if abs(cy) < 1e-6:
        raise KinematicsError("起点、via、target 三点共线，无法确定圆弧")

    ux = 0.5 * bx
    uy = (cx * cx + cy * cy - bx * cx) / (2.0 * cy)
    center = a + ux * e1 + uy * e2
    radius = float(np.linalg.norm(a - center))
    if radius > 10.0:
        raise KinematicsError("三点近似共线（曲率半径过大），请改用 move_to 走直线")

    def _ang(pt: np.ndarray) -> float:
        d = pt - center
        return math.atan2(float(np.dot(d, e2)), float(np.dot(d, e1)))

    ang_a = _ang(a)
    ang_b = _ang(b)
    ang_c = _ang(c)

    # 沿正方向（0..2pi）与负方向（-2pi..0）中，选择经过 via 点的一侧弧段
    def _wrap_pos(delta: float) -> float:
        return delta % (2.0 * math.pi)

    pos_b = _wrap_pos(ang_b - ang_a)
    pos_c = _wrap_pos(ang_c - ang_a)
    if pos_b < pos_c:
        sweep = pos_c
    else:
        sweep = pos_c - 2.0 * math.pi

    arc_len = abs(sweep) * radius
    min_segs = max(8, int(math.ceil(abs(math.degrees(sweep)) / 22.5)))
    segs = max(min_segs, int(math.ceil(arc_len / max(0.005, float(max_arc_step)))))

    pts: list[tuple[float, float, float]] = []
    for k in range(1, segs + 1):
        theta = ang_a + (k / segs) * sweep
        p = center + radius * (math.cos(theta) * e1 + math.sin(theta) * e2)
        pts.append((float(p[0]), float(p[1]), float(p[2])))
    return pts


class StreamTracker:
    """在线流式末端位姿连续 IK 跟踪器（用于 control/eef 实时流）。"""

    def __init__(
        self,
        solver: IKSolver,
        *,
        max_pos_step: float = DEFAULT_MAX_POS_STEP,
        max_rot_step: float = DEFAULT_MAX_ROT_STEP,
        max_joint_jump: float = DEFAULT_MAX_JOINT_JUMP,
        max_delta_per_step: list[float] | tuple[float, ...] | None = None,
        anchor_drift: float = DEFAULT_ANCHOR_DRIFT,
    ):
        self._solver = solver
        self._max_pos_step = float(max_pos_step)
        self._max_rot_step = float(max_rot_step)
        self._max_joint_jump = float(max_joint_jump)
        self._max_delta = (
            np.array([float(v) for v in max_delta_per_step], dtype=np.float64)
            if max_delta_per_step is not None
            else None
        )
        self._anchor_drift = float(anchor_drift)
        self._last_q: tuple[float, ...] | None = None
        self._nominal_q: tuple[float, ...] | None = None

    @property
    def last_q(self) -> tuple[float, ...] | None:
        return self._last_q

    @property
    def nominal_q(self) -> tuple[float, ...] | None:
        return self._nominal_q

    def reset(self):
        self._last_q = None
        self._nominal_q = None

    def step(
        self,
        target_pose,
        measured_joints,
        *,
        extra_joints: dict[str, float] | None = None,
        accept_fn=None,
    ) -> tuple[tuple[float, ...] | None, str]:
        """解一拍实时末端位姿。成功返回 (joints, '')，失败返回 (None, reason)。

        可选 `accept_fn(q) -> (ok, reason)` 在提交 `self._last_q` 之前校验候选关节角
        （例如自碰撞检测），若拒绝则不推进 `_last_q`，防止下一拍从碰撞姿态继续外推。
        """
        try:
            target = validate_pose(target_pose)
        except KinematicsError as exc:
            return None, str(exc)

        measured = tuple(float(v) for v in measured_joints)
        if self._last_q is None:
            seed = measured
            self._nominal_q = measured
        else:
            # 实测与上一拍指令偏差过大时重新锚定回实测，防止开环积分漂移
            if _max_abs_diff(measured, self._last_q) > self._anchor_drift:
                seed = measured
            else:
                seed = self._last_q

        cur_pose = self._solver.forward(seed, extra_joints=extra_joints)
        sub_poses = interpolate_se3(
            cur_pose, target,
            max_pos_step=self._max_pos_step,
            max_rot_step=self._max_rot_step,
            include_start=False,
        )
        # Fast O(1) reachability reject before slicing sub-poses so an unreachable
        # distant target (e.g. +5 m away) fails closed immediately instead of creeping.
        ws = self._solver.workspace_summary(extra_joints=extra_joints)
        sh = ws.get("shoulder_origin_m")
        max_reach = float(ws.get("max_reach_m") or 0.0)
        if sh is not None and max_reach > 0.0:
            dist_from_sh = math.sqrt(
                (target[0] - float(sh[0])) ** 2
                + (target[1] - float(sh[1])) ** 2
                + (target[2] - float(sh[2])) ** 2
            )
            if dist_from_sh > max_reach + 0.03:
                return None, (
                    f"在线 IK 目标超出机械臂最大可达半径"
                    f"（{dist_from_sh:.3f} m > {max_reach:.3f} m）"
                )
        # In rate-limited streaming mode (`_max_delta` active), each tick only executes
        # ~1 step anyway; capping sub-steps to 2 keeps every reachable streaming tick
        # strictly O(1) (< 5 ms on Jetson ARM64) instead of burning hundreds of ms.
        if self._max_delta is not None and len(sub_poses) > 2:
            sub_poses = sub_poses[:2]

        q = seed
        stream_pos_tol = max(float(self._solver.position_tolerance), 0.003)
        stream_rot_tol = max(float(self._solver.rotation_tolerance), 0.025)
        stream_max_iters = min(int(self._solver.max_iterations), 20)
        solve_failed_reason = ""
        for sub_pose in sub_poses:
            res = self._solver.solve(
                sub_pose, q,
                extra_joints=extra_joints,
                q_nominal=self._nominal_q,
                position_tolerance=stream_pos_tol,
                rotation_tolerance=stream_rot_tol,
                max_iterations=stream_max_iters,
            )
            ok_sub = res.converged or (
                res.position_error_m <= stream_pos_tol and res.rotation_error_rad <= stream_rot_tol
            )
            if not ok_sub and self._nominal_q is not None:
                # Near wrist/elbow limits, the initial resting nullspace pull can stall
                # convergence; retry without nominal bias only when outside stream tolerance.
                res_free = self._solver.solve(
                    sub_pose, q,
                    extra_joints=extra_joints,
                    q_nominal=None,
                    position_tolerance=stream_pos_tol,
                    rotation_tolerance=stream_rot_tol,
                    max_iterations=stream_max_iters,
                )
                if (
                    res_free.converged
                    or res_free.position_error_m < res.position_error_m
                ):
                    res = res_free
                    ok_sub = res.converged or (
                        res.position_error_m <= stream_pos_tol and res.rotation_error_rad <= stream_rot_tol
                    )
            if not ok_sub:
                solve_failed_reason = (
                    f"在线 IK 未收敛（位置残差 {res.position_error_m * 1000:.2f} mm，"
                    f"姿态残差 {res.rotation_error_rad:.4f} rad）"
                )
                break
            jump = _max_abs_diff(res.joints, q)
            if jump > self._max_joint_jump:
                solve_failed_reason = (
                    f"在线 IK 触发关节跳变门禁（{jump:.3f} rad > {self._max_joint_jump:.3f} rad）"
                )
                break
            q = res.joints

        if solve_failed_reason:
            # Singularity / asymmetric-limit escape for rate-limited streaming mode:
            # When an arm starts fully extended (e.g. hanging straight down with elbow near
            # its hyper-extension stop), local DLS can get trapped against the stop or hit the
            # sqrt(dr) elbow-bend singularity. Only when `self._max_delta` is active (so every
            # emitted tick is strictly rate-clamped and checked by `accept_fn`), retry from a
            # gentle nudge toward the URDF joint-limit midpoint `q_mid` (bounded <= 1.2 rad
            # to reject 180° branch flips).
            recovered = False
            if self._max_delta is not None:
                lo = np.where(np.isfinite(self._solver.lower), self._solver.lower, -math.pi)
                hi = np.where(np.isfinite(self._solver.upper), self._solver.upper, math.pi)
                q_mid = 0.5 * (lo + hi)
                seed_arr = np.array(seed, dtype=np.float64)
                q_mid_t = tuple(float(v) for v in q_mid)
                for frac in (0.15, 0.30):
                    q_seed = tuple(float(v) for v in (seed_arr + frac * (q_mid - seed_arr)))
                    alt = self._solver.solve(
                        target,
                        q_seed,
                        extra_joints=extra_joints,
                        q_nominal=q_mid_t,
                    )
                    if not (
                        alt.converged
                        or (alt.position_error_m <= stream_pos_tol and alt.rotation_error_rad <= stream_rot_tol)
                    ):
                        continue
                    if _max_abs_diff(alt.joints, seed) > 1.2:
                        continue
                    q = alt.joints
                    recovered = True
                    break
            if not recovered:
                return None, solve_failed_reason

        # 按单拍最大允许步长做**等比例**速率限幅，对齐下游 ControlSink：
        # 绝不能逐关节独立 np.clip——肩关节力臂是肘关节的 2 倍以上，独立截断会破坏
        # 关节速度比例、把末端笛卡尔运动方向拉反（例如从下垂位抬臂时把腕部拉到肩后）。
        if self._max_delta is not None:
            prev_arr = np.array(seed, dtype=np.float64)
            target_arr = np.array(q, dtype=np.float64)
            raw_delta = target_arr - prev_arr
            max_ratio = float(np.max(np.abs(raw_delta) / np.maximum(self._max_delta, 1e-9)))
            if max_ratio > 1.0:
                delta = raw_delta / max_ratio
            else:
                delta = raw_delta
            q = tuple(float(v) for v in (prev_arr + delta))

        if accept_fn is not None:
            ok, reject_reason = accept_fn(q)
            if not ok and self._solver.dof > 6:
                # Exact Jacobian nullspace self-motion fallback for redundant (>=7-DoF) arms:
                # only runs when the nominal solution trips collision (0 ms overhead on
                # collision-free ticks). Sweeps along the true kinematic nullspace vectors
                # `vh[6:, :]` so the elbow swivels out of the table/obstacle on ANY URDF
                # joint convention while tracking the exact same EEF target pose.
                base_arr = np.array(q, dtype=np.float64)
                lo = self._solver.lower
                hi = self._solver.upper
                null_basis = self._solver.nullspace_basis(base_arr, extra_joints=extra_joints)
                for n_vec in null_basis:
                    for alpha in (0.25, -0.25, 0.45, -0.45, 0.65, -0.65, 0.85, -0.85):
                        nom = np.clip(base_arr + alpha * n_vec, lo, hi)
                        nom_t = tuple(float(v) for v in nom)
                        alt = self._solver.solve(
                            sub_poses[-1],
                            nom_t,
                            extra_joints=extra_joints,
                            q_nominal=nom_t,
                        )
                        if not (
                            alt.converged
                            or (alt.position_error_m <= stream_pos_tol and alt.rotation_error_rad <= stream_rot_tol)
                        ):
                            continue
                        cand_q = alt.joints
                        if _max_abs_diff(cand_q, seed) > self._max_joint_jump:
                            continue
                        if self._max_delta is not None:
                            prev_arr = np.array(seed, dtype=np.float64)
                            raw_delta = np.array(cand_q, dtype=np.float64) - prev_arr
                            max_ratio = float(np.max(np.abs(raw_delta) / np.maximum(self._max_delta, 1e-9)))
                            cand_q = tuple(
                                float(v) for v in (prev_arr + (raw_delta / max_ratio if max_ratio > 1.0 else raw_delta))
                            )
                        alt_ok, _ = accept_fn(cand_q)
                        if alt_ok:
                            q = cand_q
                            ok = True
                            break
                    if ok:
                        break
            if not ok:
                return None, str(reject_reason or "候选关节角被安全校验拒绝")

        self._last_q = q
        return q, ""
