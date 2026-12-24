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

# 以下连续性、缓冲与重锚定门禁均为保守估计值（estimated，已在 Kuavo 5-W #026 上实机验证）：
DEFAULT_MAX_POS_STEP = 0.02       # m (2 cm, estimated)
DEFAULT_MAX_ROT_STEP = 0.08       # rad (~4.6 deg, estimated)
# 完全伸直奇异位形缩进 2 cm 时，物理几何必经约 0.35~0.45 rad 屈肘；
# 0.65 rad (~37°, estimated) 既放行伸直起步，又拦住真正的分支翻转（>90°），且最终仍由重采样按 max_velocity 限速。
DEFAULT_MAX_JOINT_JUMP = 0.65     # rad / 单细分步允许的最大关节变化（estimated）
# 在线流式跟踪重锚定 / 防积分饱和阈值（measured on Tianyi 2.0 10.100.129.72, 2026-12-23）：
# 正常 30 Hz 回路下健康关节跟随滞后实测 < 0.03 rad (~1.7°)；若某关节发生物理顶住/卡阻，
# 0.10 rad (~5.7°) 既兼容连续轨迹段衔接（5° ≈ 0.087 rad），又能及时封顶指令超前量，
# 避免像此前 0.15 rad 那样继续硬推把电机顶出堵转故障（err=5）并在跳变回锚时触发下游拒收。
DEFAULT_ANCHOR_DRIFT = 0.10       # rad / 在线流模式下单关节允许的最大指令-实测超前量
DEFAULT_MIN_DURATION_S = 0.4      # s / 短距离微调的最小 S 曲线缓冲时长（estimated），消除极短轨迹的机械冲击
DEFAULT_SMOOTH_PASSES = 3         # 零相位 [0.25, 0.5, 0.25] 拐角平滑轮数（严格保持起终点与限速）
# 起手到序列首点距离超过此估计阈值（约半臂展）时，首段改用 MoveJ 自然过渡，避免长直线 MoveL 折肘擦身
APPROACH_MOVEJ_DIST_M = 0.35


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
    initial_velocity: list[float] | tuple[float, ...] | None = None,
    lower_limits: list[float] | tuple[float, ...] | None = None,
    upper_limits: list[float] | tuple[float, ...] | None = None,
) -> list[tuple[float, ...]]:
    """按各关节最大速度和目标控制频率，对连续关节路径做 S 曲线（Minimum-Jerk）定频重采样。

    使用整条路径统一的时间代价弧长参数化 + 五次多项式时间缩放：
        tau(u) = 10 u^3 - 15 u^4 + 6 u^5,  u in [0, 1]
    - 支持非零初速度 `initial_velocity`（运动中途在线改道时通过解析 C² 边界项
      `(v0 * T) * u * (1 - u)^3 * (1 + 3u)` 无缝衔接当前速度，零加速度跳变，同时严格校验限速与限位）；
    - 中间细分节点无缝连续通过，并可选做零相位二项平滑（[0.25, 0.5, 0.25]）圆滑折线拐角；
    - 严格保证相邻两帧每关节增量不超过 max_velocity[i] / rate_hz，且短距离微调也有足够缓冲时长。
    """
    if not joint_path:
        return []
    pts = [tuple(float(v) for v in p) for p in joint_path]
    if len(pts) == 1 or rate_hz <= 0:
        return pts

    dt = 1.0 / float(rate_hz)
    vel = [max(1e-6, float(v)) for v in max_velocity]
    dof = len(pts[0])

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
    actual_t = steps * dt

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

    # 非零初速度 C² 边界平滑衔接：q_new(u) = q(u) + (v0 * T) * u * (1-u)^3 * (1+3u)
    if initial_velocity is not None and len(initial_velocity) == dof and len(out) >= 3:
        v0 = np.array([float(v) for v in initial_velocity], dtype=np.float64)
        vel_arr = np.array(vel, dtype=np.float64)
        if np.all(np.isfinite(v0)) and float(np.max(np.abs(v0))) > 1e-4:
            v0 = np.clip(v0, -vel_arr, vel_arr)
            base_arr = np.array(out, dtype=np.float64)
            u_grid = np.linspace(0.0, 1.0, len(out), dtype=np.float64)
            basis = u_grid * ((1.0 - u_grid) ** 3) * (1.0 + 3.0 * u_grid)
            delta_v = (actual_t * basis[:, None]) * v0[None, :]
            max_step_allowed = vel_arr * dt + 1e-9
            lo_arr = np.array(lower_limits, dtype=np.float64) if lower_limits is not None else None
            hi_arr = np.array(upper_limits, dtype=np.float64) if upper_limits is not None else None
            # 若叠加初速项导致超速或越界，二分缩小混合比例确保硬约束 100% 满足
            scale = 1.0
            for _ in range(8):
                cand = base_arr + scale * delta_v
                step_ok = bool(np.all(np.abs(np.diff(cand, axis=0)) <= max_step_allowed[None, :]))
                lim_ok = True
                if lo_arr is not None:
                    finite_lo = np.isfinite(lo_arr)
                    if np.any(finite_lo) and bool(np.any(cand[:, finite_lo] < lo_arr[finite_lo] - 1e-6)):
                        lim_ok = False
                if hi_arr is not None:
                    finite_hi = np.isfinite(hi_arr)
                    if np.any(finite_hi) and bool(np.any(cand[:, finite_hi] > hi_arr[finite_hi] + 1e-6)):
                        lim_ok = False
                if step_ok and lim_ok:
                    out = [tuple(float(v) for v in row) for row in cand]
                    out[0] = pts[0]
                    out[-1] = pts[-1]
                    break
                scale *= 0.5

    passes = max(0, int(smooth_passes))
    if passes > 0 and len(out) >= 3:
        arr = np.array(out, dtype=np.float64)
        for _ in range(passes):
            interior = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
            arr[1:-1] = interior
        out = [tuple(float(v) for v in row) for row in arr]
        out[0] = pts[0]
        out[-1] = pts[-1]

    # 最终严格内缩裁剪到 [lo + 1e-5, hi - 1e-5]，消除插值/平滑导致的 1-ULP 浮点越界被下游 ControlSink 拒收
    if lower_limits is not None and upper_limits is not None and out:
        arr = np.array(out, dtype=np.float64)
        lo_arr = np.array(lower_limits, dtype=np.float64)
        hi_arr = np.array(upper_limits, dtype=np.float64)
        finite = np.isfinite(lo_arr) & np.isfinite(hi_arr)
        if np.any(finite):
            margin = np.where((hi_arr[finite] - lo_arr[finite]) > 2e-4, 1e-5, 0.0)
            arr[:, finite] = np.clip(arr[:, finite], lo_arr[finite] + margin, hi_arr[finite] - margin)
            out = [tuple(float(v) for v in row) for row in arr]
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
    collision_checker=None,
    collision_joint_map: dict[str, float] | None = None,
    initial_velocity: list[float] | tuple[float, ...] | None = None,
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
        collision_checker=collision_checker,
        collision_joint_map=collision_joint_map,
        initial_velocity=initial_velocity,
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
    collision_checker=None,
    collision_joint_map: dict[str, float] | None = None,
    initial_velocity: list[float] | tuple[float, ...] | None = None,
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
    approach_traj: tuple[tuple[float, ...], ...] = ()
    wp0, pos_only0 = validated[0]
    if connect_from_current:
        approach_dist = math.sqrt(
            (current_pose[0] - wp0[0]) ** 2
            + (current_pose[1] - wp0[1]) ** 2
            + (current_pose[2] - wp0[2]) ** 2
        )
        if approach_dist > APPROACH_MOVEJ_DIST_M and len(validated) > 1:
            # 起手到序列首点跨度较大（如垂臂直接起手画图）：首段独立做 MoveJ S 曲线过渡，
            # 到达首点自然减速后再启动图形段的独立 S 曲线绘制，避免高速度直接撞进首个拐角。
            approach = solve_joint_space_point(
                solver,
                wp0,
                prev_q,
                rate_hz=rate_hz,
                max_velocity=max_velocity,
                extra_joints=extra_joints,
                elbow_pose=elbow_pose,
                collision_checker=collision_checker,
                collision_joint_map=collision_joint_map,
                initial_velocity=initial_velocity,
            )
            if not approach.ok:
                return SequenceResult(
                    ok=False, waypoints=(), trajectory=(),
                    max_position_error_m=approach.max_position_error_m,
                    max_rotation_error_rad=approach.max_rotation_error_rad,
                    max_joint_step_rad=0.0, failed_index=0,
                    reason=f"第 0 个位姿起手过渡失败：{approach.reason}",
                )
            prev_q = approach.waypoints[-1]
            approach_traj = approach.trajectory
            solved_waypoints.append(prev_q)
            max_pos_err = max(max_pos_err, approach.max_position_error_m)
            max_rot_err = max(max_rot_err, approach.max_rotation_error_rad)
        else:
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
        # 跳过相邻重复航点（如 Agent 传入 [A, B, B, C]），避免插入零长停顿段
        if math.sqrt(sum((wp_b[k] - wp_a[k]) ** 2 for k in range(3))) < 1e-4 and (
            pos_only_b or len(wp_a) < 7 or max(abs(wp_b[k] - wp_a[k]) for k in range(3, 7)) < 1e-4
        ):
            continue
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
                collision_checker=collision_checker,
                collision_joint_map=collision_joint_map,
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
    # 按控制频率自适应平滑轮数（50Hz 时 ~8 轮），消除 2cm 细分步间的冗余臂零空间折线抖动
    eff_smooth = max(int(smooth_passes), int(round(float(rate_hz) / 6.0))) if smooth_passes > 0 else 0
    if approach_traj and len(solved_waypoints) > 2:
        # 起手过渡段与图形绘制段分开做 S 曲线，起手到位后平滑起笔绘制，避免高速冲入首拐角
        draw_waypoints = solved_waypoints[1:]
        if len(draw_waypoints) >= 4 and eff_smooth > 0:
            wp_arr = np.array(draw_waypoints, dtype=np.float64)
            for _ in range(2):
                wp_arr[1:-1] = 0.25 * wp_arr[:-2] + 0.5 * wp_arr[1:-1] + 0.25 * wp_arr[2:]
            draw_waypoints = [tuple(float(v) for v in row) for row in wp_arr]
        draw_traj = resample_joint_trajectory(
            draw_waypoints,
            rate_hz=rate_hz,
            max_velocity=vel,
            min_duration_s=min_duration_s,
            smooth_passes=eff_smooth if len(draw_waypoints) > 2 else 0,
            lower_limits=solver.lower,
            upper_limits=solver.upper,
        )
        traj = list(approach_traj) + (list(draw_traj[1:]) if len(draw_traj) > 1 else [])
    else:
        if len(solved_waypoints) >= 4 and eff_smooth > 0:
            wp_arr = np.array(solved_waypoints, dtype=np.float64)
            for _ in range(2):
                wp_arr[1:-1] = 0.25 * wp_arr[:-2] + 0.5 * wp_arr[1:-1] + 0.25 * wp_arr[2:]
            solved_waypoints = [tuple(float(v) for v in row) for row in wp_arr]
        traj = resample_joint_trajectory(
            solved_waypoints,
            rate_hz=rate_hz,
            max_velocity=vel,
            min_duration_s=min_duration_s,
            smooth_passes=eff_smooth if len(solved_waypoints) > 2 else 0,
            initial_velocity=initial_velocity,
            lower_limits=solver.lower,
            upper_limits=solver.upper,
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
    collision_checker=None,
    collision_joint_map: dict[str, float] | None = None,
    initial_velocity: list[float] | tuple[float, ...] | None = None,
) -> SequenceResult:
    """MoveJ：双种子择优求终点 IK（消除大跨度翻转解支），再在关节空间做 S 曲线平滑直达。"""
    target, pos_only = validate_target(target_pose)
    seed_q = tuple(float(v) for v in seed_joints)
    seed_arr = np.array(seed_q, dtype=np.float64)
    nom_arr = solver._default_nominal

    # 双种子择优：同时尝试当前位形与自然零位，避免从极端高举回落时把 ~180° 翻转构型一路带下来
    candidates = []
    for init_q in (seed_q, nom_arr):
        cand = solver.solve(
            target, init_q,
            extra_joints=extra_joints,
            elbow_pose=elbow_pose,
            collision_checker=collision_checker,
            collision_joint_map=collision_joint_map,
        )
        if cand.converged:
            candidates.append(cand)

    if candidates:
        def _branch_cost(r) -> float:
            q_arr = np.array(r.joints, dtype=np.float64)
            return float(np.linalg.norm(q_arr - seed_arr) + 0.5 * np.linalg.norm(q_arr - nom_arr))

        res = min(candidates, key=_branch_cost)
    else:
        res = solver.solve(
            target, seed_q,
            extra_joints=extra_joints,
            elbow_pose=elbow_pose,
            collision_checker=collision_checker,
            collision_joint_map=collision_joint_map,
        )
        low = np.array([-math.pi if not math.isfinite(lo) else lo for lo in solver.lower], dtype=np.float64)
        high = np.array([math.pi if not math.isfinite(hi) else hi for hi in solver.upper], dtype=np.float64)
        mid = 0.5 * (low + high)
        span = high - low
        for fb in (mid, low + 0.25 * span, low + 0.75 * span):
            alt = solver.solve(
                target, fb,
                extra_joints=extra_joints,
                elbow_pose=elbow_pose,
                collision_checker=collision_checker,
                collision_joint_map=collision_joint_map,
            )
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
        initial_velocity=initial_velocity,
        lower_limits=solver.lower,
        upper_limits=solver.upper,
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


class OneEuroFilter:
    """自适应低通滤波器（Casiez et al. 2012）：静止强去抖、高速低滞后，适合视觉追踪目标平滑。"""

    def __init__(self, min_cutoff: float = 2.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = max(1e-3, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(1e-3, float(d_cutoff))
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self):
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @property
    def velocity(self) -> np.ndarray | None:
        return None if self._dx_prev is None else self._dx_prev.copy()

    def filter(self, x: np.ndarray, t_s: float) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None or len(arr) != len(self._x_prev):
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr)
            self._t_prev = float(t_s)
            return arr.copy()
        dt = float(t_s) - self._t_prev
        if dt <= 1e-6:
            return self._x_prev.copy()
        # 7D 位姿四元数双覆盖对齐，避免符号翻转导致滤波突变
        if len(arr) == 7 and float(np.dot(arr[3:7], self._x_prev[3:7])) < 0.0:
            arr = arr.copy()
            arr[3:7] = -arr[3:7]
        dx = (arr - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-3))
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * arr + (1.0 - a) * self._x_prev
        if len(x_hat) == 7:
            qnorm = float(np.linalg.norm(x_hat[3:7]))
            if qnorm > 1e-9:
                x_hat[3:7] /= qnorm
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t_s)
        return x_hat.copy()


class StreamTracker:
    """在线流式末端位姿连续 IK 跟踪器（用于 control/eef 高速实时视觉伺服）。"""

    def __init__(
        self,
        solver: IKSolver,
        *,
        max_pos_step: float = DEFAULT_MAX_POS_STEP,
        max_rot_step: float = DEFAULT_MAX_ROT_STEP,
        max_joint_jump: float = DEFAULT_MAX_JOINT_JUMP,
        max_delta_per_step: list[float] | tuple[float, ...] | None = None,
        max_accel_per_step: list[float] | tuple[float, ...] | None = None,
        anchor_drift: float = DEFAULT_ANCHOR_DRIFT,
        filter_min_cutoff: float | None = None,
        filter_beta: float = 0.05,
        max_extrapolate_s: float = 0.08,
        differential_pos_threshold_m: float = 0.05,
        differential_rot_threshold_rad: float = 0.15,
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
        self._max_accel = (
            np.array([float(v) for v in max_accel_per_step], dtype=np.float64)
            if max_accel_per_step is not None
            else None
        )
        self._anchor_drift = float(anchor_drift)
        self._filter = (
            OneEuroFilter(min_cutoff=filter_min_cutoff, beta=filter_beta)
            if filter_min_cutoff is not None and filter_min_cutoff > 0.0
            else None
        )
        self._max_extrapolate_s = max(0.0, float(max_extrapolate_s))
        self._diff_pos_thresh = max(0.0, float(differential_pos_threshold_m))
        self._diff_rot_thresh = max(0.0, float(differential_rot_threshold_rad))
        self._last_q: tuple[float, ...] | None = None
        self._last_dq: np.ndarray | None = None
        self._nominal_q: tuple[float, ...] | None = None
        self._last_target: np.ndarray | None = None
        self._last_target_vel: np.ndarray | None = None
        self._last_target_s: float | None = None

    @property
    def last_q(self) -> tuple[float, ...] | None:
        return self._last_q

    @property
    def nominal_q(self) -> tuple[float, ...] | None:
        return self._nominal_q

    def reset(self):
        self._last_q = None
        self._last_dq = None
        self._nominal_q = None
        self._last_target = None
        self._last_target_vel = None
        self._last_target_s = None
        if self._filter is not None:
            self._filter.reset()

    def configure(
        self,
        *,
        max_pos_step: float | None = None,
        max_rot_step: float | None = None,
        max_joint_jump: float | None = None,
        anchor_drift: float | None = None,
    ) -> None:
        """Hot-update streaming safety step / anchor bounds with validation."""
        if max_pos_step is not None:
            self._max_pos_step = float(max_pos_step)
        if max_rot_step is not None:
            self._max_rot_step = float(max_rot_step)
        if max_joint_jump is not None:
            self._max_joint_jump = float(max_joint_jump)
        if anchor_drift is not None:
            self._anchor_drift = float(anchor_drift)

    def predict_target(self, now_s: float) -> tuple[float, ...] | None:
        """在 15–30 Hz 视觉帧间隙做有界速度前馈外推（升频到 50–100 Hz），超限返回 None。"""
        if (
            self._last_target is None
            or self._last_target_s is None
            or self._max_extrapolate_s <= 0.0
        ):
            return None
        dt = float(now_s) - self._last_target_s
        if dt <= 0.0 or dt > self._max_extrapolate_s:
            return None
        pred = self._last_target.copy()
        if self._last_target_vel is not None and len(self._last_target_vel) >= 3:
            # 仅外推平移位置（限幅 3cm 防高速过冲），姿态保持滤波最新值避免四元数漂移
            dp = np.clip(self._last_target_vel[:3] * dt, -0.03, 0.03)
            pred[:3] = pred[:3] + dp
        return tuple(float(v) for v in pred)

    def step(
        self,
        target_pose,
        measured_joints,
        *,
        extra_joints: dict[str, float] | None = None,
        accept_fn=None,
        timestamp_s: float | None = None,
        is_extrapolated: bool = False,
    ) -> tuple[tuple[float, ...] | None, str]:
        """解一拍实时末端位姿（支持 3D 位置与 7D 位姿）。成功返回 (joints, '')，失败返回 (None, reason)。

        可选 `accept_fn(q) -> (ok, reason)` 在提交 `self._last_q` 之前校验候选关节角
        （例如自碰撞检测），若拒绝则不推进 `_last_q`，防止下一拍从碰撞姿态继续外推。
        """
        try:
            target, pos_only = validate_target(target_pose)
        except KinematicsError as exc:
            return None, str(exc)

        target_arr_pose = np.array(target, dtype=np.float64)
        if not is_extrapolated and timestamp_s is not None:
            if self._filter is not None:
                filtered = self._filter.filter(target_arr_pose, timestamp_s)
                self._last_target = filtered
                self._last_target_vel = self._filter.velocity
                self._last_target_s = float(timestamp_s)
                target = tuple(float(v) for v in filtered)
            else:
                if (
                    self._last_target is not None
                    and self._last_target_s is not None
                    and len(self._last_target) == len(target_arr_pose)
                    and (timestamp_s - self._last_target_s) > 1e-4
                ):
                    raw_vel = (target_arr_pose[:3] - self._last_target[:3]) / (timestamp_s - self._last_target_s)
                    self._last_target_vel = (
                        raw_vel
                        if self._last_target_vel is None
                        else 0.5 * raw_vel + 0.5 * self._last_target_vel
                    )
                else:
                    self._last_target_vel = np.zeros(3, dtype=np.float64)
                self._last_target = target_arr_pose.copy()
                self._last_target_s = float(timestamp_s)

        measured = tuple(float(v) for v in measured_joints)
        measured_arr = np.array(measured, dtype=np.float64)
        prev_cmd_arr: np.ndarray | None = None
        if self._last_q is None:
            seed = measured
            # For strongly asymmetric hinge joints (e.g. humanoid elbow [-150 deg, +15 deg])
            # starting right at straight hang q=0, bias the nullspace nominal ~20 deg into
            # the wide natural-flexion side so lifting from rest bends the elbow naturally
            # instead of pulling back toward the straight singularity / +15 deg hyper-extension stop.
            nom_list = list(measured)
            for idx, val in enumerate(nom_list):
                lo_i = float(self._solver.lower[idx])
                hi_i = float(self._solver.upper[idx])
                if math.isfinite(lo_i) and math.isfinite(hi_i) and (hi_i - lo_i) > 1.5:
                    if (hi_i - val) < 0.35 and (val - lo_i) > 1.2:
                        nom_list[idx] = max(lo_i + 0.1, hi_i - 0.55)
                    elif (val - lo_i) < 0.35 and (hi_i - val) > 1.2:
                        nom_list[idx] = min(hi_i - 0.1, lo_i + 0.55)
            self._nominal_q = tuple(nom_list)
            prev_cmd_arr = measured_arr
            self._last_dq = np.zeros(len(measured), dtype=np.float64)
        elif self._max_delta is not None:
            # 限速流式模式下做逐关节平滑防积分饱和：若某关节被物理卡阻导致指令超前实测
            # 超过 anchor_drift，则仅按 max_delta 平滑回拉，绝不整臂单拍大跳回 measured
            # （单拍大跳会被下游 ControlSink 按超速直接拒收，导致卡阻关节持续承受大偏差）。
            prev_cmd_arr = np.array(self._last_q, dtype=np.float64)
            clamped_seed = np.clip(
                prev_cmd_arr,
                measured_arr - self._anchor_drift,
                measured_arr + self._anchor_drift,
            )
            seed_step = np.clip(clamped_seed - prev_cmd_arr, -self._max_delta, self._max_delta)
            seed = tuple(float(v) for v in (prev_cmd_arr + seed_step))
        else:
            # 无速率限幅模式：实测与上一拍指令偏差过大时直接重新锚定回实测
            if _max_abs_diff(measured, self._last_q) > self._anchor_drift:
                seed = measured
                self._last_dq = np.zeros(len(measured), dtype=np.float64)
            else:
                seed = self._last_q

        # Fast O(1) reachability reject before IK so an unreachable distant target
        # (e.g. +5 m away) fails closed immediately instead of creeping.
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

        cur_pose = self._solver.forward(seed, extra_joints=extra_joints)
        pos_dist = math.sqrt(sum((target[i] - cur_pose[i]) ** 2 for i in range(3)))
        rot_dist = 0.0
        if not pos_only:
            dot = abs(sum(target[3 + i] * cur_pose[3 + i] for i in range(4)))
            rot_dist = 2.0 * math.acos(min(1.0, max(0.0, dot)))

        # Aim for high precision (< 2 mm) in free space, but accept up to 10 mm / 0.06 rad
        # in streaming mode so near-reach-boundary poses do not freeze pick right before grasp.
        solve_pos_tol = max(float(self._solver.position_tolerance), 0.002)
        solve_rot_tol = max(float(self._solver.rotation_tolerance), 0.015)
        stream_pos_tol = max(solve_pos_tol, 0.010)
        stream_rot_tol = max(solve_rot_tol, 0.06)
        stream_max_iters = min(int(self._solver.max_iterations), 15)
        q = seed
        last_sub_pose = target
        solve_failed_reason = ""

        # 高速小步长追踪直走 4 步解析微分 DLS IK（<0.2ms，零分支跳变、零 GIL 饱和）
        # 仅在自由空间真正高精度收敛（<= 5 mm 且姿态达标、且非奇异低可操作度）时直出，
        # 否则回退到带奇异逃逸的有界 CLIK（避免直臂起手把肘关节推向 +15° 反折限位）。
        if pos_dist <= self._diff_pos_thresh and (pos_only or rot_dist <= self._diff_rot_thresh):
            res = self._solver.solve_differential(
                target,
                seed,
                extra_joints=extra_joints,
                q_nominal=self._nominal_q,
                steps=4,
            )
            diff_ok = res.converged or (
                res.position_error_m <= min(stream_pos_tol, 5e-3)
                and (pos_only or res.rotation_error_rad <= min(stream_rot_tol, 0.03))
                and res.manipulability >= 1e-3
            )
            if diff_ok:
                jump = _max_abs_diff(res.joints, seed)
                if jump > self._max_joint_jump:
                    solve_failed_reason = (
                        f"在线 IK 触发关节跳变门禁（{jump:.3f} rad > {self._max_joint_jump:.3f} rad）"
                    )
                else:
                    q = res.joints
            else:
                # 奇异或近限位时回退有界迭代 CLIK（<= 15 步防 Jetson CPU 打满）
                res_full = self._solver.solve(
                    target,
                    seed,
                    extra_joints=extra_joints,
                    q_nominal=self._nominal_q,
                    position_tolerance=solve_pos_tol,
                    rotation_tolerance=solve_rot_tol,
                    max_iterations=stream_max_iters,
                )
                ok_full = res_full.converged or (
                    res_full.position_error_m <= stream_pos_tol
                    and (pos_only or res_full.rotation_error_rad <= stream_rot_tol)
                )
                if not ok_full:
                    solve_failed_reason = (
                        f"在线 IK 未收敛（位置残差 {res_full.position_error_m * 1000:.2f} mm，"
                        f"姿态残差 {res_full.rotation_error_rad:.4f} rad）"
                    )
                else:
                    jump = _max_abs_diff(res_full.joints, seed)
                    if jump > self._max_joint_jump:
                        solve_failed_reason = (
                            f"在线 IK 触发关节跳变门禁（{jump:.3f} rad > {self._max_joint_jump:.3f} rad）"
                        )
                    else:
                        q = res_full.joints
        else:
            if pos_only:
                sub_poses = interpolate_position(
                    cur_pose[:3], target[:3],
                    max_pos_step=self._max_pos_step,
                    include_start=False,
                )
            else:
                sub_poses = interpolate_se3(
                    cur_pose, target,
                    max_pos_step=self._max_pos_step,
                    max_rot_step=self._max_rot_step,
                    include_start=False,
                )
            # In rate-limited streaming mode each tick only executes ~1 step anyway;
            # cap to 1 sub-step (~2 cm) so every tick stays strictly O(1) (< 3 ms on Jetson)
            # and never saturates the Python GIL even at joint-limit boundaries.
            if self._max_delta is not None and len(sub_poses) > 1:
                sub_poses = sub_poses[:1]
            last_sub_pose = sub_poses[-1]

            for sub_pose in sub_poses:
                # First try 4-step analytical DLS (< 0.2 ms); fall back to bounded CLIK only if needed
                res_d = self._solver.solve_differential(
                    sub_pose,
                    q,
                    extra_joints=extra_joints,
                    q_nominal=self._nominal_q,
                    steps=4,
                )
                ok_sub = res_d.converged or (
                    res_d.position_error_m <= stream_pos_tol
                    and (pos_only or res_d.rotation_error_rad <= stream_rot_tol)
                )
                if ok_sub:
                    res = res_d
                else:
                    res = self._solver.solve(
                        sub_pose, q,
                        extra_joints=extra_joints,
                        q_nominal=self._nominal_q,
                        position_tolerance=solve_pos_tol,
                        rotation_tolerance=solve_rot_tol,
                        max_iterations=stream_max_iters,
                    )
                    ok_sub = res.converged or (
                        res.position_error_m <= stream_pos_tol
                        and (pos_only or res.rotation_error_rad <= stream_rot_tol)
                    )
                    if not ok_sub and self._nominal_q is not None:
                        res_free = self._solver.solve(
                            sub_pose, q,
                            extra_joints=extra_joints,
                            q_nominal=None,
                            position_tolerance=solve_pos_tol,
                            rotation_tolerance=solve_rot_tol,
                            max_iterations=stream_max_iters,
                        )
                        if res_free.converged or res_free.position_error_m < res.position_error_m:
                            res = res_free
                            ok_sub = res.converged or (
                                res.position_error_m <= stream_pos_tol
                                and (pos_only or res.rotation_error_rad <= stream_rot_tol)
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
            # Single bounded singularity/limit escape (15 iters max) for rate-limited streaming mode
            recovered = False
            if self._max_delta is not None:
                lo = np.where(np.isfinite(self._solver.lower), self._solver.lower, -math.pi)
                hi = np.where(np.isfinite(self._solver.upper), self._solver.upper, math.pi)
                q_mid = 0.5 * (lo + hi)
                seed_arr = np.array(seed, dtype=np.float64)
                q_mid_t = tuple(float(v) for v in q_mid)
                q_seed = tuple(float(v) for v in (seed_arr + 0.25 * (q_mid - seed_arr)))
                alt = self._solver.solve(
                    last_sub_pose,
                    q_seed,
                    extra_joints=extra_joints,
                    q_nominal=q_mid_t,
                    position_tolerance=solve_pos_tol,
                    rotation_tolerance=solve_rot_tol,
                    max_iterations=stream_max_iters,
                )
                if (
                    alt.converged
                    or (
                        alt.position_error_m <= stream_pos_tol
                        and (pos_only or alt.rotation_error_rad <= stream_rot_tol)
                    )
                ) and _max_abs_diff(alt.joints, seed) <= 1.2:
                    q = alt.joints
                    recovered = True
            if not recovered:
                return None, solve_failed_reason

        # Asymmetric-hinge hyper-extension guard (e.g. humanoid elbow [-150 deg, +15 deg]
        # starting at straight hang q=0): if local IK nudged an asymmetric joint toward its
        # narrow hyper-extension stop, prefer the natural interior flexion branch so the arm
        # never gets trapped on the wrong side of the straight-arm singularity.
        if self._max_delta is not None:
            q_flex_seed = list(seed)
            needs_flex_check = False
            for idx in range(len(q)):
                lo_i = float(self._solver.lower[idx])
                hi_i = float(self._solver.upper[idx])
                if not (math.isfinite(lo_i) and math.isfinite(hi_i) and (hi_i - lo_i) > 1.5):
                    continue
                # Narrow positive stop (e.g. [-150 deg, +15 deg]): avoid positive hyper-extension
                if 0.0 <= hi_i <= 0.35 and lo_i <= -1.2 and seed[idx] > -0.25 and q[idx] > 0.01:
                    q_flex_seed[idx] = max(lo_i + 0.2, -0.55)
                    needs_flex_check = True
                # Narrow negative stop (mirror): avoid negative hyper-extension
                elif -0.35 <= lo_i <= 0.0 and hi_i >= 1.2 and seed[idx] < 0.25 and q[idx] < -0.01:
                    q_flex_seed[idx] = min(hi_i - 0.2, 0.55)
                    needs_flex_check = True
            if needs_flex_check:
                q_flex_t = tuple(q_flex_seed)
                alt_flex = self._solver.solve(
                    last_sub_pose,
                    q_flex_t,
                    extra_joints=extra_joints,
                    q_nominal=q_flex_t,
                    position_tolerance=solve_pos_tol,
                    rotation_tolerance=solve_rot_tol,
                    max_iterations=stream_max_iters,
                )
                if (
                    alt_flex.converged
                    or (
                        alt_flex.position_error_m <= stream_pos_tol
                        and (pos_only or alt_flex.rotation_error_rad <= stream_rot_tol)
                    )
                ) and _max_abs_diff(alt_flex.joints, seed) <= 1.2:
                    q = alt_flex.joints

        # 按单拍最大允许步长、可选加速度限幅与逐关节防积分饱和做平滑控制，对齐下游 ControlSink
        def _rate_and_windup_limit(cand_joints) -> tuple[tuple[float, ...], np.ndarray]:
            ref_arr = prev_cmd_arr if prev_cmd_arr is not None else np.array(seed, dtype=np.float64)
            target_arr = np.array(cand_joints, dtype=np.float64)
            raw_delta = target_arr - ref_arr
            if self._max_accel is not None and self._last_dq is not None:
                raw_delta = self._last_dq + np.clip(
                    raw_delta - self._last_dq, -self._max_accel, self._max_accel
                )
            if self._max_delta is None:
                return tuple(float(v) for v in (ref_arr + raw_delta)), raw_delta
            max_ratio = float(np.max(np.abs(raw_delta) / np.maximum(self._max_delta, 1e-9)))
            stepped = ref_arr + ((raw_delta / max_ratio) if max_ratio > 1.0 else raw_delta)
            # 逐关节限制指令相对实测的超前量 <= anchor_drift；若当前已超限，仅按 max_delta 平滑回靠
            bounded = np.clip(
                stepped,
                measured_arr - self._anchor_drift,
                measured_arr + self._anchor_drift,
            )
            final_step = np.clip(bounded - ref_arr, -self._max_delta, self._max_delta)
            return tuple(float(v) for v in (ref_arr + final_step)), final_step

        q, applied_dq = _rate_and_windup_limit(q)

        if accept_fn is not None:
            ok, reject_reason = accept_fn(q)
            if not ok and self._solver.dof > 6:
                base_arr = np.array(q, dtype=np.float64)
                lo = self._solver.lower
                hi = self._solver.upper
                null_basis = self._solver.nullspace_basis(base_arr, extra_joints=extra_joints)
                for n_vec in null_basis:
                    for alpha in (0.30, -0.30, 0.60, -0.60):
                        nom = np.clip(base_arr + alpha * n_vec, lo, hi)
                        nom_t = tuple(float(v) for v in nom)
                        alt = self._solver.solve(
                            last_sub_pose,
                            nom_t,
                            extra_joints=extra_joints,
                            q_nominal=nom_t,
                            position_tolerance=solve_pos_tol,
                            rotation_tolerance=solve_rot_tol,
                            max_iterations=stream_max_iters,
                        )
                        if not (
                            alt.converged
                            or (
                                alt.position_error_m <= stream_pos_tol
                                and (pos_only or alt.rotation_error_rad <= stream_rot_tol)
                            )
                        ):
                            continue
                        if _max_abs_diff(alt.joints, seed) > self._max_joint_jump:
                            continue
                        cand_q, cand_dq = _rate_and_windup_limit(alt.joints)
                        alt_ok, _ = accept_fn(cand_q)
                        if alt_ok:
                            q, applied_dq = cand_q, cand_dq
                            ok = True
                            break
                    if ok:
                        break
            if not ok:
                return None, str(reject_reason or "候选关节角被安全校验拒绝")

        self._last_dq = applied_dq

        self._last_q = q
        return q, ""
