"""IK 卡片运动规划、自碰撞轨迹预检、单臂与多臂同步动作编排。"""

from __future__ import annotations

import logging
import math

from .collision import SelfCollisionChecker
from .solver import (
    IKSolver,
    KinematicsError,
    _rpy_to_matrix,
    matrix_to_quat,
    quat_to_matrix,
    validate_pose,
)
from .trajectory import (
    DEFAULT_MAX_JOINT_JUMP,
    DEFAULT_MAX_POS_STEP,
    DEFAULT_MAX_ROT_STEP,
    DEFAULT_MIN_DURATION_S,
    DEFAULT_SMOOTH_PASSES,
    SequenceResult,
    generate_circle_waypoints,
    generate_three_point_arc_waypoints,
    resample_joint_trajectory,
    solve_joint_space_point,
    solve_point_path,
    solve_sequence,
)

log = logging.getLogger(__name__)

# auto 模式下目标距离超过约半臂展（估计值 0.45 m）时优先自然快速的 MoveJ，中短距离优先精确直线 MoveL
MOVEJ_AUTO_DIST_M = 0.45


class _IKPlanningMixin:
    """挂接到 IKPlugin 的运动规划与动作执行混入类。"""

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
        # 几何余量下界自适应跳过（基于当前 URDF 求解器实际 max_reach_m 推导的保守上界）：
        # 对臂展为 L 的旋转关节链，任意连杆点的位移严格 <= L * sum(|dq_i|)；
        # 仅当 L > 0 且 last_clear >= 0.06m 且 cum_dq * L < (last_clear - 0.04) 时跳过中间帧（首尾帧必检）。
        reach_bound = max(
            (float(s.workspace_summary().get("max_reach_m") or 0.0) for s in self._solvers.values()),
            default=0.0,
        )
        items = list(step_jmaps)
        last_idx = len(items) - 1
        last_checked_jmap: dict[str, float] | None = None
        last_checked_clear = 0.0
        for pos_i, (step_idx, jmap) in enumerate(items):
            if (
                reach_bound > 0.0
                and 0 < pos_i < last_idx
                and last_checked_jmap is not None
                and last_checked_clear >= 0.06
            ):
                if active_joints:
                    cum_dq = sum(abs(jmap.get(jn, 0.0) - last_checked_jmap.get(jn, 0.0)) for jn in active_joints)
                else:
                    cum_dq = sum(abs(jmap.get(jn, 0.0) - last_checked_jmap.get(jn, 0.0)) for jn in jmap)
                if cum_dq * reach_bound < (last_checked_clear - 0.04):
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
        periodic: bool = False,
    ) -> dict[str, tuple[tuple[float, ...], ...]]:
        """将多臂轨迹按最长一臂的时长对齐，使各臂同起同落（保持各自速度上限与拐角平滑）。"""
        max_len = max((len(traj) for _, _, _, traj in arm_plans.values()), default=0)
        if max_len <= 1 or len(arm_plans) <= 1:
            return {name: traj for name, (_, _, _, traj) in arm_plans.items()}
        target_duration_s = (max_len - 1) / max(1.0, self._rate_hz)
        eff_smooth = max(DEFAULT_SMOOTH_PASSES, int(round(self._rate_hz / 6.0)))
        synced: dict[str, tuple[tuple[float, ...], ...]] = {}
        for name, (solver, arm_slice, waypoints, traj) in arm_plans.items():
            if len(traj) < max_len and len(waypoints) >= 2:
                vel = self._scaled_velocity(arm_slice, solver.dof, speed_scale)
                new_traj = resample_joint_trajectory(
                    list(waypoints),
                    rate_hz=self._rate_hz,
                    max_velocity=vel,
                    min_duration_s=target_duration_s,
                    smooth_passes=eff_smooth if len(waypoints) > 2 else 0,
                    initial_velocity=None if periodic else self._current_arm_velocity(name, solver.dof),
                    lower_limits=solver.lower,
                    upper_limits=solver.upper,
                    periodic=periodic,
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
                    seq, loop_seq = self._plan_loop_sequence(
                        solver, arc_pts, seed,
                        ping_pong=ping_pong,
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
                        seq, loop_seq = self._plan_loop_sequence(
                            solver, seq_poses, seed,
                            ping_pong=ping_pong,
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
                synced_loops = self._sync_arm_trajectories(loop_raw, speed_scale=speed_scale, periodic=True)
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
        first_xyz = pts[0][:3]
        last_xyz = pts[-1][:3]
        closed_gap = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(first_xyz, last_xyz)))
        cycle = pts + ([pts[0]] if closed_gap > 1e-4 else [])
        if repeat == -1:
            return cycle
        return cycle + cycle[1:] * (repeat - 1)

    def _plan_loop_sequence(
        self,
        solver: IKSolver,
        poses: list,
        seed: tuple[float, ...],
        *,
        ping_pong: bool = False,
        max_pos_step: float,
        max_rot_step: float,
        max_joint_jump: float,
        max_velocity: list[float],
        extra=None,
        col_checker=None,
        col_jmap=None,
        init_vel=None,
    ):
        """为 repeat=-1 无限循环规划「起手过渡段 + 关节空间严格闭合的周期段」。

        关键保障：
        1. 关节空间首尾闭合（消除 7-DOF 冗余臂零空间漂移导致跨圈关节跳变被 ControlSink 拒收）；
        2. 周期段采用 periodic=True 匀速弧长参数化 + 环形零相位平滑，消除每圈接缝 S 曲线归零停顿。
        """
        cycle_poses = self._expand_sequence_poses(poses, repeat=-1, ping_pong=ping_pong)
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
        q_start = approach.trajectory[-1] if approach.trajectory else seed

        if ping_pong and len(poses) >= 2:
            # 往返模式仅求解前半程并在关节空间精确镜像，天然零零空间漂移且往返臂形完全一致
            fwd_seq = solve_sequence(
                solver,
                poses[1:],
                q_start,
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
            if not fwd_seq.ok:
                return approach, fwd_seq
            w_fwd = list(fwd_seq.waypoints)
            closed_wps = w_fwd + list(reversed(w_fwd[:-1]))
            loop_meta = fwd_seq
        else:
            loop_targets = cycle_poses[1:] if len(cycle_poses) > 1 else [cycle_poses[0]]
            raw_seq = solve_sequence(
                solver,
                loop_targets,
                q_start,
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
            if not raw_seq.ok:
                return approach, raw_seq
            w_raw = list(raw_seq.waypoints)
            if len(w_raw) >= 2:
                # 将 7-DOF 冗余臂单圈末端的零空间漂移线性匀摊到整圈，确保首尾关节角严格闭合
                drift = [a - b for a, b in zip(w_raw[0], w_raw[-1])]
                denom = float(len(w_raw) - 1)
                closed_wps = []
                for idx, q in enumerate(w_raw):
                    frac = idx / denom
                    closed_wps.append(tuple(
                        min(hi, max(lo, v + frac * d))
                        for v, d, lo, hi in zip(q, drift, solver.lower, solver.upper)
                    ))
                closed_wps[0] = w_raw[0]
                closed_wps[-1] = w_raw[0]
            else:
                closed_wps = w_raw
            loop_meta = raw_seq

        eff_smooth = max(DEFAULT_SMOOTH_PASSES, int(round(self._rate_hz / 6.0)))
        loop_traj = resample_joint_trajectory(
            closed_wps,
            rate_hz=self._rate_hz,
            max_velocity=max_velocity,
            smooth_passes=eff_smooth if len(closed_wps) > 2 else 0,
            lower_limits=solver.lower,
            upper_limits=solver.upper,
            periodic=True,
        )
        # 环形平滑可能轻微微调 loop_traj[0]（~1mm），将起手段终点精确对齐到 loop_traj[0]
        if loop_traj:
            app_wps = (list(approach.waypoints[:-1]) + [loop_traj[0]]) if len(approach.waypoints) >= 2 else [seed, loop_traj[0]]
            app_traj = resample_joint_trajectory(
                app_wps,
                rate_hz=self._rate_hz,
                max_velocity=max_velocity,
                min_duration_s=DEFAULT_MIN_DURATION_S,
                smooth_passes=eff_smooth if len(app_wps) > 2 else 0,
                initial_velocity=init_vel,
                lower_limits=solver.lower,
                upper_limits=solver.upper,
                periodic=False,
            )
            approach = SequenceResult(
                ok=True,
                waypoints=tuple(app_wps),
                trajectory=tuple(app_traj),
                max_position_error_m=approach.max_position_error_m,
                max_rotation_error_rad=approach.max_rotation_error_rad,
                max_joint_step_rad=approach.max_joint_step_rad,
            )
        loop_seq = SequenceResult(
            ok=True,
            waypoints=tuple(closed_wps),
            trajectory=tuple(loop_traj),
            max_position_error_m=loop_meta.max_position_error_m,
            max_rotation_error_rad=loop_meta.max_rotation_error_rad,
            max_joint_step_rad=loop_meta.max_joint_step_rad,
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
            seq, loop_seq = self._plan_loop_sequence(
                solver, poses, seed,
                ping_pong=ping_pong,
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
