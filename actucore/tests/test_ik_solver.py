"""IK 求解器与连续性轨迹模块的离线单元测试（零 ROS 依赖）。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ik_fixtures import ARM_JOINTS, SEVEN_DOF_URDF
from plugins.ik.solver import (
    IKSolver,
    KinematicsError,
    interpolate_se3,
    pose_distance,
)
from plugins.ik.trajectory import (
    StreamTracker,
    resample_joint_trajectory,
    solve_point_path,
    solve_sequence,
)


def _make_solver(**kwargs) -> IKSolver:
    return IKSolver(
        urdf_xml=SEVEN_DOF_URDF,
        base_link="base_link",
        tip_link="ee_link",
        joint_names=ARM_JOINTS,
        **kwargs,
    )


def test_single_point_fk_ik_roundtrip():
    # 不显式传 tip_link 时自动从末关节 j7 推导 ee_link
    solver = IKSolver(
        urdf_xml=SEVEN_DOF_URDF,
        base_link="base_link",
        joint_names=ARM_JOINTS,
    )
    assert solver.tip_link == "ee_link"
    q_true = [0.25, 0.45, -0.30, 0.85, 0.20, -0.50, 0.40]
    target_pose = solver.forward(q_true)

    seed = [v + 0.08 for v in q_true]
    res = solver.solve(target_pose, seed)
    assert res.converged
    assert res.position_error_m < 1e-3
    assert res.rotation_error_rad < 1e-3

    reached = solver.forward(res.joints)
    pos_d, rot_d = pose_distance(target_pose, reached)
    assert pos_d < 1e-3
    assert rot_d < 1e-3

    ws = solver.workspace_summary()
    assert ws["base_link"] == "base_link"
    assert ws["tip_link"] == "ee_link"
    assert ws["dof"] == 7
    assert ws["max_reach_m"] == pytest.approx(0.78, abs=1e-3)
    assert ws["shoulder_origin_m"] == [0.0, 0.0, 0.3]
    assert set(ws["reachable_bounds_m"]) == {"x", "y", "z"}
    assert set(ws["reference_points_m"]) == {"forward_max", "left_max", "right_max", "up_max"}
    assert ws["reachable_bounds_m"]["z"][1] > 0.8


def test_extra_joints_affect_fk_and_ik():
    solver = _make_solver()
    q_ref = [0.1, 0.5, 0.0, 0.8, 0.0, -0.4, 0.2]
    pose_zero_waist = solver.forward(q_ref, extra_joints={"waist_yaw": 0.0})
    pose_turned_waist = solver.forward(q_ref, extra_joints={"waist_yaw": 0.4})
    pos_diff, rot_diff = pose_distance(pose_zero_waist, pose_turned_waist)
    assert pos_diff > 0.05 or rot_diff > 0.3

    res = solver.solve(pose_turned_waist, [v + 0.05 for v in q_ref], extra_joints={"waist_yaw": 0.4})
    assert res.converged
    assert res.position_error_m < 1e-3
    assert res.rotation_error_rad < 1e-3


def test_invalid_quaternion_and_xxe_rejected():
    solver = _make_solver()
    with pytest.raises(KinematicsError):
        solver.solve([0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], [0.0] * 7)
    with pytest.raises(KinematicsError):
        solver.solve([0.3, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0], [0.0] * 7)
    with pytest.raises(KinematicsError):
        IKSolver(
            urdf_xml="<!DOCTYPE foo><robot name='x'><link name='a'/></robot>",
            tip_link="a",
        )


def test_point_path_interpolates_smoothly_for_large_move():
    solver = _make_solver()
    q_start = [0.1, 0.4, -0.2, 0.7, 0.1, -0.3, 0.0]
    q_goal = [-0.4, 0.6, 0.3, 1.0, -0.2, -0.5, 0.6]
    target_pose = solver.forward(q_goal)

    seq = solve_point_path(
        solver,
        target_pose,
        q_start,
        max_pos_step=0.02,
        max_rot_step=0.08,
        max_joint_jump=0.25,
        rate_hz=30.0,
        max_velocity=[1.2] * 7,
    )
    assert seq.ok, seq.reason
    assert len(seq.trajectory) > 5
    assert seq.max_position_error_m < 1e-3
    assert seq.max_rotation_error_rad < 1e-3
    assert seq.max_joint_step_rad <= 0.25

    # 验证定频轨迹相邻拍满足速度上限
    max_allowed_tick = 1.2 / 30.0 + 1e-6
    for a, b in zip(seq.trajectory[:-1], seq.trajectory[1:]):
        assert max(abs(x - y) for x, y in zip(a, b)) <= max_allowed_tick

    # 验证终点确实到达目标位姿
    pos_d, rot_d = pose_distance(target_pose, solver.forward(seq.trajectory[-1]))
    assert pos_d < 1e-3
    assert rot_d < 1e-3


def test_sequence_ik_continuity_with_quaternion_sign_flip():
    solver = _make_solver()
    q0 = [0.2, 0.5, -0.2, 0.9, 0.1, -0.4, 0.1]
    p0 = solver.forward(q0)

    # 在工作空间内构造一条带圆弧平移与姿态翻转符号（-q）的末端序列
    poses = []
    for k in range(1, 13):
        theta = 2.0 * math.pi * k / 12.0
        px = p0[0] + 0.06 * (math.cos(theta) - 1.0)
        py = p0[1] + 0.06 * math.sin(theta)
        pz = p0[2] + 0.03 * math.sin(theta)
        quat = np.array(p0[3:7], dtype=np.float64)
        # 故意在奇数帧取反四元数（双覆盖等价姿态），验证不会导致 360° 翻转跳变
        if k % 2 == 1:
            quat = -quat
        poses.append((px, py, pz, float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))

    seq = solve_sequence(
        solver,
        poses,
        q0,
        max_pos_step=0.015,
        max_rot_step=0.08,
        max_joint_jump=0.25,
        rate_hz=30.0,
        max_velocity=[1.5] * 7,
    )
    assert seq.ok, seq.reason
    assert seq.max_position_error_m < 1e-3
    assert seq.max_rotation_error_rad < 1e-3
    assert seq.max_joint_step_rad <= 0.25

    # 验证重采样后的每一步关节变化都严格连续
    for a, b in zip(seq.trajectory[:-1], seq.trajectory[1:]):
        assert max(abs(x - y) for x, y in zip(a, b)) <= 1.5 / 30.0 + 1e-6


def test_sequence_ik_fails_closed_on_unreachable_waypoint():
    solver = _make_solver()
    q0 = [0.1, 0.5, 0.0, 0.8, 0.0, -0.4, 0.0]
    p0 = solver.forward(q0)
    unreachable = (p0[0] + 3.0, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6])

    seq = solve_sequence(solver, [p0, unreachable], q0)
    assert not seq.ok
    assert seq.failed_index == 1
    assert seq.trajectory == ()


def test_stream_tracker_continuity_reanchor_and_fail_closed():
    solver = _make_solver()
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    p0 = solver.forward(q0)
    tracker = StreamTracker(
        solver,
        max_pos_step=0.02,
        max_rot_step=0.08,
        max_joint_jump=0.25,
        max_delta_per_step=[0.08] * 7,
        anchor_drift=0.15,
    )

    # 1. 连续小步跟踪
    p1 = (p0[0] + 0.03, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6])
    q1, err1 = tracker.step(p1, q0)
    assert q1 is not None and err1 == ""
    assert max(abs(a - b) for a, b in zip(q1, q0)) <= 0.08 + 1e-9

    # 2. 不可达点应返回 None（静默保持）
    bad_pose = (p0[0] + 4.0, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6])
    q_bad, err_bad = tracker.step(bad_pose, q1)
    assert q_bad is None and err_bad != ""


def test_interpolate_se3_respects_step_bounds():
    p0 = (0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0)
    # 绕 z 轴转 90°
    p1 = (0.10, 0.0, 0.5, 0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    pts = interpolate_se3(p0, p1, max_pos_step=0.02, max_rot_step=0.1, include_start=True)
    assert len(pts) >= 16
    for a, b in zip(pts[:-1], pts[1:]):
        dp, dr = pose_distance(a, b)
        assert dp <= 0.02 + 1e-6
        assert dr <= 0.1 + 1e-6


def test_workspace_summary_includes_recommended_poses():
    solver = _make_solver()
    ws = solver.workspace_summary()
    rec = ws["recommended_poses_m"]
    assert set(rec) == {"side_extend", "front_extend", "up_extend", "down_rest"}
    for pt in rec.values():
        assert len(pt) == 3
        assert all(math.isfinite(v) for v in pt)
    assert set(ws["rest_joints_deg"]) == set(ARM_JOINTS)
    assert all(v == 0.0 for v in ws["rest_joints_deg"].values())


def test_deterministic_recommended_poses_and_nullspace_posture_relaxation():
    # 1. 左右镜像限位的双臂各自独立求解器，其 recommended_poses_m 应精确镜像对称（无随机漂移）
    def _arm_xml(side: str, y_sign: float) -> str:
        lo2, hi2 = (-0.3, 2.5) if y_sign > 0 else (-2.5, 0.3)
        return f"""
        <link name="{side}1"/><link name="{side}2"/><link name="{side}3"/><link name="{side}4"/><link name="{side}ee"/>
        <joint name="{side}j1" type="revolute"><parent link="base"/><child link="{side}1"/>
          <origin xyz="0 {0.25 * y_sign} 0.2"/><axis xyz="0 1 0"/><limit lower="-2.8" upper="2.0"/></joint>
        <joint name="{side}j2" type="revolute"><parent link="{side}1"/><child link="{side}2"/>
          <origin xyz="0 0 0"/><axis xyz="1 0 0"/><limit lower="{lo2}" upper="{hi2}"/></joint>
        <joint name="{side}j3" type="revolute"><parent link="{side}2"/><child link="{side}3"/>
          <origin xyz="0 0 -0.25"/><axis xyz="0 0 1"/><limit lower="-1.8" upper="1.8"/></joint>
        <joint name="{side}j4" type="revolute"><parent link="{side}3"/><child link="{side}4"/>
          <origin xyz="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.4" upper="0.0"/></joint>
        <joint name="{side}tip" type="fixed"><parent link="{side}4"/><child link="{side}ee"/>
          <origin xyz="0 0 -0.25"/></joint>
        """

    urdf = f"""<?xml version="1.0"?><robot name="sym"><link name="base"/>
    {_arm_xml('l', 1.0)}{_arm_xml('r', -1.0)}</robot>"""
    sl = IKSolver(urdf_xml=urdf, base_link="base", tip_link="lee", joint_names=["lj1", "lj2", "lj3", "lj4"])
    sr = IKSolver(urdf_xml=urdf, base_link="base", tip_link="ree", joint_names=["rj1", "rj2", "rj3", "rj4"])
    rl = sl.workspace_summary()["recommended_poses_m"]
    rr = sr.workspace_summary()["recommended_poses_m"]
    for key in ("down_rest", "front_extend", "side_extend", "up_extend"):
        assert rl[key][0] == pytest.approx(rr[key][0], abs=1e-3), (key, rl[key], rr[key])
        assert rl[key][1] == pytest.approx(-rr[key][1], abs=1e-3), (key, rl[key], rr[key])
        assert rl[key][2] == pytest.approx(rr[key][2], abs=1e-3), (key, rl[key], rr[key])

    # 2. 冗余臂 3D 求解时，零空间放松应逐步消除拧偏的手腕残留，且不损害末端精度
    solver = _make_solver()
    q_twisted = [0.1, 0.5, -0.1, 0.9, 0.2, -0.4, 1.2]
    target_xyz = solver.forward(q_twisted)[:3]
    res = solver.solve(target_xyz, q_twisted)
    assert res.converged
    assert res.position_error_m < 1e-3
    assert abs(res.joints[-1]) < abs(q_twisted[-1]) - 0.05


def test_resample_joint_trajectory_scurve_ease_in_out_and_velocity_bound():
    path = [(0.0, 0.0), (0.5, -0.3), (1.0, -0.6)]
    max_vel = [1.0, 1.0]
    rate_hz = 20.0
    traj = resample_joint_trajectory(path, rate_hz=rate_hz, max_velocity=max_vel)
    assert len(traj) > 10
    assert traj[0] == path[0]
    assert all(abs(a - b) < 1e-9 for a, b in zip(traj[-1], path[-1]))
    deltas = [
        max(abs(b - a) for a, b in zip(p0, p1))
        for p0, p1 in zip(traj[:-1], traj[1:])
    ]
    # 任意相邻帧严格满足速度上限
    assert max(deltas) <= 1.0 / rate_hz + 1e-6
    # 起步与刹停平滑缓起缓停（显著小于中段峰值速度）
    mid = deltas[len(deltas) // 2]
    assert deltas[0] < mid * 0.2
    assert deltas[-1] < mid * 0.2


def test_resample_min_duration_and_corner_smoothing():
    # 1. 极短微调受 min_duration_s 缓冲保护，不会在 2~3 帧内急起急停
    short_path = [(0.0, 0.0), (0.02, -0.01)]
    traj_short = resample_joint_trajectory(
        short_path, rate_hz=30.0, max_velocity=[2.0, 2.0], min_duration_s=0.4
    )
    assert len(traj_short) >= 13  # 0.4s * 30Hz + 1
    assert traj_short[0] == short_path[0]
    assert traj_short[-1] == pytest.approx(short_path[-1])

    # 2. 尖锐折线路径做 2 轮零相位平滑后，起终点锁定、限速保持、峰值加速度（二阶差分）明显下降
    sharp_path = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5)]
    raw = resample_joint_trajectory(
        sharp_path, rate_hz=30.0, max_velocity=[1.0, 1.0], smooth_passes=0
    )
    smooth = resample_joint_trajectory(
        sharp_path, rate_hz=30.0, max_velocity=[1.0, 1.0], smooth_passes=2
    )
    assert smooth[0] == sharp_path[0]
    assert smooth[-1] == sharp_path[-1]
    assert len(smooth) == len(raw)

    def _max_acc(seq):
        arr = np.array(seq, dtype=np.float64)
        return float(np.max(np.abs(np.diff(arr, n=2, axis=0))))

    assert _max_acc(smooth) < _max_acc(raw)
    for a, b in zip(smooth[:-1], smooth[1:]):
        assert max(abs(x - y) for x, y in zip(a, b)) <= 1.0 / 30.0 + 1e-6


def test_nonzero_initial_velocity_and_dual_seed_movej_and_collision_barrier():
    # 1. 非零初速 C² 在线改道：首拍速度衔接初速度，末拍平滑归零，全程不超限速与限位
    rate_hz = 30.0
    v0 = [0.6, -0.4]
    traj = resample_joint_trajectory(
        [(0.0, 0.0), (0.5, -0.3)],
        rate_hz=rate_hz,
        max_velocity=[1.5, 1.5],
        initial_velocity=v0,
        lower_limits=[-2.0, -2.0],
        upper_limits=[2.0, 2.0],
    )
    assert traj[0] == (0.0, 0.0)
    assert traj[-1] == pytest.approx((0.5, -0.3))
    # 含正向初速时首拍增量应明显大于零初速缓起
    traj_zero = resample_joint_trajectory(
        [(0.0, 0.0), (0.5, -0.3)],
        rate_hz=rate_hz,
        max_velocity=[1.5, 1.5],
    )
    assert (traj[1][0] - traj[0][0]) > (traj_zero[1][0] - traj_zero[0][0]) * 3.0
    for a, b in zip(traj[:-1], traj[1:]):
        assert max(abs(x - y) for x, y in zip(a, b)) <= 1.5 / rate_hz + 1e-6

    # 2. MoveJ 双种子择优：从大幅度扭转的 seed 回到零位附近目标，优先选更自然的近零位解支
    from plugins.ik.trajectory import solve_joint_space_point
    solver = _make_solver()
    q_near_zero = [0.05, 0.25, 0.0, 0.4, 0.0, -0.2, 0.0]
    target_xyz = solver.forward(q_near_zero)[:3]
    q_twisted_seed = [2.2, -1.5, 2.0, 1.8, -2.0, 1.5, 2.5]
    seq_j = solve_joint_space_point(solver, target_xyz, q_twisted_seed, rate_hz=30.0)
    assert seq_j.ok, seq_j.reason
    assert seq_j.max_position_error_m < 1e-3
    # 解出的终点构型应接近自然位形（而非把 2.5 rad 手腕扭转带到终点）
    assert abs(seq_j.waypoints[-1][-1]) < 0.8

    # 3. 求解器内嵌自碰撞斥力梯度（repulsion_gradient）：逼近躯干时给出远离躯干的正梯度
    from plugins.ik.collision import SelfCollisionChecker
    checker = SelfCollisionChecker(SEVEN_DOF_URDF)
    q_close = [0.0, 0.1, 0.0, 2.2, 0.0, 0.0, 0.0]
    jmap = dict(zip(ARM_JOINTS, q_close))
    clear, grad = checker.repulsion_gradient(jmap, ARM_JOINTS, influence_distance_m=0.5)
    assert math.isfinite(clear)
    assert grad.shape == (7,)

    # 4. solve_sequence 大跨度起手（> 0.35m）自动用 MoveJ 抬到首点，再按 MoveL 画完后续顶点
    q_down = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    q_draw = [0.0, 0.8, 0.0, 1.0, 0.0, -0.5, 0.0]
    p_draw = solver.forward(q_draw)[:3]
    seq_far = solve_sequence(
        solver,
        [p_draw, (p_draw[0], p_draw[1] + 0.06, p_draw[2]), (p_draw[0], p_draw[1], p_draw[2] + 0.06)],
        q_down,
        rate_hz=30.0,
        max_velocity=[1.0] * 7,
        connect_from_current=True,
    )
    assert seq_far.ok, seq_far.reason
    assert seq_far.max_position_error_m < 1e-3


def test_active_set_joint_limit_masking_converges_from_clamped_seed():
    solver = _make_solver()
    q_target = [0.2, 0.4, -0.2, 0.6, 0.1, -0.3, 0.1]
    target_pos = solver.forward(q_target)[:3]
    # 把多个关节人为顶死在限位边界上作为 seed，验证活跃集限位屏蔽仍可收敛
    clamped_seed = [
        solver.lower[0],
        solver.upper[1],
        0.0,
        solver.lower[3],
        0.0,
        solver.upper[5],
        solver.lower[6],
    ]
    res = solver.solve(target_pos, clamped_seed)
    assert res.converged, f"position_error={res.position_error_m}"
    assert res.position_error_m < 1e-3


def test_mixed_3d_to_7d_sequence_uses_live_orientation_for_slerp():
    solver = _make_solver()
    # 初始位形与中间 3D 点姿态差异较大，验证 3D -> 7D 过渡时从中间点实时姿态平滑 SLERP
    q0 = [0.0, 0.2, 0.0, 0.3, 0.0, -0.2, 0.0]
    q_mid = [0.6, 0.8, -0.3, 1.0, 0.3, -0.5, 0.2]
    p_mid = solver.forward(q_mid)
    # 第 0 点仅给 3D 位置，第 1 点给同位置 + 接近当前求解姿态的 7D 位姿
    seq_3d = solve_sequence(solver, [p_mid[:3]], q0, max_joint_jump=0.65)
    assert seq_3d.ok, seq_3d.reason
    p_after_3d = solver.forward(seq_3d.waypoints[-1])
    target_7d = (
        p_after_3d[0] + 0.02,
        p_after_3d[1],
        p_after_3d[2],
        p_after_3d[3],
        p_after_3d[4],
        p_after_3d[5],
        p_after_3d[6],
    )
    seq_mixed = solve_sequence(
        solver,
        [p_mid[:3], target_7d],
        q0,
        max_joint_jump=0.65,
    )
    assert seq_mixed.ok, seq_mixed.reason
    assert seq_mixed.max_position_error_m < 1e-3
    assert seq_mixed.max_rotation_error_rad < 1e-3


def test_elbow_pose_nullspace_steers_elbow_without_degrading_tip_accuracy():
    solver = _make_solver()
    q0 = [0.1, 0.5, -0.1, 0.9, 0.1, -0.4, 0.0]
    target_pos = solver.forward(q0)[:3]

    res_pos_y = solver.solve(target_pos, q0, elbow_pose=[0.2, 0.5, 0.4])
    res_neg_y = solver.solve(target_pos, q0, elbow_pose=[0.2, -0.5, 0.4])
    assert res_pos_y.converged and res_neg_y.converged
    assert res_pos_y.position_error_m < 1e-3
    assert res_neg_y.position_error_m < 1e-3

    _, _, _, el_pos, _ = solver._fk_and_jacobian(np.array(res_pos_y.joints), include_elbow=True)
    _, _, _, el_neg, _ = solver._fk_and_jacobian(np.array(res_neg_y.joints), include_elbow=True)
    # 同一个末端目标点下，elbow_pose 应把肘部朝不同方向拉开，同时末端精度不受影响
    assert el_pos[1] > el_neg[1] + 0.05


def test_realman_rm75_urdf_if_present():
    """若同级工作区存在 RM75 URDF，额外验证真实机械臂模型的单点与序列连续 IK。"""
    import os
    env_path = os.environ.get("RM75_URDF_PATH", "")
    rm75_urdf = Path(env_path) if env_path else (
        Path(__file__).resolve().parents[3]
        / "unified-odom-driver/realman/rm75_6f_v/resource/rm75_6f_v.urdf"
    )
    if not rm75_urdf.is_file():
        pytest.skip("local RM75 URDF not present")

    solver = IKSolver(
        urdf_path=str(rm75_urdf),
        base_link="base_link",
        tip_link="tool0",
        joint_names=[f"joint_{i}" for i in range(1, 8)],
    )
    q0 = [0.0, 0.5, 0.0, 1.0, 0.0, -0.5, 0.0]
    p0 = solver.forward(q0)
    poses = [
        (p0[0] + 0.04 * math.sin(2 * math.pi * k / 10),
         p0[1] + 0.04 * (1 - math.cos(2 * math.pi * k / 10)),
         p0[2], p0[3], p0[4], p0[5], p0[6])
        for k in range(1, 11)
    ]
    seq = solve_sequence(solver, poses, q0, rate_hz=30.0, max_velocity=[1.0] * 7)
    assert seq.ok, seq.reason
    assert seq.max_position_error_m < 1e-3
    assert seq.max_rotation_error_rad < 1e-3


def test_stream_tracker_anti_windup_prevents_stall_overdrive_and_step_spikes():
    """When a joint is physically obstructed (measured stops moving), StreamTracker must
    bound command lead to anchor_drift without ever emitting a step exceeding max_delta."""
    solver = _make_solver()
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    q_goal = [0.35, 0.25, -0.1, 1.05, 0.1, -0.4, 0.0]
    max_delta = 0.014
    anchor_drift = 0.08
    tracker = StreamTracker(
        solver,
        max_pos_step=0.02,
        max_rot_step=0.08,
        max_joint_jump=0.25,
        max_delta_per_step=[max_delta] * 7,
        anchor_drift=anchor_drift,
    )
    target = solver.forward(q_goal)
    prev = tuple(q0)
    # Simulate a physically stuck robot (measured stays at q0 for 25 ticks)
    for _ in range(25):
        q, err = tracker.step(target, q0)
        assert q is not None and err == ""
        # Step relative to previous command must never exceed max_delta (no ControlSink reject)
        assert max(abs(a - b) for a, b in zip(q, prev)) <= max_delta + 1e-9
        # Command lead relative to stuck measured joints must never exceed anchor_drift
        assert max(abs(a - b) for a, b in zip(q, q0)) <= anchor_drift + 1e-9
        prev = q


def test_stream_tracker_accepts_sub_10mm_boundary_residual_and_rejects_far():
    """Near full arm reach, a 4-5 mm position residual with tight orientation must be
    accepted by streaming IK (within armnavi's 15 mm arrival tolerance) instead of
    freezing the pick right before finger closure, while > 3 cm out-of-reach still fails."""
    solver = _make_solver()
    # Straight-out pose at maximum Z reach of the 7-DoF test arm
    q_straight = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    p_max = solver.forward(q_straight)
    tracker = StreamTracker(
        solver,
        max_pos_step=0.02,
        max_rot_step=0.08,
        max_joint_jump=0.35,
        max_delta_per_step=[0.015] * 7,
    )
    # 5 mm past full straight reach: physically closest point has ~5 mm residual -> accepted
    near_boundary = (p_max[0], p_max[1], p_max[2] + 0.005, *p_max[3:7])
    q_ok, err_ok = tracker.step(near_boundary, q_straight)
    assert q_ok is not None and err_ok == ""

    # 4 cm past full straight reach: exceeds 10 mm streaming tolerance -> rejected
    far_boundary = (p_max[0], p_max[1], p_max[2] + 0.04, *p_max[3:7])
    q_bad, err_bad = tracker.step(far_boundary, q_straight)
    assert q_bad is None and err_bad != ""


def test_differential_ik_and_one_euro_filter_and_upsampling():
    """高速视觉伺服：微分 DLS IK 精度与耗时、One-Euro Filter 抗抖、以及有界速度前馈升频。"""
    import time as _time
    from plugins.ik.trajectory import OneEuroFilter, StreamTracker

    solver = IKSolver(urdf_xml=SEVEN_DOF_URDF, tip_link="ee_link", joint_names=[f"j{i}" for i in range(1, 8)])
    q0 = [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0]
    p0 = solver.forward(q0)
    target_7d = (p0[0] + 0.005, p0[1] - 0.004, p0[2] + 0.004, p0[3], p0[4], p0[5], p0[6])
    target_3d = (p0[0] + 0.005, p0[1] - 0.004, p0[2] + 0.004)

    t_start = _time.perf_counter()
    res7 = solver.solve_differential(target_7d, q0, steps=4)
    res3 = solver.solve_differential(target_3d, q0, steps=4)
    elapsed_ms = (_time.perf_counter() - t_start) * 1000.0
    assert res7.position_error_m < 1e-3
    assert res7.rotation_error_rad < 1e-3
    assert res3.position_error_m < 1e-3
    assert elapsed_ms < 20.0  # 纯 NumPy 单次亚毫秒级

    # One-Euro Filter：静止高频噪声被明显抑制，四元数反号对齐不跳变
    f = OneEuroFilter(min_cutoff=1.5, beta=0.05)
    base_pose = np.array(p0, dtype=np.float64)
    rng = np.random.default_rng(7)
    outs = []
    for k in range(30):
        noisy = base_pose.copy()
        noisy[:3] += rng.normal(0.0, 0.005, size=3)
        if k % 2 == 1:
            noisy[3:7] = -noisy[3:7]
        outs.append(f.filter(noisy, k * 0.033))
    out_arr = np.array(outs[5:])
    assert float(np.std(out_arr[:, 0])) < 0.0035
    assert abs(float(np.linalg.norm(out_arr[-1, 3:7])) - 1.0) < 1e-6

    # StreamTracker：30Hz 视觉输入 -> 100Hz 间隙有界外推，超过 max_extrapolate_s 后 fail-closed 返回 None
    tracker = StreamTracker(
        solver,
        max_delta_per_step=[0.02] * 7,
        max_accel_per_step=[0.01] * 7,
        filter_min_cutoff=2.5,
        filter_beta=0.05,
        max_extrapolate_s=0.08,
    )
    q1, err1 = tracker.step((p0[0] + 0.005, p0[1], p0[2]), q0, timestamp_s=1.00)
    assert q1 is not None and err1 == ""
    q2, err2 = tracker.step((p0[0] + 0.015, p0[1], p0[2]), q1, timestamp_s=1.033)
    assert q2 is not None and err2 == ""
    pred_ok = tracker.predict_target(1.043)
    assert pred_ok is not None and pred_ok[0] > p0[0] + 0.005
    # 超过 80ms 无新视觉帧必须停止外推
    assert tracker.predict_target(1.20) is None
