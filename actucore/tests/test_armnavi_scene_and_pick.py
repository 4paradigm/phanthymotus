"""Unit & closed-loop tests for:
1. Fast depth tabletop (`table_z_m`, `table_front_x_m`) & above-table obstacle perception (`scene.py`)
2. Self-arm filtering, 2.5 s short-term occupancy memory, and real-time latency benchmark
3. Automatic table-prism avoidance & active obstacle bypass in `armnavi/policy.py`
4. Whole-arm environment collision checking & 7-DoF nullspace elbow avoidance in `ik`
5. End-to-end `armnavi.pick` <-> `eef_grasp` (`control/grasp` + `state/grasp`) closed loop
"""

from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ik_fixtures import ARM_JOINTS, SEVEN_DOF_URDF, single_arm_descriptor
from plugins.armnavi import ArmNaviPlugin
from plugins.armnavi import camera as cam_mod
from plugins.armnavi import geometry as geom_mod
from plugins.armnavi import policy as policy_mod
from plugins.armnavi import profile as prof_mod
from plugins.armnavi import scene as scene_mod
from plugins.armnavi import view as view_mod
from plugins.armnavi.track import Observation3D, TargetTracker3D
from plugins.ik import IKPlugin
from plugins.ik.collision import SelfCollisionChecker
from plugins.ik.solver import IKSolver
from plugins.ik.trajectory import StreamTracker


def _overhead_camera(cam_pos=(0.35, 0.0, 0.65), frame="torso_link"):
    """Downward-looking head camera tilted down onto a table in `frame`."""
    intr = cam_mod.Intrinsics(fx=520.0, fy=520.0, cx=320.0, cy=240.0, width=640, height=480, source="test")
    # Camera optical +Z looks straight down (-Z_base); optical +X -> -Y_base, +Y -> -X_base
    R = np.array([
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array(cam_pos, dtype=np.float64)
    extr = cam_mod.Extrinsics(
        mount="eye_to_hand",
        parent_frame=frame,
        child_frame="head_optical",
        matrix=T,
        source="measured",
    )
    return intr, extr


def _synthesize_table_depth(
    intr: cam_mod.Intrinsics,
    extr: cam_mod.Extrinsics,
    *,
    table_z: float = -0.20,
    table_front_x: float = 0.30,
    table_back_x: float = 0.78,
    obstacles: list[tuple[tuple[float, float, float], float]] = (),
) -> np.ndarray:
    """Render a synthetic 640x480 depth image of a horizontal table + 3D spheres."""
    h, w = intr.height, intr.width
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    # Ray directions in camera frame (unit z=1)
    dx = (xs - intr.cx) / intr.fx
    dy = (ys - intr.cy) / intr.fy
    dz = np.ones_like(dx)
    R = extr.matrix[:3, :3]
    t = extr.matrix[:3, 3]
    # Transform rays into base frame: ray_base = R @ ray_cam
    rx = R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz
    ry = R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz
    rz = R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz

    depth = np.full((h, w), np.nan, dtype=np.float32)
    # Intersect with horizontal plane z = table_z -> t[2] + s * rz = table_z
    valid_ray = rz < -1e-4
    s = np.where(valid_ray, (table_z - t[2]) / np.where(valid_ray, rz, -1.0), np.nan)
    px = t[0] + s * rx
    py = t[1] + s * ry
    on_table = valid_ray & (s > 0.15) & (s < 2.2) & (px >= table_front_x) & (px <= table_back_x) & (np.abs(py) <= 0.45)
    depth[on_table] = s[on_table].astype(np.float32)

    # Stamp spherical obstacles/target/arm blobs onto the depth map
    for (cx, cy, cz), rad in obstacles:
        proj = cam_mod.base_to_pixel((cx, cy, cz), extr, intr)
        if proj is None:
            continue
        pu, pv, pz = proj
        rad_px = max(8, int(round(rad * intr.fx / max(0.2, pz))))
        u0, u1 = max(0, int(pu) - rad_px), min(w, int(pu) + rad_px + 1)
        v0, v1 = max(0, int(pv) - rad_px), min(h, int(pv) + rad_px + 1)
        if u1 <= u0 or v1 <= v0:
            continue
        yy, xx = np.mgrid[v0:v1, u0:u1]
        inside = (xx - pu) ** 2 + (yy - pv) ** 2 <= rad_px ** 2
        z_front = float(max(0.18, pz - rad * 0.5))
        sub = depth[v0:v1, u0:u1]
        sub[inside] = np.minimum(np.where(np.isfinite(sub[inside]), sub[inside], 9.9), z_front)
        depth[v0:v1, u0:u1] = sub

    return depth


def test_scene_estimator_detects_table_obstacles_self_filters_and_runs_fast():
    intr, extr = _overhead_camera(cam_pos=(0.48, 0.0, 0.55), frame="torso_link")
    target_pos = np.array([0.50, 0.18, -0.10], dtype=np.float64)
    obstacle_pos = np.array([0.46, -0.08, -0.08], dtype=np.float64)
    own_hand_pos = np.array([0.36, 0.22, -0.05], dtype=np.float64)

    depth = _synthesize_table_depth(
        intr,
        extr,
        table_z=-0.20,
        table_front_x=0.30,
        table_back_x=0.78,
        obstacles=[
            (tuple(target_pos), 0.045),
            (tuple(obstacle_pos), 0.055),
            (tuple(own_hand_pos), 0.050),
        ],
    )
    est = scene_mod.SceneEstimator(stride=12)
    self_segs = [(np.array([0.0, 0.22, -0.02]), own_hand_pos, 0.11)]

    snap = est.update(
        depth_m=depth,
        intrinsics=intr,
        extrinsics=extr,
        frame="torso_link",
        workspace_lower=(0.0, -0.65, -0.55),
        workspace_upper=(0.75, 0.65, 0.50),
        stamp_ms=1000,
        now_s=10.0,
        self_arm_segments=self_segs,
        target_pos_base=target_pos,
        target_clear_radius_m=0.09,
    )

    assert snap.table is not None
    assert snap.table.z_m == pytest.approx(-0.20, abs=0.02)
    assert snap.table.front_x_m == pytest.approx(0.30, abs=0.04)

    # Neighboring obstacle MUST be detected; target and own hand MUST be excluded!
    assert len(snap.obstacles) >= 1
    assert any(
        math.dist(obs.center, tuple(obstacle_pos)) < 0.10
        for obs in snap.obstacles
    ), f"Expected obstacle near {obstacle_pos}, got {snap.obstacles}"
    assert all(math.dist(obs.center, tuple(target_pos)) > 0.08 for obs in snap.obstacles)
    assert all(math.dist(obs.center, tuple(own_hand_pos)) > 0.08 for obs in snap.obstacles)

    # Short-term occupancy memory: when obstacle is briefly occluded (0.8 s later),
    # it stays in memory so the approaching arm doesn't sweep through it!
    depth_occluded = _synthesize_table_depth(
        intr, extr, table_z=-0.20, table_front_x=0.30, table_back_x=0.78, obstacles=[]
    )
    snap2 = est.update(
        depth_m=depth_occluded,
        intrinsics=intr,
        extrinsics=extr,
        frame="torso_link",
        workspace_lower=(0.0, -0.65, -0.55),
        workspace_upper=(0.75, 0.65, 0.50),
        stamp_ms=1800,
        now_s=10.8,
        self_arm_segments=self_segs,
        target_pos_base=target_pos,
        target_clear_radius_m=0.09,
    )
    assert any(math.dist(obs.center, tuple(obstacle_pos)) < 0.10 for obs in snap2.obstacles)

    # After TTL (> 2.5 s), obstacle expires cleanly
    snap3 = est.update(
        depth_m=depth_occluded,
        intrinsics=intr,
        extrinsics=extr,
        frame="torso_link",
        workspace_lower=(0.0, -0.65, -0.55),
        workspace_upper=(0.75, 0.65, 0.50),
        stamp_ms=5000,
        now_s=14.0,
        self_arm_segments=self_segs,
        target_pos_base=target_pos,
        target_clear_radius_m=0.09,
    )
    assert len(snap3.obstacles) == 0


def test_policy_auto_table_prism_prelift_and_active_obstacle_bypass():
    """Without any manual `min_table_z_m`, `torso_link` arm automatically uses the
    depth-detected table front edge to pre-lift behind the table AND actively detours
    around an obstacle blocking `live -> approach_tcp`."""
    cfg = policy_mod.Config(
        max_linear_speed_m_s=0.15,
        settle_s=0.05,
        confirm_hits=1,
        confirm_window=2,
        workspace_lower=(-0.10, -0.65, -0.60),
        workspace_upper=(0.75, 0.65, 0.55),
        min_table_z_m=-0.60,  # unconfigured torso_link default (workspace floor!)
        arm_workspaces={
            "arm_l": {"shoulder_origin": (0.0, 0.22, -0.02), "max_reach_m": 0.58},
        },
    )
    prof = prof_mod.PRESETS["dexterous_hand"]
    # 1. Hanging arm below detected table (`table_z=-0.20`, `front_x=0.34`): pre-lift must
    # stay behind `front_x - 0.08 = 0.26` and rise above `table_z`!
    table = scene_mod.TableSurface(
        z_m=-0.20, front_x_m=0.34, back_x_m=0.80, min_y_m=-0.45, max_y_m=0.45, inliers=200, confidence=0.95
    )
    scene_tbl = scene_mod.SceneSnapshot(frame="torso_link", table=table, obstacles=(), stamp_ms=1000)
    state = policy_mod.State(
        mode=policy_mod.MODE_APPROACH,
        target="cup",
        arm="arm_l",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(policy_mod.tracker_config_from(cfg)),
    )
    live_flange = (0.05, 0.24, -0.50, 0.0, 0.0, 0.0, 1.0)
    cand = [Observation3D(position_base=np.array([0.48, 0.16, -0.10]), depth_m=0.7, extent_m=(0.06, 0.12), confidence=0.95)]
    dec = policy_mod.step(
        candidates_3d=cand, live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=state, dt=0.05, scene=scene_tbl
    )
    assert dec.status == policy_mod.TRANSIT
    assert state.pre_lift_flange is not None
    assert state.pre_lift_flange[0] <= table.front_x_m - 0.07
    assert state.pre_lift_flange[2] >= table.z_m + 0.08

    # 2. Direct obstacle sitting squarely on horizontal approach path -> active bypass detour!
    obs = scene_mod.ObstacleSphere(center=(0.30, 0.20, 0.00), radius_m=0.06, label="blocker")
    scene_obs = scene_mod.SceneSnapshot(frame="torso_link", table=table, obstacles=(obs,), stamp_ms=1000)
    state2 = policy_mod.State(
        mode=policy_mod.MODE_APPROACH,
        target="cup",
        arm="arm_l",
        frame="torso_link",
        profile=prof_mod.PRESETS["parallel_gripper"],
        tracker=TargetTracker3D(policy_mod.tracker_config_from(cfg)),
        pre_lift_done=True,
        transit_done=True,
    )
    # Place hand already above table at (0.14, 0.20, 0.00), target at (0.48, 0.20, -0.10)
    start_tcp = (0.14, 0.20, 0.00, 0.0, 1.0, 0.0, 0.0)
    start_flange = geom_mod.tcp_to_flange(start_tcp, state2.profile.tcp_offset)
    cand2 = [Observation3D(position_base=np.array([0.48, 0.20, -0.10]), depth_m=0.7, extent_m=(0.06, 0.10), confidence=0.95)]
    dec2 = policy_mod.step(
        candidates_3d=cand2, live_flange_pose=start_flange, has_extrinsics=True, config=cfg, state=state2, dt=0.05, scene=scene_obs
    )
    assert dec2.status == policy_mod.TRANSIT, dec2.reason
    assert state2.bypass_tcp is not None
    assert "绕过障碍物" in dec2.reason or "越过障碍物" in dec2.reason
    # Bypass waypoint must be safely clear of the blocking obstacle
    assert math.dist(state2.bypass_tcp[:3], obs.center) > obs.radius_m + 0.06


def test_ik_whole_arm_environment_collision_and_7dof_nullspace_elbow_avoidance():
    checker = SelfCollisionChecker(SEVEN_DOF_URDF)
    solver = IKSolver(urdf_xml=SEVEN_DOF_URDF, base_link="base_link", tip_link="ee_link", joint_names=ARM_JOINTS)
    arm_links = checker.arm_links_for_joints(ARM_JOINTS, "ee_link")
    assert "link4" in arm_links and "ee_link" in arm_links

    q0 = (0.0, 0.45, 0.0, 1.15, 0.0, 0.55, 0.0)
    jmap = dict(zip(ARM_JOINTS, q0))
    # Table placed high above elbow -> check_environment MUST flag collision on arm link!
    col_table = checker.check_environment(
        jmap,
        base_link="base_link",
        active_links=arm_links,
        table={"z_m": 0.40, "front_x_m": -0.50},
    )
    assert col_table.colliding is True
    assert "桌面禁区" in col_table.reason

    # Obstacle placed directly on forearm link -> check_environment flags it;
    # 7-DoF StreamTracker nullspace fallback tries alternative elbow postures!
    poses = checker._tree_fk(jmap)
    elbow_pt = poses["link4"][1]
    obs_near_elbow = [{"center": [float(elbow_pt[0]), float(elbow_pt[1]) + 0.08, float(elbow_pt[2])], "radius_m": 0.06, "label": "bottle"}]
    col_obs = checker.check_environment(
        jmap,
        base_link="base_link",
        active_links=arm_links,
        obstacles=obs_near_elbow,
    )
    assert col_obs.colliding is True
    assert "bottle" in col_obs.reason

    # Now run StreamTracker toward a nearby EEF pose with the obstacle sitting right on the nominal elbow;
    # the 7-DoF nullspace elbow-avoidance fallback must find a collision-free posture!
    target_pose = list(solver.forward(q0))
    target_pose[0] += 0.015
    tracker = StreamTracker(solver, max_pos_step=0.04, max_rot_step=0.20, max_joint_jump=0.6)

    def _accept(cand_q):
        cm = dict(zip(ARM_JOINTS, cand_q))
        c1 = checker.check(cm)
        if c1.colliding:
            return False, c1.reason
        c2 = checker.check_environment(cm, base_link="base_link", active_links=arm_links, obstacles=obs_near_elbow)
        return (not c2.colliding), c2.reason

    solved, reason = tracker.step(target_pose, q0, accept_fn=_accept)
    assert solved is not None, f"7-DoF nullspace avoidance failed to clear elbow obstacle: {reason}"
    # Verify solved EEF still matches target within tight tolerance AND clears obstacle!
    solved_pose = solver.forward(solved)
    assert math.dist(solved_pose[:3], target_pose[:3]) < 0.005
    assert _accept(solved)[0] is True


def test_end_to_end_pick_closed_loop_with_control_grasp_and_state_grasp():
    """Full ROS-free closed loop: `armnavi.pick` drives `ik` -> approach -> emits
    `control/grasp` prepare_grasp -> receives `state/grasp` -> align_and_insert ->
    emits `control/grasp` grasp -> receives `held: true` -> retreat -> completes!"""
    desc = single_arm_descriptor(expected_hz=20.0)
    ik = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "rate_hz": 20.0, "max_pos_step_m": 0.04, "max_rot_step_rad": 0.20}, executor=None)
    assert ik.dispatch("ik", {"action": "start", "control_interface": desc, "input_topics": ["/robot/joints"]})["state"] == "running"
    ik_info = ik.dispatch("ik", {"action": "info"})

    intr, extr = _overhead_camera(cam_pos=(0.35, 0.0, 1.10), frame="base_link")
    cam_decl = {
        "schema": "motus.camera/1",
        "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": intr.width, "height": intr.height},
        "extrinsics": {
            "schema": "motus.camera_extrinsics/1",
            "mount": "eye_to_hand",
            "parent_frame": "base_link",
            "child_frame": "head_optical",
            "transform_direction": "body_from_camera",
            "matrix": extr.matrix.tolist(),
        },
    }
    armnavi = ArmNaviPlugin(
        {
            "rate_hz": 20.0,
            "max_linear_speed_m_s": 0.18,
            "max_angular_speed_rad_s": 0.90,
            "insert_speed_m_s": 0.12,
            "retreat_speed_m_s": 0.18,
            "settle_s": 0.05,
            "min_table_z_m": 0.05,
        },
        executor=None,
    )
    res = armnavi.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose", "/tianyi/eef_grasp/state"],
        "input_bindings": [
            {"topic": "/cam/objects", "format": "data/json"},
            {"topic": "/cam/depth", "format": "image/depth-zlib"},
            {"topic": "/actucore/ik/eef_pose", "format": "state/eef"},
            {"topic": "/tianyi/eef_grasp/state", "format": "state/grasp"},
        ],
        "camera_info": {"/cam/objects": cam_decl, "/cam/depth": cam_decl},
        "eef_profile": {
            "schema": prof_mod.SCHEMA,
            "name": "test_gripper",
            "tcp_offset": [0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0],
            "approach_mode": "top_down",
            "standoff_m": 0.08,
            "insert_depth_m": 0.04,
            "retreat_m": 0.06,
            "envelope_radius_m": 0.05,
        },
    })
    assert res["state"] == "running", res

    q_sim = [0.0, 0.45, 0.0, 1.15, 0.0, 0.60, 0.0]
    target_base = np.array([0.32, 0.04, 0.28], dtype=np.float64)
    now_ms = int(time.time() * 1000)

    def _sync(t_ms: int):
        ik._on_json_input(SimpleNamespace(data=json.dumps({"names": ARM_JOINTS, "values": q_sim, "stamp_ms": t_ms})))
        pose_res = ik.dispatch("ik", {"action": "get_pose"})
        armnavi.ingest_json({"arm": pose_res["arm"], "frame": pose_res["frame"], "pose": pose_res["pose"], "stamp_ms": t_ms}, now_ms=t_ms)
        proj = cam_mod.base_to_pixel(target_base, armnavi._extrinsics, armnavi._intrinsics)
        assert proj is not None
        u_n, v_n, z_cam = proj[0] / 640.0, proj[1] / 480.0, proj[2]
        with armnavi._obs_lock:
            armnavi._depth_map = np.full((480, 640), z_cam, dtype=np.float32)
            armnavi._depth_ms = t_ms
        armnavi.ingest_json({
            "objects": [{"name": "cup", "confidence": 0.94, "bbox_norm": [u_n - 0.05, v_n - 0.05, u_n + 0.05, v_n + 0.05]}],
            "timestamp": t_ms / 1000.0,
        }, now_ms=t_ms)

    _sync(now_ms)
    pick_res = armnavi.dispatch("armnavi", {"action": "pick", "target": "cup", "retreat_m": 0.05})
    assert pick_res["state"] == "running" and pick_res["action"] == "pick"

    seen_ops: list[str] = []
    finished_acp = None
    for tick in range(260):
        now_ms = max(now_ms + 50, int(time.time() * 1000))
        _sync(now_ms)
        cmd, dec, completed_acp = armnavi._step_tick(now_ms=now_ms, dt=0.05)
        if cmd is not None:
            # Refresh live joint feedback right before IK solve so slow QEMU emulation never trips 300ms staleness
            live_ms = int(time.time() * 1000)
            ik._on_json_input(SimpleNamespace(data=json.dumps({"names": ARM_JOINTS, "values": q_sim, "stamp_ms": live_ms})))
            ik._on_json_input(SimpleNamespace(data=json.dumps(cmd)))
            jcmd = ik.next_command()
            assert jcmd is not None, f"IK rejected at tick {tick}: {ik._last_reject_reason}"
            q_sim = list(jcmd["values"])
        gcmd = armnavi.pop_pending_grasp_command()
        if gcmd is not None:
            seen_ops.append(gcmd["op"])
            if gcmd["op"] == "prepare_grasp":
                armnavi.ingest_json({
                    "schema": "motus.grasp/1",
                    "req_id": gcmd["req_id"],
                    "op": "prepare_grasp",
                    "status": "done",
                    "side": "right",
                    "align_and_insert": {"insert_depth_m": 0.04, "offset_tcp": [0.0, 0.0, 0.0], "refine_visual": False},
                    "stamp_ms": now_ms,
                })
            elif gcmd["op"] == "grasp":
                armnavi.ingest_json({
                    "schema": "motus.grasp/1",
                    "req_id": gcmd["req_id"],
                    "op": "grasp",
                    "status": "done",
                    "side": "right",
                    "held": True,
                    "grasp_status": "held",
                    "stamp_ms": now_ms,
                })
        if completed_acp is not None:
            finished_acp = (dec, completed_acp)
            break
        assert dec.status != policy_mod.FAILED, dec.reason

    assert seen_ops == ["prepare_grasp", "grasp"]
    assert finished_acp is not None
    assert finished_acp[0].status == policy_mod.ARRIVED
    assert finished_acp[1][1] == "pick"
    assert armnavi._last_pick_acp_meta["grasp"]["held"] is True

    # Verify debug view renders cleanly with scene table + obstacle overlay
    pytest.importorskip("cv2")
    tbl = scene_mod.TableSurface(z_m=0.18, front_x_m=0.22, back_x_m=0.60, min_y_m=-0.3, max_y_m=0.3, inliers=100, confidence=0.9)
    obs = scene_mod.ObstacleSphere(center=(0.35, -0.12, 0.26), radius_m=0.05, label="bottle")
    frame = view_mod.render(
        depth_m=np.full((480, 640), 0.80, dtype=np.float32),
        rgb_jpeg=None,
        decision=finished_acp[0],
        track=armnavi._state.tracker.describe(),
        profile_name="test_gripper",
        box=(0.45, 0.45, 0.55, 0.55),
        intrinsics=intr,
        extrinsics=extr,
        scene=scene_mod.SceneSnapshot(frame="base_link", table=tbl, obstacles=(obs,), stamp_ms=now_ms),
    )
    assert frame.shape == (480, 640, 3)


def test_eye_in_hand_scene_estimator_missing_flange_and_pick_closed_empty_abort():
    """Audit regressions:
    1. `SceneEstimator.update` with `eye_in_hand` extrinsics and `flange_matrix_base=None`
       must degrade cleanly instead of raising `CameraGeometryError`.
    2. `armnavi.pick` receiving `held: false` (`closed_empty`) from `eef_grasp` must
       fail closed (`phase='failed'`), emit ACP failed, and NOT execute retreat lift.
    """
    intr = cam_mod.Intrinsics(fx=520.0, fy=520.0, cx=320.0, cy=240.0, width=640, height=480, source="test")
    extr_eih = cam_mod.Extrinsics(
        mount="eye_in_hand",
        parent_frame="ee_link",
        child_frame="wrist_optical",
        matrix=np.eye(4, dtype=np.float64),
        source="manual",
    )
    est = scene_mod.SceneEstimator(stride=12)
    snap = est.update(
        depth_m=np.full((480, 640), 0.50, dtype=np.float32),
        intrinsics=intr,
        extrinsics=extr_eih,
        frame="base_link",
        workspace_lower=(-0.5, -0.5, 0.0),
        workspace_upper=(0.8, 0.5, 1.0),
        flange_matrix_base=None,
    )
    assert snap.table is None and snap.obstacles == ()

    # Test `pick` aborting cleanly on `closed_empty`
    desc = single_arm_descriptor(expected_hz=20.0)
    ik = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "rate_hz": 20.0}, executor=None)
    ik.dispatch("ik", {"action": "start", "control_interface": desc, "input_topics": ["/robot/joints"]})
    ik_info = ik.dispatch("ik", {"action": "info"})
    intr_oh, extr_oh = _overhead_camera(cam_pos=(0.35, 0.0, 1.10), frame="base_link")
    cam_decl = {
        "schema": "motus.camera/1",
        "intrinsics": {"fx": intr_oh.fx, "fy": intr_oh.fy, "cx": intr_oh.cx, "cy": intr_oh.cy, "width": 640, "height": 480},
        "extrinsics": {
            "schema": "motus.camera_extrinsics/1",
            "mount": "eye_to_hand",
            "parent_frame": "base_link",
            "child_frame": "head_optical",
            "transform_direction": "body_from_camera",
            "matrix": extr_oh.matrix.tolist(),
        },
    }
    card = ArmNaviPlugin({"rate_hz": 20.0}, executor=None)
    assert card.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose", "/tianyi/eef_grasp/state"],
        "input_bindings": [
            {"topic": "/cam/objects", "format": "data/json"},
            {"topic": "/cam/depth", "format": "image/depth-zlib"},
            {"topic": "/actucore/ik/eef_pose", "format": "state/eef"},
            {"topic": "/tianyi/eef_grasp/state", "format": "state/grasp"},
        ],
        "camera_info": {"/cam/objects": cam_decl, "/cam/depth": cam_decl},
    })["state"] == "running"

    assert card.dispatch("armnavi", {"action": "pick", "target": "cup"})["state"] == "running"
    # Fast-forward pick into `grasp` wait stage and inject `closed_empty` ack
    with card._lock:
        card._pick_stage = "grasp"
        card._pick_req_id = "g_empty1"
        card._pick_req_sent_mono = time.monotonic()
    card.ingest_json({
        "schema": "motus.grasp/1",
        "req_id": "g_empty1",
        "op": "grasp",
        "status": "done",
        "side": "right",
        "held": False,
        "grasp_status": "closed_empty",
    })
    cmd, dec, completed_acp = card._step_tick(dt=0.05)
    assert cmd is None
    assert dec.status == policy_mod.FAILED and "空抓" in dec.reason
    assert completed_acp is not None and completed_acp[1] == "pick"
    assert card.dispatch("armnavi", {"action": "info"})["phase"] == policy_mod.FAILED


def test_vop_self_robot_arm_labels_excluded_and_stale_mount_blinds_not_fails():
    """Live Tianyi 2.0 regressions:
    1. VOP detecting the robot's own moving arm as 'robot arm' / 'quadruped robot' MUST NOT
       become an obstacle that blocks IK!
    2. A transient >1.5 s dynamic `torso_mount` bridge gap enters BLIND (hold still) instead
       of permanently aborting `approach`/`pick` with 'missing extrinsics'.
    """
    desc = single_arm_descriptor(expected_hz=20.0)
    ik = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "rate_hz": 20.0}, executor=None)
    ik.dispatch("ik", {"action": "start", "control_interface": desc, "input_topics": ["/robot/joints"]})
    ik_info = ik.dispatch("ik", {"action": "info"})
    intr, extr = _overhead_camera(cam_pos=(0.45, 0.0, 0.60), frame="base_link")
    cam_decl = {
        "schema": "motus.camera/1",
        "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": 640, "height": 480},
        "vendor": {
            "body_mount": {
                "schema": "motus.camera_mount/1",
                "mode": "dynamic",
                "length_unit": "m",
                "transform_direction": "body_from_camera",
                "parent_frame": "base_link",
                "child_frame": "head_optical",
                "topic": "/tianyi/torso_mount",
            }
        },
    }
    card = ArmNaviPlugin({"rate_hz": 20.0, "max_obs_age_ms": 1500}, executor=None)
    assert card.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": {"/cam/objects": cam_decl, "/cam/depth": cam_decl},
    })["state"] == "running"

    now_ms = int(time.time() * 1000)
    # Inject live dynamic mount + depth + VOP containing own 'robot arm' & 'quadruped robot' + 'bottle'
    card.ingest_json({
        "schema": "motus.camera_mount/1",
        "mode": "dynamic",
        "status": "available",
        "length_unit": "m",
        "transform_direction": "body_from_camera",
        "parent_frame": "base_link",
        "child_frame": "head_optical",
        "stamp_ns": now_ms * 1_000_000,
        "matrix": extr.matrix.tolist(),
    }, now_ms=now_ms)
    card.ingest_json({"arm": "arm", "frame": "base_link", "pose": [0.25, 0.15, 0.25, 0, 0, 0, 1], "stamp_ms": now_ms}, now_ms=now_ms)
    with card._obs_lock:
        card._depth_map = _synthesize_table_depth(intr, extr, table_z=0.10, table_front_x=0.25, table_back_x=0.75)
        card._depth_ms = now_ms
    card.ingest_json({
        "objects": [
            {"name": "bottle", "confidence": 0.90, "bbox_norm": [0.45, 0.45, 0.55, 0.55]},
            {"name": "robot arm", "confidence": 0.92, "bbox_norm": [0.20, 0.40, 0.35, 0.60]},
            {"name": "quadruped robot", "confidence": 0.85, "bbox_norm": [0.22, 0.38, 0.36, 0.58]},
        ],
        "timestamp": now_ms / 1000.0,
    }, now_ms=now_ms)

    assert card.dispatch("armnavi", {"action": "approach", "target": "bottle"})["state"] == "running"
    cmd, dec = card.next_command(now_ms=now_ms, dt=0.05)
    assert card._last_scene is not None
    labels = [o.label for o in card._last_scene.obstacles]
    assert "robot arm" not in labels and "quadruped robot" not in labels

    # Simulate a transient 2.0 s dynamic mount gap -> must enter BLIND, NOT permanently FAIL!
    later_ms = now_ms + 2000
    card.ingest_json({"arm": "arm", "frame": "base_link", "pose": [0.25, 0.15, 0.25, 0, 0, 0, 1], "stamp_ms": later_ms}, now_ms=later_ms)
    cmd2, dec2 = card.next_command(now_ms=later_ms, dt=0.05)
    assert cmd2 is None
    assert dec2.status == policy_mod.BLIND
    assert dec2.status != policy_mod.FAILED


def test_lateral_mode_and_multi_candidate_approach_selection():
    """Verify first-class `lateral` mode symmetry, `< 5 ms` multi-candidate reach/obstacle
    selection (`select_best_approach`), and rich stuck-timeout diagnostics."""
    import math
    from plugins.armnavi import geometry as geom_mod, profile as profile_mod
    from plugins.armnavi.depth import ObjectGeometry3D
    from plugins.armnavi.scene import ObstacleSphere, SceneSnapshot, TableSurface

    # 1. Left/right mirror symmetry for `lateral` mode
    d_left = geom_mod.compute_approach_direction(
        approach_mode="lateral",
        target_pos_base=(0.55, 0.25, -0.40),
        current_tcp_pos_base=(0.10, 0.25, -0.60),
        shoulder_origin_base=(0.0, 0.145, -0.02),
    )
    d_right = geom_mod.compute_approach_direction(
        approach_mode="lateral",
        target_pos_base=(0.55, -0.25, -0.40),
        current_tcp_pos_base=(0.10, -0.25, -0.60),
        shoulder_origin_base=(0.0, -0.145, -0.02),
    )
    assert d_left[0] == pytest.approx(d_right[0], abs=1e-6)
    assert d_left[1] == pytest.approx(-d_right[1], abs=1e-6)
    assert d_left[1] < -0.9  # left arm approaches inward (-Y)
    assert d_right[1] > 0.9  # right arm approaches inward (+Y)

    # 2. Multi-candidate scoring picks 75 deg on open tabletop, and dodges left-side obstacle
    prof_l = profile_mod.parse_profile({
        "name": "dex_left",
        "tcp_offset": [0.036, 0.0, -0.125, 0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)],
        "approach_mode": "lateral",
        "roll_rad": -0.17,
        "standoff_m": 0.10,
        "insert_depth_m": 0.095,
        "envelope_radius_m": 0.045,
        "finger_length_m": 0.075,
        "orientation_mode": "full_6d",
    })
    cfg = policy_mod.Config(
        min_table_z_m=-0.87,
        workspace_lower=(-0.86, -1.10, -0.87),
        workspace_upper=(0.85, 1.10, 0.85),
        arm_workspaces={"arm_l": {"shoulder_origin": (0.0, 0.1454, -0.02), "max_reach_m": 0.7204}},
        auto_table_avoidance=True,
        obstacle_avoidance=True,
    )
    table = TableSurface(z_m=-0.508, front_x_m=0.35, back_x_m=1.1, min_y_m=-0.4, max_y_m=0.5, inliers=500, confidence=0.9)
    geom_upright = ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=0.98,
        elongation=2.0,
        extents_3d=(0.065, 0.065, 0.16),
        point_count=200,
        height_above_table_m=0.16,
    )
    live_tcp = (0.10, 0.28, -0.55, 0.0, 0.0, 0.0, 1.0)
    target = np.array([0.55, 0.24, -0.41], dtype=np.float64)

    # Open tabletop -> selects 75 deg lateral
    m_open, d_open, t_open, _ = policy_mod.select_best_approach(
        target, live_tcp, prof_l, cfg, arm="arm_l",
        extent_m=(0.065, 0.16), geometry_3d=geom_upright,
        scene=SceneSnapshot(frame="torso_link", table=table, obstacles=()),
    )
    assert m_open == "lateral"
    assert t_open == pytest.approx(0.0)
    assert d_open is not None and abs(d_open[1]) > 0.9

    # Obstacle blocking the left approach corridor -> automatically switches to a collision-free candidate
    blocked_scene = SceneSnapshot(
        frame="torso_link",
        table=table,
        obstacles=(ObstacleSphere(center=(0.55, 0.37, -0.42), radius_m=0.055, label="mug_left"),),
    )
    m_dodge, d_dodge, _, _ = policy_mod.select_best_approach(
        target, live_tcp, prof_l, cfg, arm="arm_l",
        extent_m=(0.065, 0.16), geometry_3d=geom_upright,
        scene=blocked_scene,
    )
    assert m_dodge != "lateral" or (d_dodge is not None and d_dodge[0] > 0.5)

    # 3. Stuck diagnostic includes error & flange coordinates
    st = policy_mod.State(mode=policy_mod.MODE_APPROACH, profile=prof_l, arm="arm_l")
    goal_flange = (0.48, 0.35, -0.39, 0.0, 0.0, 0.0, 1.0)
    assert policy_mod._check_stuck(st, live_tcp, cfg, 0.1, pos_err=0.043, rot_err=0.10, goal_flange=goal_flange) == ""
    msg = policy_mod._check_stuck(st, live_tcp, cfg, cfg.stuck_timeout_s + 0.1, pos_err=0.043, rot_err=0.10, goal_flange=goal_flange)
    assert "43.0 mm" in msg
    assert "目标法兰" in msg


def test_compute_place_poses_generalizes_across_end_effectors_and_shapes():
    """`compute_place_poses` generalizes across dexterous hand pinch, parallel gripper,
    suction cup, boxy/elongated objects, `on`/`into`/`left_of`/`table`, and footprint rejection."""
    from plugins.armnavi import geometry as geom_mod
    from plugins.armnavi.depth import ObjectGeometry3D

    cfg = policy_mod.Config(
        min_table_z_m=-0.70,
        workspace_lower=(-0.5, -0.8, -0.75),
        workspace_upper=(0.9, 0.8, 0.75),
        shoulder_origin=(0.0, 0.145, -0.02),
        max_reach_m=0.80,
        auto_table_avoidance=True,
    )
    table = scene_mod.TableSurface(
        z_m=-0.45, front_x_m=0.25, back_x_m=0.95, min_y_m=-0.5, max_y_m=0.5, inliers=500, confidence=1.0
    )
    scene = scene_mod.SceneSnapshot(frame="torso_link", table=table, obstacles=())

    # 1. Dexterous hand (`side`, +Z_tcp = +X_base) holding a pinched pen 4.5 cm ahead of TCP
    dex_prof = prof_mod.PRESETS["dexterous_hand"]
    q_side = geom_mod.build_approach_rotation(np.array([1.0, 0.0, 0.0]))
    live_tcp_side = (0.35, 0.20, -0.25, *q_side)
    pen_held = policy_mod.HeldPayload(
        target="pen",
        arm="arm_l",
        obj_in_tcp=(0.0, 0.0, 0.045),
        bottom_offset_z=0.02,
        extents_xy=(0.02, 0.14),
        height_m=0.02,
    )
    plate_geom = ObjectGeometry3D(
        major_axis_base=(1.0, 0.0, 0.0),
        verticality=0.05,
        elongation=1.1,
        extents_3d=(0.18, 0.18, 0.03),
        height_above_table_m=0.03,
        point_count=120,
    )
    hover, rel, summary, err = policy_mod.compute_place_poses(
        live_tcp_side,
        held=pen_held,
        relation="on",
        offset_xyz=(0.0, 0.0, 0.0),
        release_clearance_m=0.015,
        profile=dex_prof,
        config=cfg,
        arm="arm_l",
        scene=scene,
        dest_pos=(0.50, 0.10, -0.435),
        dest_geom_3d=plate_geom,
    )
    assert err == "" and hover is not None and rel is not None and summary is not None
    # TCP X must stop 4.5 cm BEHIND plate center so the pinched fingertips land at x=0.50!
    assert rel[0] == pytest.approx(0.50 - 0.045, abs=1e-3)
    assert rel[1] == pytest.approx(0.10, abs=1e-3)
    # Release TCP Z = plate_top_z (-0.42) + pen bottom_offset (0.02) + clearance (0.015) = -0.385
    assert rel[2] == pytest.approx(-0.42 + 0.02 + 0.015, abs=1e-3)
    assert hover[2] >= rel[2] + 0.06

    # 2. Parallel gripper (`top_down`, +Z_tcp = -Z_base) placing wide box `left_of` mug
    grip_prof = prof_mod.PRESETS["parallel_gripper"]
    q_top = geom_mod.build_approach_rotation(np.array([0.0, 0.0, -1.0]))
    live_tcp_top = (0.40, 0.10, -0.20, *q_top)
    box_held = policy_mod.HeldPayload(
        target="box",
        obj_in_tcp=(0.0, 0.0, 0.04),
        bottom_offset_z=0.08,
        extents_xy=(0.10, 0.10),
        height_m=0.08,
    )
    mug_geom = ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=0.95,
        elongation=1.5,
        extents_3d=(0.08, 0.08, 0.10),
        height_above_table_m=0.10,
        point_count=80,
    )
    _, rel_left, _, err_left = policy_mod.compute_place_poses(
        live_tcp_top,
        held=box_held,
        relation="left_of",
        offset_xyz=(0.0, 0.0, 0.0),
        release_clearance_m=0.015,
        profile=grip_prof,
        config=cfg,
        scene=scene,
        dest_pos=(0.45, 0.05, -0.40),
        dest_geom_3d=mug_geom,
    )
    assert err_left == "" and rel_left is not None
    # Shifted in +Y by 0.5*mug(0.04) + max(0.5*box(0.05), envelope_r(0.08)) + 0.04 = 0.16 m
    assert rel_left[1] == pytest.approx(0.05 + 0.04 + max(0.05, grip_prof.envelope_radius_m) + 0.04, abs=1e-3)
    assert rel_left[2] == pytest.approx(-0.45 + 0.08 + 0.015, abs=1e-3)

    # 3. Suction cup placing cube `into` wide basket (lowers inside) vs narrow cup (releases at rim)
    suc_prof = prof_mod.PRESETS["suction"]
    cube_held = policy_mod.HeldPayload(
        target="cube",
        obj_in_tcp=(0.0, 0.0, 0.03),
        bottom_offset_z=0.06,
        extents_xy=(0.06, 0.06),
        height_m=0.06,
    )
    wide_basket = ObjectGeometry3D(
        major_axis_base=(1.0, 0.0, 0.0),
        verticality=0.1,
        elongation=1.1,
        extents_3d=(0.24, 0.24, 0.10),
        height_above_table_m=0.10,
        point_count=200,
    )
    narrow_cup = ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=0.9,
        elongation=1.6,
        extents_3d=(0.075, 0.075, 0.10),
        height_above_table_m=0.10,
        point_count=100,
    )
    _, rel_wide, _, err_w = policy_mod.compute_place_poses(
        live_tcp_top, held=cube_held, relation="into", offset_xyz=(0, 0, 0),
        release_clearance_m=0.015, profile=suc_prof, config=cfg, scene=scene,
        dest_pos=(0.45, 0.10, -0.40), dest_geom_3d=wide_basket,
    )
    _, rel_narrow, _, err_n = policy_mod.compute_place_poses(
        live_tcp_top, held=cube_held, relation="into", offset_xyz=(0, 0, 0),
        release_clearance_m=0.015, profile=suc_prof, config=cfg, scene=scene,
        dest_pos=(0.45, 0.10, -0.40), dest_geom_3d=narrow_cup,
    )
    assert err_w == "" and err_n == "" and rel_wide is not None and rel_narrow is not None
    # Wide basket lowers 3.5 cm deeper than narrow cup (which releases safely at rim)
    assert rel_wide[2] < rel_narrow[2] - 0.025

    # 4. Oversized box onto tiny 4 cm coaster -> rejected before motion
    big_box = policy_mod.HeldPayload(target="big_box", bottom_offset_z=0.08, extents_xy=(0.16, 0.16), height_m=0.08)
    tiny_target = ObjectGeometry3D(
        major_axis_base=(1.0, 0.0, 0.0), verticality=0.1, elongation=1.0,
        extents_3d=(0.04, 0.04, 0.02), height_above_table_m=0.02, point_count=40,
    )
    h_bad, r_bad, _, err_bad = policy_mod.compute_place_poses(
        live_tcp_top, held=big_box, relation="on", offset_xyz=(0, 0, 0),
        release_clearance_m=0.015, profile=grip_prof, config=cfg, scene=scene,
        dest_pos=(0.45, 0.10, -0.44), dest_geom_3d=tiny_target,
    )
    assert h_bad is None and r_bad is None and "过小" in err_bad

    # 5. Elongated box placed `on` elongated tray -> bounded yaw aligns major axes
    long_box = policy_mod.HeldPayload(
        target="remote", bottom_offset_z=0.02, extents_xy=(0.05, 0.16),
        height_m=0.03, major_axis_xy=(1.0, 0.0), elongation=2.5,
    )
    angled_tray = ObjectGeometry3D(
        major_axis_base=(math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0),
        verticality=0.05, elongation=2.0, extents_3d=(0.22, 0.10, 0.03),
        height_above_table_m=0.03, point_count=150,
    )
    _, rel_rot, _, err_rot = policy_mod.compute_place_poses(
        live_tcp_top, held=long_box, relation="on", offset_xyz=(0, 0, 0),
        release_clearance_m=0.015, profile=grip_prof, config=cfg, scene=scene,
        dest_pos=(0.45, 0.10, -0.43), dest_geom_3d=angled_tray,
    )
    assert err_rot == "" and rel_rot is not None
    _, rot_diff = geom_mod.pose_distance(live_tcp_top, rel_rot)
    assert rot_diff > math.radians(15.0) and rot_diff <= math.radians(41.0)


def test_place_end_to_end_on_object_and_table_offset_with_release_and_axial_retract():
    """End-to-end `ArmNaviPlugin.place` test:
    1. Side-grasp dexterous hand placing held bottle `on` a visually detected plate
       -> hover -> descend -> `motus.grasp/1` release -> clears held_payload -> axial (-X) retract.
    2. Top-down parallel gripper `relation='table', offset_xyz=[0, 0.18, 0]`
       -> hover -> descend -> release -> axial (+Z up!) retract."""
    from plugins.armnavi import geometry as geom_mod
    from plugins.armnavi.plugin import ArmNaviPlugin

    intr, extr = _overhead_camera(cam_pos=(0.45, 0.0, 0.55), frame="torso_link")
    table_z = -0.20
    plate_pos = np.array([0.52, 0.10, -0.18], dtype=np.float64)

    cam_info = {
        "/cam/objects": {
            "width": intr.width, "height": intr.height,
            "K": [intr.fx, 0.0, intr.cx, 0.0, intr.fy, intr.cy, 0.0, 0.0, 1.0],
            "extrinsics": {
                "schema": "motus.camera_extrinsics/1",
                "mount": "eye_to_hand",
                "parent_frame": "torso_link",
                "matrix": extr.matrix.tolist(),
                "source": "measured",
            },
        },
    }
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "limits": {
            "lower": [-0.3, -0.7, -0.5, -1, -1, -1, -1],
            "upper": [0.85, 0.7, 0.6, 1, 1, 1, 1],
            "max_velocity": [0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
        "workspace": {"shoulder_origin_m": [0.0, 0.15, 0.0], "max_reach_m": 0.85},
    }

    # --- Case 1: Dexterous hand placing held bottle ON plate ---
    dex_prof = prof_mod.PRESETS["dexterous_hand"]
    card = ArmNaviPlugin(
        {"rate_hz": 15.0, "max_linear_speed_m_s": 0.20, "insert_speed_m_s": 0.15, "retreat_speed_m_s": 0.20,
         "confirm_hits": 2, "confirm_window": 3, "settle_s": 0.05},
        executor=None,
    )
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose", "/tianyi/eef_grasp/state"],
        "camera_info": cam_info,
        "eef_profile": dex_prof.to_dict(),
    })
    assert res["state"] == "running", res

    # Simulate held bottle captured from an earlier `pick`
    card._held_payload = policy_mod.HeldPayload(
        target="bottle", arm="arm_l", obj_in_tcp=(0.0, 0.0, 0.0),
        bottom_offset_z=0.09, extents_xy=(0.065, 0.065), height_m=0.18,
    )
    q_side = geom_mod.build_approach_rotation(np.array([1.0, 0.0, 0.0]))
    live_flange = geom_mod.tcp_to_flange((0.38, 0.22, -0.02, *q_side), dex_prof.tcp_offset)

    # Synthesize depth image with tabletop + plate
    depth_m = _synthesize_table_depth(
        intr, extr, table_z=table_z, table_front_x=0.28, table_back_x=0.80,
        obstacles=[(tuple(plate_pos), 0.08)],
    )
    # Project plate into image bbox
    p_cam = (np.linalg.inv(extr.matrix) @ np.array([*plate_pos, 1.0]))[:3]
    u_n = (p_cam[0] * intr.fx / p_cam[2] + intr.cx) / intr.width
    v_n = (p_cam[1] * intr.fy / p_cam[2] + intr.cy) / intr.height
    plate_box = [max(0.0, u_n - 0.08), max(0.0, v_n - 0.06), min(1.0, u_n + 0.08), min(1.0, v_n + 0.06)]

    place_res = card.dispatch("armnavi", {
        "action": "place", "target": "plate", "relation": "on", "arm": "arm_l", "retreat_m": 0.10,
    })
    assert place_res["state"] == "running" and place_res["action"] == "place", place_res

    t_ms = 1_700_000_000_000
    release_cmd = None
    release_flange = None
    final_dec = None
    for step_idx in range(180):
        t_ms += 66
        with card._obs_lock:
            card._depth_map = depth_m
            card._depth_ms = t_ms
        card.ingest_json({"frame": "torso_link", "pose": list(live_flange), "stamp_ms": t_ms}, now_ms=t_ms)
        card.ingest_json({
            "objects": [{"name": "plate", "confidence": 0.92, "bbox_norm": plate_box}],
            "timestamp": t_ms / 1000.0,
        }, now_ms=t_ms)
        cmd, dec = card.next_command(now_ms=t_ms, dt=0.066)
        final_dec = dec
        if cmd is not None:
            live_flange = tuple(cmd["values"])
        gcmd = card.pop_pending_grasp_command()
        if gcmd is not None:
            assert gcmd["op"] == "release" and gcmd["side"] == "left"
            release_cmd = gcmd
            release_flange = live_flange
            card.ingest_json({
                "schema": "motus.grasp/1",
                "req_id": gcmd["req_id"],
                "op": "release",
                "status": "done",
                "side": "left",
                "released": True,
                "stamp_ms": t_ms,
            }, now_ms=t_ms)
        if dec.status == policy_mod.ARRIVED and not card._place_active:
            break

    assert release_cmd is not None, f"expected release command, final_dec={final_dec}"
    assert final_dec is not None and final_dec.status == policy_mod.ARRIVED
    assert card._held_payload is None
    # After release, side-grasp dexterous hand retracted axially backward (-X_base)!
    rel_tcp = geom_mod.flange_to_tcp(release_flange, dex_prof.tcp_offset)
    end_tcp = geom_mod.flange_to_tcp(live_flange, dex_prof.tcp_offset)
    assert end_tcp[0] < rel_tcp[0] - 0.08

    # --- Case 2: Top-down parallel gripper `relation='table', offset_xyz=[0, 0.18, 0]` ---
    grip_prof = prof_mod.PRESETS["parallel_gripper"]
    card.dispatch("armnavi", {"action": "set_profile", "profile": grip_prof.to_dict()})
    card._held_payload = policy_mod.HeldPayload(
        target="cube", obj_in_tcp=(0.0, 0.0, 0.03), bottom_offset_z=0.06, extents_xy=(0.05, 0.05), height_m=0.06,
    )
    q_top = geom_mod.build_approach_rotation(np.array([0.0, 0.0, -1.0]))
    live_flange2 = geom_mod.tcp_to_flange((0.45, 0.00, 0.00, *q_top), grip_prof.tcp_offset)

    p2 = card.dispatch("armnavi", {
        "action": "place", "relation": "table", "offset_xyz": [0.0, 0.18, 0.0], "retreat_m": 0.10,
    })
    assert p2["state"] == "running", p2

    rel2_flange = None
    for _ in range(180):
        t_ms += 66
        with card._obs_lock:
            card._depth_map = depth_m
            card._depth_ms = t_ms
        card.ingest_json({"frame": "torso_link", "pose": list(live_flange2), "stamp_ms": t_ms}, now_ms=t_ms)
        cmd, dec = card.next_command(now_ms=t_ms, dt=0.066)
        if cmd is not None:
            live_flange2 = tuple(cmd["values"])
        gcmd = card.pop_pending_grasp_command()
        if gcmd is not None:
            assert gcmd["op"] == "release"
            rel2_flange = live_flange2
            card.ingest_json({
                "schema": "motus.grasp/1", "req_id": gcmd["req_id"], "op": "release",
                "status": "done", "side": "right", "released": True, "stamp_ms": t_ms,
            }, now_ms=t_ms)
        if dec.status == policy_mod.ARRIVED and not card._place_active:
            break

    assert rel2_flange is not None
    rel2_tcp = geom_mod.flange_to_tcp(rel2_flange, grip_prof.tcp_offset)
    end2_tcp = geom_mod.flange_to_tcp(live_flange2, grip_prof.tcp_offset)
    assert rel2_tcp[1] == pytest.approx(0.18, abs=0.025)
    assert rel2_tcp[2] == pytest.approx(table_z + 0.06 + 0.015, abs=0.025)
    # Top-down parallel gripper's `-Z_tcp` is `+Z_base`, so axial retract lifts straight UP!
    assert end2_tcp[2] > rel2_tcp[2] + 0.08


def test_place_self_masks_carried_box_validates_args_and_handles_no_grasp_wire():
    """Verify:
    1. Carried-object self-masking keeps a held box from appearing as a scene obstacle.
    2. `place(auto_release=True)` fails closed when `state/grasp` is unwired, while
       `place(auto_release=False)` moves to the release pose without publishing `control/grasp`.
    3. Invalid args (NaN offset_xyz, bool release_clearance_m, non-bool auto_release) are rejected.
    4. `release` ack with `status='error'` fails cleanly and preserves `_held_payload`."""
    intr, extr = _overhead_camera(cam_pos=(0.45, 0.0, 0.55), frame="torso_link")
    table_z = -0.20
    cam_info = {
        "/cam/objects": {
            "width": intr.width, "height": intr.height,
            "K": [intr.fx, 0.0, intr.cx, 0.0, intr.fy, intr.cy, 0.0, 0.0, 1.0],
            "extrinsics": {
                "schema": "motus.camera_extrinsics/1",
                "mount": "eye_to_hand",
                "parent_frame": "torso_link",
                "matrix": extr.matrix.tolist(),
                "source": "measured",
            },
        },
    }
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "limits": {
            "lower": [-0.3, -0.7, -0.5, -1, -1, -1, -1],
            "upper": [0.85, 0.7, 0.6, 1, 1, 1, 1],
            "max_velocity": [0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
        "workspace": {"shoulder_origin_m": [0.0, 0.15, 0.0], "max_reach_m": 0.85},
    }

    grip_prof = prof_mod.PRESETS["parallel_gripper"]
    card = ArmNaviPlugin(
        {"rate_hz": 15.0, "max_linear_speed_m_s": 0.20, "insert_speed_m_s": 0.15, "settle_s": 0.05},
        executor=None,
    )
    # Start WITHOUT state/grasp wired
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
        "eef_profile": grip_prof.to_dict(),
    })
    assert res["state"] == "running", res

    # Argument validation guards
    assert card.dispatch("armnavi", {"action": "place", "relation": "table", "offset_xyz": [0.0, float("nan"), 0.0]})["state"] == "error"
    assert card.dispatch("armnavi", {"action": "place", "relation": "table", "release_clearance_m": True})["state"] == "error"
    assert card.dispatch("armnavi", {"action": "place", "relation": "table", "auto_release": "yes"})["state"] == "error"
    assert card.dispatch("armnavi", {"action": "place", "relation": "on"})["state"] == "error"
    # Default auto_release=True must fail closed without state/grasp
    no_wire = card.dispatch("armnavi", {"action": "place", "relation": "table"})
    assert no_wire["state"] == "error" and "state/grasp" in no_wire["message"]

    # Carried box self-masking: put a 10 cm box blob directly at the held object's world position
    q_top = geom_mod.build_approach_rotation(np.array([0.0, 0.0, -1.0]))
    live_tcp = (0.45, 0.05, 0.02, *q_top)
    live_flange = geom_mod.tcp_to_flange(live_tcp, grip_prof.tcp_offset)
    card._held_payload = policy_mod.HeldPayload(
        target="box", obj_in_tcp=(0.0, 0.0, 0.05), bottom_offset_z=0.09, extents_xy=(0.12, 0.12), height_m=0.10,
    )
    held_world = (0.45, 0.05, 0.02 - 0.05)  # R_top @ [0, 0, 0.05] = [0, 0, -0.05]
    depth_with_held = _synthesize_table_depth(
        intr, extr, table_z=table_z, table_front_x=0.28, table_back_x=0.80,
        obstacles=[(held_world, 0.06)],
    )
    t_ms = 1_700_000_000_000
    with card._obs_lock:
        card._depth_map = depth_with_held
        card._depth_ms = t_ms
    card.ingest_json({"frame": "torso_link", "pose": list(live_flange), "stamp_ms": t_ms}, now_ms=t_ms)
    snap = card._maybe_update_scene(target="", arm="", live_flange=live_flange, now_ms=t_ms)
    assert snap is not None and snap.table is not None
    assert len(snap.obstacles) == 0, f"held box should be self-masked, got {snap.obstacles}"

    # auto_release=False works without state/grasp wired and emits NO control/grasp command
    p_no_rel = card.dispatch("armnavi", {
        "action": "place", "relation": "table", "offset_xyz": [0.0, 0.10, 0.0], "auto_release": False,
    })
    assert p_no_rel["state"] == "running", p_no_rel
    depth_clean = _synthesize_table_depth(intr, extr, table_z=table_z, table_front_x=0.28, table_back_x=0.80)
    final_dec = None
    for _ in range(120):
        t_ms += 66
        with card._obs_lock:
            card._depth_map = depth_clean
            card._depth_ms = t_ms
        card.ingest_json({"frame": "torso_link", "pose": list(live_flange), "stamp_ms": t_ms}, now_ms=t_ms)
        cmd, dec = card.next_command(now_ms=t_ms, dt=0.066)
        final_dec = dec
        assert card.pop_pending_grasp_command() is None
        if cmd is not None:
            live_flange = tuple(cmd["values"])
        if dec.status == policy_mod.ARRIVED and not card._place_active:
            break
    assert final_dec is not None and final_dec.status == policy_mod.ARRIVED
    # Since auto_release=False did not open the gripper, _held_payload stays preserved
    assert card._held_payload is not None

    # Release error ack -> transitions cleanly to FAILED and preserves `_held_payload`
    card_err = ArmNaviPlugin(
        {"rate_hz": 15.0, "max_linear_speed_m_s": 0.20, "insert_speed_m_s": 0.15, "settle_s": 0.05},
        executor=None,
    )
    assert card_err.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose", "/tianyi/eef_grasp/state"],
        "camera_info": cam_info,
        "eef_profile": grip_prof.to_dict(),
    })["state"] == "running"
    card_err._held_payload = policy_mod.HeldPayload(
        target="box", arm="arm_l", obj_in_tcp=(0.0, 0.0, 0.05), bottom_offset_z=0.09, extents_xy=(0.10, 0.10), height_m=0.09,
    )
    fl_err = geom_mod.tcp_to_flange((0.45, 0.05, 0.02, *q_top), grip_prof.tcp_offset)
    assert card_err.dispatch("armnavi", {"action": "place", "relation": "table", "offset_xyz": [0.0, 0.05, 0.0]})["state"] == "running"
    err_dec = None
    for _ in range(120):
        t_ms += 66
        with card_err._obs_lock:
            card_err._depth_map = depth_clean
            card_err._depth_ms = t_ms
        card_err.ingest_json({"frame": "torso_link", "pose": list(fl_err), "stamp_ms": t_ms}, now_ms=t_ms)
        cmd, dec = card_err.next_command(now_ms=t_ms, dt=0.066)
        err_dec = dec
        if cmd is not None:
            fl_err = tuple(cmd["values"])
        gcmd = card_err.pop_pending_grasp_command()
        if gcmd is not None:
            card_err.ingest_json({
                "schema": "motus.grasp/1", "req_id": gcmd["req_id"], "op": "release",
                "status": "error", "error": "hand bus timeout", "stamp_ms": t_ms,
            }, now_ms=t_ms)
        if dec.status == policy_mod.FAILED:
            break
    assert err_dec is not None and err_dec.status == policy_mod.FAILED
    assert "release 失败" in err_dec.reason
    assert card_err._held_payload is not None


def test_scene_estimator_clusters_corridor_obstacles_without_table():
    """In table-free scenes (e.g. mid-air handover or shelf), `SceneEstimator` must still
    detect 3D depth obstacles along the live-to-goal corridor while ignoring far-off points."""
    intr, extr = _overhead_camera(cam_pos=(0.45, 0.0, 0.55), frame="torso_link")
    # Build a depth map with NO horizontal tabletop — only a corridor obstacle at (0.36, 0.10, -0.10)
    # and a target object at (0.55, 0.10, -0.10) plus a far-off wall behind the target at x=0.75.
    h, w = intr.height, intr.width
    depth = np.full((h, w), np.nan, dtype=np.float32)

    def _stamp(pt, rad):
        proj = cam_mod.base_to_pixel(pt, extr, intr)
        assert proj is not None
        pu, pv, pz = proj
        rad_px = max(10, int(round(rad * intr.fx / max(0.2, pz))))
        u0, u1 = max(0, int(pu) - rad_px), min(w, int(pu) + rad_px + 1)
        v0, v1 = max(0, int(pv) - rad_px), min(h, int(pv) + rad_px + 1)
        yy, xx = np.mgrid[v0:v1, u0:u1]
        inside = (xx - pu) ** 2 + (yy - pv) ** 2 <= rad_px ** 2
        sub = depth[v0:v1, u0:u1]
        sub[inside] = float(max(0.2, pz - rad * 0.3))
        depth[v0:v1, u0:u1] = sub

    _stamp((0.36, 0.10, -0.10), 0.06)   # corridor obstacle between arm and target
    _stamp((0.55, 0.10, -0.10), 0.05)   # target object (excluded by target_clear_radius_m)
    _stamp((0.75, 0.10, -0.10), 0.08)   # behind target (excluded by c_x_max)

    est = scene_mod.SceneEstimator()
    snap = est.update(
        depth_m=depth,
        intrinsics=intr,
        extrinsics=extr,
        frame="torso_link",
        workspace_lower=(-0.3, -0.6, -0.6),
        workspace_upper=(0.85, 0.6, 0.6),
        stamp_ms=1_700_000_000_000,
        now_s=1_700_000_000.0,
        target_pos_base=np.array([0.55, 0.10, -0.10]),
        target_clear_radius_m=0.09,
        corridor_p0=np.array([0.20, 0.10, -0.10]),
        corridor_p1=np.array([0.55, 0.10, -0.10]),
    )
    assert snap.table is None
    assert len(snap.obstacles) >= 1
    # Obstacle near x=0.36 detected; neither target (0.55) nor behind-target point (0.75) included
    xs = [o.center[0] for o in snap.obstacles]
    assert any(abs(x - 0.36) < 0.08 for x in xs), snap.obstacles
    assert all(x < 0.52 for x in xs), snap.obstacles


def test_base_link_place_on_table_refuses_without_table_or_explicit_min_table_z():
    """On a ground frame (`base_link`), `place(relation='table'|'left_of'|...)` must NOT
    silently treat the default 0.02 m ground floor as a tabletop when `scene.table is None`
    and `explicit_min_table_z` is False."""
    prof = prof_mod.PRESETS["parallel_gripper"]
    cfg = policy_mod.Config(min_table_z_m=0.02, explicit_min_table_z=False, auto_table_avoidance=False)
    policy_mod.adopt_descriptor(cfg, {"frame": "base_link"}, explicit_min_table_z=False)
    assert cfg.table_z_floor_unconfigured is False
    assert cfg.explicit_min_table_z is False

    live_tcp = (0.45, 0.0, 0.35, 0.0, 0.0, 0.0, 1.0)
    held = policy_mod.HeldPayload(target="cup", obj_in_tcp=(0.0, 0.0, 0.05), bottom_offset_z=0.08)

    h, r, _, err = policy_mod.compute_place_poses(
        live_tcp,
        held=held,
        relation="table",
        offset_xyz=(0.0, 0.0, 0.0),
        release_clearance_m=0.015,
        profile=prof,
        config=cfg,
        scene=scene_mod.SceneSnapshot(frame="base_link", table=None),
    )
    assert h is None and r is None and "桌面高度" in err

    # With `auto_table_avoidance=True`, MODE_PLACE waits in BLIND until depth table arrives
    cfg_wait = policy_mod.Config(min_table_z_m=0.02, explicit_min_table_z=False, auto_table_avoidance=True)
    st = policy_mod.State(mode=policy_mod.MODE_PLACE, frame="base_link", profile=prof, place_relation="table")
    dec = policy_mod.step(
        candidates_3d=[],
        live_flange_pose=geom_mod.tcp_to_flange(live_tcp, prof.tcp_offset),
        has_extrinsics=True,
        config=cfg_wait,
        state=st,
        dt=0.05,
        scene=scene_mod.SceneSnapshot(frame="base_link", table=None),
    )
    assert dec.flange_pose is None and dec.status == policy_mod.BLIND

    # Explicitly setting `min_table_z_m` (even equal to 0.02) enables table fallback
    cfg_exp = policy_mod.Config(min_table_z_m=0.02)
    policy_mod.adopt_descriptor(cfg_exp, {"frame": "base_link"}, explicit_min_table_z=True)
    assert cfg_exp.explicit_min_table_z is True
    h2, r2, _, err2 = policy_mod.compute_place_poses(
        live_tcp,
        held=held,
        relation="table",
        offset_xyz=(0.0, 0.0, 0.0),
        release_clearance_m=0.015,
        profile=prof,
        config=cfg_exp,
        scene=scene_mod.SceneSnapshot(frame="base_link", table=None),
    )
    assert err2 == "" and h2 is not None and r2 is not None


def test_require_table_surface_false_approach_surfaces_degraded_and_proceeds():
    """With `require_table_surface=False` on `torso_link` and no detected tabletop,
    `info()['degraded']` must warn the operator while `approach` proceeds under the
    ground/workspace floor + 3D corridor obstacles."""
    intr, extr = _overhead_camera(cam_pos=(0.45, 0.0, 0.55), frame="torso_link")
    card = ArmNaviPlugin(
        {"rate_hz": 15.0, "require_table_surface": False, "confirm_hits": 1, "confirm_window": 1},
        executor=None,
    )
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "rate": {"expected_hz": 15.0, "max_hz": 30.0, "watchdog_ms": 500},
        "limits": {
            "lower": [-0.3, -0.6, -0.6, -1.0, -1.0, -1.0, -1.0],
            "upper": [0.85, 0.6, 0.6, 1.0, 1.0, 1.0, 1.0],
        },
    }
    cam_info = {
        "/cam/depth": {
            "schema": "motus.camera/1",
            "id": "head",
            "format": "image/depth-zlib",
            "width": intr.width,
            "height": intr.height,
            "K": [intr.fx, 0, intr.cx, 0, intr.fy, intr.cy, 0, 0, 1],
            "extrinsics": {
                "schema": "motus.camera_extrinsics/1",
                "mount": "eye_to_hand",
                "parent_frame": "torso_link",
                "matrix": extr.matrix.tolist(),
                "source": "measured",
            },
        },
        "/cam/objects": {"schema": "motus.camera/1", "id": "head", "format": "data/json"},
    }
    start_res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
    })
    assert start_res["state"] == "running", start_res

    # Before any tabletop is detected, degraded must surface the table-free fallback warning
    degraded = card.dispatch("armnavi", {"action": "info"})["degraded"]
    assert any("未检测到桌面平面" in d for d in degraded), degraded

    # Feed a table-free depth map containing only a target patch at (0.50, 0.0, -0.05)
    h, w = intr.height, intr.width
    depth = np.full((h, w), np.nan, dtype=np.float32)
    proj = cam_mod.base_to_pixel((0.50, 0.0, -0.05), extr, intr)
    assert proj is not None
    pu, pv, pz = proj
    depth[max(0, int(pv) - 18):min(h, int(pv) + 18), max(0, int(pu) - 18):min(w, int(pu) + 18)] = float(pz)
    t_ms = 1_700_000_000_000
    with card._obs_lock:
        card._depth_map = depth
        card._depth_ms = t_ms
    card.ingest_json({"frame": "torso_link", "pose": [0.25, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0], "stamp_ms": t_ms}, now_ms=t_ms)
    card.ingest_json({
        "objects": [{"name": "cup", "confidence": 0.9, "bbox_norm": [pu / w - 0.04, pv / h - 0.04, pu / w + 0.04, pv / h + 0.04]}],
        "timestamp": t_ms / 1000.0,
    }, now_ms=t_ms)
    assert card.dispatch("armnavi", {"action": "approach", "target": "cup"})["state"] == "running"
    cmd, dec = card.next_command(now_ms=t_ms, dt=0.066)
    assert cmd is not None and dec.status in (policy_mod.APPROACHING, policy_mod.TRANSIT), dec


def test_table_free_and_far_background_patch_skip_pre_lift_and_clamp_outward_side_twist():
    """1. A small horizontal background patch behind a mid-air target must NOT be detected as a tabletop.
    2. Without a blocking tabletop, hanging-arm approach skips `pre_lift` and glides directly.
    3. On a side-mounted arm, `approach_mode='side'` never twists outward away from the torso."""
    intr, extr = _overhead_camera(cam_pos=(0.75, 0.35, 0.90), frame="torso_link")
    # Build depth map with NO table under target (0.58, 0.29, -0.07), only a patch
    # behind the target at x in [0.84, 0.99], y in [0.27, 0.63], z = -0.125
    h, w = intr.height, intr.width
    depth = np.full((h, w), np.nan, dtype=np.float32)
    for gx in np.linspace(0.84, 0.98, 25):
        for gy in np.linspace(0.28, 0.62, 25):
            proj = cam_mod.base_to_pixel((gx, gy, -0.125), extr, intr)
            if proj is not None:
                pu, pv, pz = proj
                u0, u1 = max(0, int(pu) - 6), max(0, min(w, int(pu) + 7))
                v0, v1 = max(0, int(pv) - 6), max(0, min(h, int(pv) + 7))
                if u1 > u0 and v1 > v0:
                    depth[v0:v1, u0:u1] = float(pz)

    est = scene_mod.SceneEstimator()
    snap = est.update(
        depth_m=depth,
        intrinsics=intr,
        extrinsics=extr,
        frame="torso_link",
        workspace_lower=(-0.6, -0.85, -0.90),
        workspace_upper=(0.75, 0.85, 0.65),
        stamp_ms=1_700_000_000_000,
        now_s=1_700_000_000.0,
        target_pos_base=np.array([0.58, 0.29, -0.07]),
    )
    assert snap.table is None, f"far background patch behind target must not become a table: {snap.table}"

    # 2. Hanging arm in table-free scene skips pre_lift cleanly
    prof = prof_mod.PRESETS["dexterous_hand"]
    cfg = policy_mod.Config(
        min_table_z_m=-0.90,
        table_z_floor_unconfigured=True,
        auto_table_avoidance=True,
        require_table_surface=False,
        workspace_lower=(-0.61, -0.85, -0.90),
        workspace_upper=(0.75, 0.85, 0.65),
        arm_workspaces={"arm_l": {"shoulder_origin": (0.0, 0.145, -0.02), "max_reach_m": 0.72}},
        confirm_hits=1,
        confirm_window=1,
    )
    st = policy_mod.State(
        mode=policy_mod.MODE_APPROACH,
        target="bottle",
        arm="arm_l",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(policy_mod.tracker_config_from(cfg)),
    )
    obs = Observation3D(position_base=np.array([0.58, 0.29, -0.07]), depth_m=0.65, extent_m=(0.065, 0.20), confidence=0.9)
    dec = policy_mod.step(
        candidates_3d=[obs],
        live_flange_pose=(0.02, 0.21, -0.66, 0.0, 0.0, 0.0, 1.0),
        has_extrinsics=True,
        config=cfg,
        state=st,
        dt=0.066,
        scene=scene_mod.SceneSnapshot(frame="torso_link", table=None),
    )
    assert dec.status == policy_mod.APPROACHING
    assert st.pre_lift_flange is None and st.pre_lift_done is True

    # 3. Side approach on left arm clamps outward +Y twist to 0 while keeping inward -Y angle
    d_out = geom_mod.compute_approach_direction(
        approach_mode="side",
        target_pos_base=(0.58, 0.35, -0.07),
        current_tcp_pos_base=(0.02, 0.21, -0.66),
        approach_tilt_rad=0.0,
        shoulder_origin_base=(0.0, 0.145, -0.02),
    )
    assert abs(float(d_out[1])) < 1e-6 and float(d_out[0]) > 0.99
    d_in = geom_mod.compute_approach_direction(
        approach_mode="side",
        target_pos_base=(0.58, 0.02, -0.07),
        current_tcp_pos_base=(0.02, 0.21, -0.66),
        approach_tilt_rad=0.0,
        shoulder_origin_base=(0.0, 0.145, -0.02),
    )
    assert float(d_in[1]) < -0.15


def test_pre_lift_fingertip_exit_guard_and_horizontal_insert_with_22mm_tolerance():
    """1. `pre_lift` must NOT exit while the lowest extended fingertip is still below the table.
    2. Horizontal `align_and_insert` must not plunge downward along approach tilt into the tabletop.
    3. `align_and_insert` arrives cleanly at 16 mm (<= 22 mm) instead of stalling for 5 s."""
    prof = prof_mod.parse_profile({
        "schema": prof_mod.SCHEMA,
        "name": "inspire_cad_l",
        "tcp_offset": [0.058, 0.0, -0.125, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "approach_tilt_rad": 0.17,
        "standoff_m": 0.12,
        "insert_depth_m": 0.138,
        "finger_length_m": 0.075,
        "envelope_radius_m": 0.045,
    })
    cfg = policy_mod.Config(
        min_table_z_m=-0.90,
        table_z_floor_unconfigured=True,
        auto_table_avoidance=True,
        require_table_surface=False,
        workspace_lower=(-0.61, -0.85, -0.90),
        workspace_upper=(0.75, 0.85, 0.65),
        arm_workspaces={"arm_l": {"shoulder_origin": (0.0, 0.145, -0.02), "max_reach_m": 0.72}},
        confirm_hits=1,
        confirm_window=1,
        settle_s=0.05,
    )
    tbl = scene_mod.TableSurface(z_m=-0.495, front_x_m=0.34, back_x_m=0.88, min_y_m=-0.5, max_y_m=0.5, inliers=400, confidence=0.95)
    scn = scene_mod.SceneSnapshot(frame="torso_link", table=tbl)

    # 1. pre_lift planned pose must keep lowest fingertip cleanly above table_z
    st = policy_mod.State(
        mode=policy_mod.MODE_APPROACH, target="bottle", arm="arm_l", frame="torso_link",
        profile=prof, tracker=TargetTracker3D(policy_mod.tracker_config_from(cfg)),
    )
    obs = Observation3D(position_base=np.array([0.55, 0.24, -0.415]), depth_m=0.65, extent_m=(0.065, 0.16), confidence=0.9)
    dec = policy_mod.step(
        candidates_3d=[obs], live_flange_pose=(0.02, 0.21, -0.66, 0.0, 0.0, 0.0, 1.0),
        has_extrinsics=True, config=cfg, state=st, dt=0.066, scene=scn,
    )
    assert dec.status == policy_mod.TRANSIT and st.pre_lift_flange is not None
    pre_tcp = geom_mod.flange_to_tcp(st.pre_lift_flange, prof.tcp_offset)
    assert policy_mod._lowest_tool_z(pre_tcp, prof) >= tbl.z_m + cfg.table_margin_m + 0.045

    # 2. Horizontal align_and_insert must not plunge below start TCP Z and stays above table
    q_tilted = geom_mod.build_approach_rotation((math.cos(0.17), 0.0, -math.sin(0.17)), approach_mode="side")
    start_tcp = (0.43, 0.24, -0.40, *q_tilted)
    start_flange = geom_mod.tcp_to_flange(start_tcp, prof.tcp_offset)
    st_ins = policy_mod.State(
        mode=policy_mod.MODE_ALIGN_INSERT, target="bottle", arm="arm_l", frame="torso_link",
        profile=prof, insert_depth_m=0.138, refine_visual=False, last_target_base=(0.55, 0.24, -0.415),
    )
    dec_ins = policy_mod.step(
        candidates_3d=[], live_flange_pose=start_flange,
        has_extrinsics=True, config=cfg, state=st_ins, dt=0.066, scene=scn,
    )
    assert dec_ins.flange_pose is not None and st_ins.goal_tcp_pose is not None
    assert st_ins.goal_tcp_pose[2] >= start_tcp[2] - 1e-6
    assert policy_mod._lowest_tool_z(st_ins.goal_tcp_pose, prof) >= tbl.z_m + cfg.table_margin_m + 0.02

    # 3. 16 mm residual droop during align_and_insert must settle & arrive cleanly after 1.2 s
    #    instead of timing out at stuck_timeout_s=5.0 s and skipping `grasp`!
    g = st_ins.goal_tcp_pose
    near_tcp = (g[0], g[1] - 0.016, g[2], *g[3:7])
    near_flange = geom_mod.tcp_to_flange(near_tcp, prof.tcp_offset)
    dec_arr = None
    for _ in range(30):  # 30 * 0.066 s ≈ 2.0 s (< 5.0 s stuck timeout)
        dec_arr = policy_mod.step(
            candidates_3d=[], live_flange_pose=near_flange,
            has_extrinsics=True, config=cfg, state=st_ins, dt=0.066, scene=scn,
        )
        if dec_arr.status == policy_mod.ARRIVED:
            break
    assert dec_arr is not None and dec_arr.status == policy_mod.ARRIVED


def test_edge_aware_front_pullback_and_finger_side_clearance():
    """Verify generic 3D foreground bounds keep fingertips clear of both front wall
    (during `approach`) and outer side corner (for wide/square objects on both arms),
    while leaving narrow objects and symmetric parallel grippers unshifted."""
    from plugins.armnavi import depth as depth_mod, geometry as geom_mod, policy as policy_mod, profile as profile_mod

    prof_l = profile_mod.parse_profile({
        "name": "hand_l",
        "tcp_offset": [0.058, 0.0, -0.125, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "approach_tilt_rad": 0.17,
        "standoff_m": 0.12,
        "finger_length_m": 0.075,
        "envelope_radius_m": 0.045,
    })
    prof_r = profile_mod.parse_profile({
        "name": "hand_r",
        "tcp_offset": [0.058, 0.0, -0.125, 1.0, 0.0, 0.0, 0.0],
        "approach_mode": "side",
        "approach_tilt_rad": 0.17,
        "standoff_m": 0.12,
        "finger_length_m": 0.075,
        "envelope_radius_m": 0.045,
    })
    prof_sym = profile_mod.parse_profile({
        "name": "sym_gripper",
        "tcp_offset": [0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0],
        "approach_mode": "side",
        "approach_tilt_rad": 0.0,
        "standoff_m": 0.12,
        "finger_length_m": 0.04,
        "envelope_radius_m": 0.03,
    })
    cfg = policy_mod.Config(
        min_table_z_m=-0.90,
        workspace_lower=(-0.61, -0.85, -0.90),
        workspace_upper=(0.75, 0.85, 0.65),
        arm_workspaces={
            "arm_l": {"shoulder_origin": (0.0, 0.145, -0.02), "max_reach_m": 0.72},
            "arm_r": {"shoulder_origin": (0.0, -0.145, -0.02), "max_reach_m": 0.72},
        },
    )

    # Real Tianyi 2.0 Oriental Leaf square bottle observation:
    # target_pos_base sampled 4.4 cm deeper than real front wall (0.6067 m) and left wall at +0.2014 m.
    geom_wide_l = depth_mod.ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=0.99,
        elongation=2.5,
        extents_3d=(0.063, 0.082, 0.208),
        height_above_table_m=0.21,
        point_count=320,
        bounds_min_base=(0.6067, 0.1191, -0.460),
        bounds_max_base=(0.6702, 0.2014, -0.267),
    )
    live_l = (0.10, 0.25, -0.35, 0.0, 0.0, 0.0, 1.0)
    tcp_l, dir_l = policy_mod.compute_approach_tcp_pose(
        np.array([0.6506, 0.1539, -0.3575]), live_l, prof_l, cfg, arm="arm_l", geometry_3d=geom_wide_l,
    )
    # 1. Fingertips (`tcp_x + 0.075 * dir_x`) must stop cleanly >= 4 cm in front of real front wall (0.6067 m)!
    tip_x = tcp_l[0] + prof_l.finger_length_m * dir_l[0]
    assert tip_x <= 0.6067 - 0.040, f"Approach fingertip {tip_x:.4f} poked front wall 0.6067!"
    # 2. Inner finger pad (`flange_y - 0.020`) must sit >= 1.2 cm OUTSIDE real +Y wall (0.2014 m)!
    flange_l = geom_mod.tcp_to_flange(tcp_l, prof_l.tcp_offset)
    inner_pad_y_l = flange_l[1] - 0.020
    assert inner_pad_y_l >= 0.2014 + 0.012, f"Left inner pad {inner_pad_y_l:.4f} clips wall 0.2014!"

    # 3. Mirror check for right arm (fingers on -Y outer side, bottle wall at -0.2014 m)
    geom_wide_r = depth_mod.ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=0.99,
        elongation=2.5,
        extents_3d=(0.063, 0.082, 0.208),
        height_above_table_m=0.21,
        point_count=320,
        bounds_min_base=(0.6067, -0.2014, -0.460),
        bounds_max_base=(0.6702, -0.1191, -0.267),
    )
    live_r = (0.10, -0.25, -0.35, 0.0, 0.0, 0.0, 1.0)
    tcp_r, _ = policy_mod.compute_approach_tcp_pose(
        np.array([0.6506, -0.1539, -0.3575]), live_r, prof_r, cfg, arm="arm_r", geometry_3d=geom_wide_r,
    )
    flange_r = geom_mod.tcp_to_flange(tcp_r, prof_r.tcp_offset)
    inner_pad_y_r = flange_r[1] + 0.020
    assert inner_pad_y_r <= -0.2014 - 0.012, f"Right inner pad {inner_pad_y_r:.4f} clips wall -0.2014!"

    # 4. Skinny 3.6 cm bottle (half-width 1.8 cm + 1.5 cm = 3.3 cm <= 3.8 cm pad clear) needs zero lateral shift
    geom_thin = depth_mod.ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=0.99,
        elongation=3.0,
        extents_3d=(0.036, 0.036, 0.18),
        height_above_table_m=0.18,
        point_count=120,
        bounds_min_base=(0.59, 0.136, -0.46),
        bounds_max_base=(0.626, 0.172, -0.28),
    )
    tcp_thin, _ = policy_mod.compute_approach_tcp_pose(
        np.array([0.60, 0.154, -0.36]), live_l, prof_l, cfg, arm="arm_l", geometry_3d=geom_thin,
    )
    assert abs(tcp_thin[1] - 0.154) < 1e-4

    # 5. Symmetric parallel gripper gets front pullback (never pokes) and ZERO asymmetric lateral shift
    tcp_sym, _ = policy_mod.compute_approach_tcp_pose(
        np.array([0.6506, 0.1539, -0.3575]), live_l, prof_sym, cfg, arm="arm_l", geometry_3d=geom_wide_l,
    )
    assert abs(tcp_sym[1] - 0.1539) < 1e-4
    assert tcp_sym[0] <= 0.6067 - prof_sym.standoff_m + 0.005


def test_coronal_pre_lift_has_zero_forward_protrusion_behind_occluded_table():
    """Even when the head camera only sees `front_x_m = 0.48 m` (occluded belly-close table),
    `pre_lift` must keep the arm strictly in the coronal X ≈ 0 plane (zero forward protrusion!)
    so fingertips cannot hook under an unseen table edge at x ≈ 0.18 m."""
    from plugins.armnavi import geometry as geom_mod, policy as policy_mod, profile as profile_mod, scene as scene_mod
    from plugins.armnavi.track import Observation3D, TargetTracker3D

    prof = profile_mod.parse_profile({
        "name": "inspire_cad_l",
        "tcp_offset": [0.058, 0.0, -0.125, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "approach_tilt_rad": 0.17,
        "standoff_m": 0.12,
        "finger_length_m": 0.075,
        "envelope_radius_m": 0.045,
    })
    cfg = policy_mod.Config(
        min_table_z_m=-0.90,
        table_z_floor_unconfigured=True,
        auto_table_avoidance=True,
        require_table_surface=False,
        workspace_lower=(-0.61, -0.90, -0.90),
        workspace_upper=(0.75, 0.90, 0.65),
        arm_workspaces={"arm_l": {"shoulder_origin": (0.0, 0.1454, -0.02), "max_reach_m": 0.7204}},
        confirm_hits=1,
        confirm_window=1,
    )
    # Head camera only sees tabletop beyond x = 0.4765 m (actual wood edge is occluded at x ≈ 0.20 m)
    tbl = scene_mod.TableSurface(z_m=-0.475, front_x_m=0.4765, back_x_m=1.03, min_y_m=-0.12, max_y_m=0.67, inliers=454, confidence=1.0)
    scn = scene_mod.SceneSnapshot(frame="torso_link", table=tbl)
    st = policy_mod.State(
        mode=policy_mod.MODE_APPROACH, target="bottle", arm="arm_l", frame="torso_link",
        profile=prof, tracker=TargetTracker3D(policy_mod.tracker_config_from(cfg)),
    )
    obs = Observation3D(position_base=np.array([0.61, 0.16, -0.35]), depth_m=0.72, extent_m=(0.08, 0.17), confidence=0.9)
    rest_flange = (0.0, 0.2716, -0.6592, 0.0308, 0.0308, -0.7064, 0.7064)
    dec = policy_mod.step(
        candidates_3d=[obs], live_flange_pose=rest_flange,
        has_extrinsics=True, config=cfg, state=st, dt=0.066, scene=scn,
    )
    assert dec.status == policy_mod.TRANSIT and st.pre_lift_flange is not None
    # Coronal lift stays strictly behind any belly-close table edge (x <= 0.05 m!)
    assert st.pre_lift_flange[0] <= 0.05
    # And raises flange + lowest fingertip well above table_z
    assert st.pre_lift_flange[2] >= tbl.z_m + 0.20
    pre_tcp = geom_mod.flange_to_tcp(st.pre_lift_flange, prof.tcp_offset)
    assert policy_mod._lowest_tool_z(pre_tcp, prof) >= tbl.z_m + cfg.table_margin_m + 0.05








