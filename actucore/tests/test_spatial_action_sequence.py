"""Comprehensive offline unit tests for ActuCore ``spatial_action_sequence``."""

from __future__ import annotations

from pathlib import Path
import sys
import math

import numpy as np
import pytest

ACTUCORE_DIR = Path(__file__).resolve().parents[1]
if str(ACTUCORE_DIR) not in sys.path:
    sys.path.insert(0, str(ACTUCORE_DIR))

from plugins.spatial import SpatialActionSequencePlugin
from plugins.spatial.collision import CollisionChecker
from plugins.spatial.frames import FrameRegistry
from plugins.spatial.kinematics import KinematicTree
from plugins.spatial.planner import PlanError, TrajectoryPlanner
from plugins.spatial.qp_solver import TaskTarget, WholeBodyQPSolver


# ── Synthetic cross-embodiment URDFs (always available in CI without external repos) ──

PRISMATIC_DUAL_ARM_URDF = """<?xml version="1.0"?>
<robot name="cruzr_like_prismatic">
  <link name="base_link"><inertial><mass value="20.0"/><origin xyz="0 0 0.2"/></inertial></link>
  <link name="prismatic_link">
    <inertial><mass value="8.0"/><origin xyz="0 0 0.4"/></inertial>
    <collision><origin xyz="0 0 0.3"/><geometry><box size="0.20 0.24 0.40"/></geometry></collision>
  </link>
  <joint name="prismatic_joint" type="prismatic">
    <parent link="base_link"/><child link="prismatic_link"/>
    <origin xyz="0 0 0.80" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.35" upper="0.40" effort="100" velocity="0.3"/>
  </joint>

  <!-- Right 3-DoF arm -->
  <link name="r_upper"/><link name="r_fore"/>
  <link name="r_eef"><collision><origin xyz="0 0 0"/><geometry><sphere radius="0.04"/></geometry></collision></link>
  <joint name="r_j1" type="revolute">
    <parent link="prismatic_link"/><child link="r_upper"/>
    <origin xyz="0 -0.25 0.20"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>
  <joint name="r_j2" type="revolute">
    <parent link="r_upper"/><child link="r_fore"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>
  <joint name="r_j3" type="revolute">
    <parent link="r_fore"/><child link="r_eef"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>

  <!-- Left 3-DoF arm -->
  <link name="l_upper"/><link name="l_fore"/>
  <link name="l_eef"><collision><origin xyz="0 0 0"/><geometry><sphere radius="0.04"/></geometry></collision></link>
  <joint name="l_j1" type="revolute">
    <parent link="prismatic_link"/><child link="l_upper"/>
    <origin xyz="0 0.25 0.20"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>
  <joint name="l_j2" type="revolute">
    <parent link="l_upper"/><child link="l_fore"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>
  <joint name="l_j3" type="revolute">
    <parent link="l_fore"/><child link="l_eef"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>

  <!-- 2-DoF Head + 1-DoF Gripper -->
  <link name="head_yaw_link"/><link name="head_link"/>
  <joint name="head_yaw" type="revolute">
    <parent link="prismatic_link"/><child link="head_yaw_link"/>
    <origin xyz="0 0 0.45"/><axis xyz="0 0 1"/><limit lower="-1.0" upper="1.0" velocity="1.0"/>
  </joint>
  <joint name="head_pitch" type="revolute">
    <parent link="head_yaw_link"/><child link="head_link"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/><limit lower="-0.6" upper="0.6" velocity="1.0"/>
  </joint>
  <link name="r_finger"/>
  <joint name="r_gripper" type="prismatic">
    <parent link="r_eef"/><child link="r_finger"/>
    <origin xyz="0.05 0 0"/><axis xyz="0 1 0"/><limit lower="0.0" upper="1.0" velocity="2.0"/>
  </joint>
</robot>
"""

PRISMATIC_DESC = {
    "control_interface": "motus.control/1",
    "mode": "joint_position",
    "dof": 10,
    "joint_names": [
        "prismatic_joint",
        "l_j1", "l_j2", "l_j3",
        "r_j1", "r_j2", "r_j3",
        "head_yaw", "head_pitch",
        "r_gripper",
    ],
    "limits": {
        "lower": [-0.35, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5, -1.0, -0.6, 0.0],
        "upper": [0.40, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 1.0, 0.6, 1.0],
        "max_velocity": [0.3, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
    },
    "groups": [
        {"name": "torso", "offset": 0, "count": 1, "unit": "m", "resource": "lower_body"},
        {"name": "left_arm", "offset": 1, "count": 3, "unit": "rad", "resource": "arm_l"},
        {"name": "right_arm", "offset": 4, "count": 3, "unit": "rad", "resource": "arm_r"},
        {"name": "head", "offset": 7, "count": 2, "unit": "rad", "resource": "head"},
        {"name": "right_gripper", "offset": 9, "count": 1, "unit": "ratio", "resource": "gripper"},
    ],
    "base_axes": {"forward": "+x", "left": "+y", "up": "+z"},
}

REVOLUTE_TORSO_URDF = """<?xml version="1.0"?>
<robot name="kuavo_like_revolute">
  <link name="base_link"/>
  <link name="waist_pitch_link"/>
  <link name="waist_yaw_link"/>
  <joint name="waist_pitch" type="revolute">
    <parent link="base_link"/><child link="waist_pitch_link"/>
    <origin xyz="0 0 0.70"/><axis xyz="0 1 0"/><limit lower="-0.5" upper="0.8" velocity="0.35"/>
  </joint>
  <joint name="waist_yaw" type="revolute">
    <parent link="waist_pitch_link"/><child link="waist_yaw_link"/>
    <origin xyz="0 0 0.20"/><axis xyz="0 0 1"/><limit lower="-0.8" upper="0.8" velocity="0.45"/>
  </joint>
  <link name="arm_1"/><link name="arm_eef"/>
  <joint name="arm_j1" type="revolute">
    <parent link="waist_yaw_link"/><child link="arm_1"/>
    <origin xyz="0 -0.2 0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>
  <joint name="arm_j2" type="revolute">
    <parent link="arm_1"/><child link="arm_eef"/>
    <origin xyz="0.4 0 0"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>
  </joint>
</robot>
"""

REVOLUTE_DESC = {
    "control_interface": "motus.control/1",
    "mode": "joint_position",
    "dof": 4,
    "joint_names": ["waist_pitch", "waist_yaw", "arm_j1", "arm_j2"],
    "limits": {
        "lower": [-0.5, -0.8, -2.5, -2.5],
        "upper": [0.8, 0.8, 2.5, 2.5],
        "max_velocity": [0.35, 0.45, 1.0, 1.0],
    },
    "groups": [
        {"name": "torso", "offset": 0, "count": 2, "unit": "rad", "resource": "lower_body"},
        {"name": "right_arm", "offset": 2, "count": 2, "unit": "rad", "resource": "arm_r"},
    ],
}


def _make_loaded_plugin(urdf=PRISMATIC_DUAL_ARM_URDF, desc=PRISMATIC_DESC):
    plugin = SpatialActionSequencePlugin({"self_collision_check": True, "collision_margin_m": 0.02})
    plugin.load_model(urdf, desc)
    plugin.update_joint_state(desc["joint_names"], [0.0] * desc["dof"])
    return plugin


# ── 1. Kinematics & Cross-Embodiment Generalization ─────────────────────────

def test_prismatic_rail_kinematics_and_conditional_upright():
    tree = KinematicTree(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    assert tree.parts["torso"].joint_types == ("prismatic",)
    assert tree.parts["torso"].controllable_axes == ("z",)
    assert tree.act_units[0] == "m"
    assert tree.act_units[1] == "rad"
    assert tree.has_rotational_torso_pitch is False  # vertical rail is naturally upright
    assert 0 in tree.shared_ancestor_indices

    # Verify prismatic Jacobian column is pure [0, 0, 1, 0, 0, 0]
    fk = tree.forward_kinematics(np.zeros(tree.dof))
    J = tree.link_jacobian("r_eef", fk)
    np.testing.assert_allclose(J[:, 0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], atol=1e-9)


def test_revolute_torso_activates_upright_constraint():
    tree = KinematicTree(REVOLUTE_TORSO_URDF, REVOLUTE_DESC)
    assert tree.has_rotational_torso_pitch is True
    assert 0 in tree.shared_ancestor_indices and 1 in tree.shared_ancestor_indices


def test_locked_joint_zero_motion():
    desc = dict(REVOLUTE_DESC)
    desc["limits"] = {
        "lower": [0.0, -0.8, -2.5, -2.5],  # waist_pitch locked at [0, 0] like G1
        "upper": [0.0, 0.8, 2.5, 2.5],
        "max_velocity": [0.35, 0.45, 1.0, 1.0],
    }
    tree = KinematicTree(REVOLUTE_TORSO_URDF, desc)
    assert bool(tree.act_locked[0]) is True
    assert tree.has_rotational_torso_pitch is False
    solver = WholeBodyQPSolver(tree)
    res = solver.step(
        np.zeros(tree.dof),
        [TaskTarget(part="right_arm", mode="pose", position=np.array([0.35, -0.1, 0.85]))],
        dt=0.05,
    )
    assert abs(res.qd[0]) < 1e-12


# ── 2. Action Contracts, Wildcards, Safety & Diagnostics ────────────────────

def test_start_rejects_flying_wires():
    plugin = SpatialActionSequencePlugin({})
    assert plugin.dispatch("action_sequence", {"action": "start"})["ok"] is False
    assert plugin.dispatch("action_sequence", {"action": "start", "input_topic": "relative/topic"})["ok"] is False
    ok = plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints"})
    assert ok["ok"] is True


def test_torso_null_wildcard_and_uncontrollable_axis_rejection():
    plugin = _make_loaded_plugin()
    # Legal: control only Z on vertical rail using null wildcards
    res = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "torso",
        "frame": "base",
        "position": [None, None, 1.05],
        "dry_run": True,
    })
    assert res["ok"] is True
    assert res["dry_run"] is True

    # Fail-closed: trying to move vertical rail in X
    bad = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "torso",
        "frame": "base",
        "position": [0.25, 0.0, 1.05],
    })
    assert bad["ok"] is False
    assert bad["error_code"] == "uncontrollable_axis"


def test_move_part_all_fail_closed_on_base_allowed_on_relative():
    plugin = _make_loaded_plugin()
    bad = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "all",
        "frame": "base",
        "position": [0.4, 0.0, 1.0],
    })
    assert bad["ok"] is False
    assert bad["error_code"] == "invalid_part_for_absolute_move"

    ok = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "all",
        "frame": "relative",
        "position": [0.0, 0.0, 0.05],
        "dry_run": True,
    })
    assert ok["ok"] is True


def test_assist_scope_ceiling_tightening_only():
    plugin = _make_loaded_plugin()
    # Set safety ceiling to local_only
    cfg = plugin.dispatch("action_sequence", {"action": "config", "assist_scope": "local_only"})
    assert cfg["ok"] is True
    # Requesting upper_body must be rejected
    bad = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "right_arm",
        "frame": "relative",
        "position": [0.0, 0.0, 0.05],
        "assist_scope": "upper_body",
    })
    assert bad["ok"] is False
    assert "ceiling" in bad["error"]


def test_movej_pure_targets_and_magic_string_rejected():
    plugin = _make_loaded_plugin()
    bad = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": "rest"})
    assert bad["ok"] is False
    assert bad["error_code"] == "invalid_target"

    ok_dict = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "torso",
        "target": {"prismatic_joint": 0.15},
        "mode": "absolute",
        "dry_run": True,
    })
    assert ok_dict["ok"] is True

    over_lim = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "torso",
        "target": [0.99],  # > 0.40 m limit
    })
    assert over_lim["ok"] is False
    assert over_lim["error_code"] == "joint_limit_exceeded"


def test_execute_parallel_lock_relative_pose_and_spline_and_helix():
    plugin = _make_loaded_plugin()
    res = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [
            {
                "parallel": [
                    {"type": "move", "part": "left_arm", "frame": "relative", "position": [0.0, 0.0, 0.08]},
                    {"type": "move", "part": "right_arm", "frame": "relative", "position": [0.0, 0.0, 0.08]},
                ],
                "lock_relative_pose": True,
            },
            {
                "type": "spline",
                "part": "right_arm",
                "frame": "relative",
                "waypoints": [[0.0, 0.02, 0.02], [0.0, 0.04, 0.0]],
            },
            {
                "type": "arc",
                "part": "right_arm",
                "frame": "relative",
                "center": [-0.04, 0.0, 0.0],
                "radius": 0.04,
                "plane": "xy",
                "angle_deg": 45.0,
                "pitch_m": 0.01,
            },
            {"type": "wait", "duration_s": 0.1},
            {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.0, 0.0, 0.0]},
        ],
    })
    assert res["ok"] is True
    assert res["segments"] == 5


def test_frames_session_scoped_clear_on_restart():
    plugin = _make_loaded_plugin()
    r = plugin.dispatch("action_sequence", {
        "action": "set_frame",
        "name": "ext_cam",
        "parent": "base",
        "translation_m": [0.5, 0.0, 1.0],
        "rotation_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
    })
    assert r["ok"] is True and "ext_cam" in r["frames"]
    # Restart clears session memory frames (fail-closed)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints"})
    st = plugin.dispatch("action_sequence", {"action": "get_state"})
    assert "ext_cam" not in st["frames"]


# ── 3. Multi-Part control/eef Stream & Unit-Separated Contact Guard ──────────

def test_multipart_control_eef_stream_and_unit_contact_guard():
    plugin = _make_loaded_plugin()
    engine = plugin._engine
    assert engine is not None
    q_zero = np.zeros(plugin._tree.dof)

    # Multi-part tasks in one frame: right_arm pose + torso Z + head look_at + gripper aperture
    ok, msg = engine.ingest_eef_message(
        {
            "obs_stamp_ms": 1735050000123,
            "frame": "base",
            "tasks": {
                "right_arm": {"mode": "pose", "position": [0.55, -0.25, 1.05]},
                "torso": {"mode": "pose", "position": [None, None, 0.95]},
                "head": {"mode": "look_at", "target_m": [0.55, -0.25, 1.05]},
                "right_gripper": {"mode": "aperture", "value": 0.6},
            },
        },
        q_zero,
        now_mono=10.0,
    )
    assert ok is True, msg
    q_cmd, obs_ms = engine.step_tick(0.02, q_zero, now_mono=10.02)
    assert q_cmd is not None and obs_ms == 1735050000123
    # Gripper and prismatic torso both moved
    assert q_cmd[9] > 0.0
    assert q_cmd[0] > 0.0

    # Unit-separated following error guard: 5 cm stall on prismatic rail (> 0.02 m) triggers contact guard!
    events = []
    engine._on_event = events.append
    plan = plugin._planner.plan_move(
        q_zero, part="torso", frame="base", position=[None, None, 1.0], stop_on_contact=True
    )
    engine.start_trajectory("act_guarded", plan, q_zero)
    engine._q_cmd[0] = 0.05  # simulated 5 cm command vs 0.0 m measured -> > 0.02 m limit
    q_hold, obs_ms_hold = engine.step_tick(0.02, q_zero, now_mono=10.10, joint_obs_stamp_ms=1735050000999)
    assert q_hold is not None and abs(q_hold[0]) < 1e-9
    assert obs_ms_hold == 1735050000999
    assert len(events) == 1 and events[0].status == "completed" and events[0].payload["contact_detected"] is True


def test_string_list_input_topics_and_info_topic_in():
    plugin = SpatialActionSequencePlugin({})
    res = plugin.dispatch("action_sequence", {
        "action": "start",
        "input_topics": ["/robot/state/joints", "/upstream/control/eef"],
    })
    assert res["ok"] is True
    assert res["skeleton_topic"] == "/robot/state/joints"
    assert res["eef_topic"] == "/upstream/control/eef"
    info = plugin.dispatch("action_sequence", {"action": "info"})
    topics = {(t["format"], t["topic"]) for t in info["topic_in"]}
    assert ("sensor/skeleton", "/robot/state/joints") in topics
    assert ("control/eef", "/upstream/control/eef") in topics


def test_trajectory_uses_real_joint_obs_stamp_and_partial_stop_motion():
    plugin = _make_loaded_plugin()
    engine = plugin._engine
    q_zero = np.zeros(plugin._tree.dof)

    # 1. Trajectory tick propagates exact joint_obs_stamp_ms (never fabricates now)
    plan = plugin._planner.plan_move(q_zero, part="right_arm", frame="relative", position=[0.0, 0.0, 0.05])
    engine.start_trajectory("act_stamp", plan, q_zero)
    q_none, stamp_none = engine.step_tick(0.02, q_zero, now_mono=20.0, joint_obs_stamp_ms=None)
    assert q_none is None and stamp_none is None
    q_out, stamp_out = engine.step_tick(0.02, q_zero, now_mono=20.02, joint_obs_stamp_ms=1700000000123)
    assert q_out is not None and stamp_out == 1700000000123

    # 2. stop_motion(part="right_arm") only drops right_arm from multi-part stream
    ok, _ = engine.ingest_eef_message(
        {
            "obs_stamp_ms": 1700000000200,
            "tasks": {
                "right_arm": {"mode": "pose", "position": [0.55, -0.25, 1.05]},
                "head": {"mode": "look_at", "target_m": [0.55, 0.0, 1.05]},
            },
        },
        q_zero,
        now_mono=20.1,
    )
    assert ok is True
    stop_r = engine.stop_motion("right_arm")
    assert stop_r["ok"] is True
    assert stop_r["remaining_stream_parts"] == ["head"]


def test_restart_config_validation_and_movej_torso_tilt_guard():
    plugin = _make_loaded_plugin(REVOLUTE_TORSO_URDF, REVOLUTE_DESC)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints"})
    # Invalid boolean rejected
    bad_cfg = plugin.dispatch("action_sequence", {"action": "config", "self_collision_check": "maybe"})
    assert bad_cfg["ok"] is False
    # Valid restart-scoped change while running does not falsely mutate info() effective value
    ok_cfg = plugin.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.05})
    assert ok_cfg["ok"] is True and "collision_margin_m" in ok_cfg["restart_required"]
    assert plugin.dispatch("action_sequence", {"action": "info"})["collision_margin_m"] == 0.02

    # Single-joint movej that tilts torso past 45 deg (0.785 rad) is rejected fail-closed
    bad_tilt = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "torso",
        "target": {"waist_pitch": 0.8},  # 45.8 deg > 45 deg
    })
    assert bad_tilt["ok"] is False
    assert bad_tilt["error_code"] == "torso_tilt_exceeded"


def test_schema_declares_completion_hooks_and_interrupt():
    plugin = _make_loaded_plugin()
    tool = plugin.get_tools()[0]
    schema = tool["inputSchema"]
    assert "interrupt" in schema["properties"]["action"]["enum"]
    assert "move" in schema["x-completion"]["actions"]
    assert schema["x-hooks"]["on_interrupt_all"]["action"] == "stop_motion"
    assert schema["x-resource"] == ["whole_body"]


def test_singularity_escape_straight_arm_and_inertia_prefers_arm():
    """Verify generic multi-start escapes straight-arm singularity and inertia weighting favors arm over heavy torso."""
    straight_arm_urdf = """<?xml version="1.0"?>
    <robot name="straight_arm">
      <link name="base_link"/><link name="l1"/><link name="eef"/>
      <joint name="j1" type="revolute">
        <parent link="base_link"/><child link="l1"/>
        <origin xyz="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0" velocity="1.0"/>
      </joint>
      <joint name="j2" type="revolute">
        <parent link="l1"/><child link="eef"/>
        <origin xyz="0.3 0 0"/><axis xyz="0 1 0"/><limit lower="0.0" upper="2.2" velocity="1.0"/>
      </joint>
      <link name="tip"/>
      <joint name="tip_f" type="fixed"><parent link="eef"/><child link="tip"/><origin xyz="0.3 0 0"/></joint>
    </robot>
    """
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 2,
        "joint_names": ["j1", "j2"],
        "groups": [{"name": "arm", "offset": 0, "count": 2, "unit": "rad", "resource": "arm"}],
    }
    tree = KinematicTree(straight_arm_urdf, desc)
    solver = WholeBodyQPSolver(tree)
    res = solver.solve_ik(
        np.array([0.0, 0.0]),
        [TaskTarget(part="arm", mode="pose", position=np.array([0.45, 0.0, 0.0]))],
    )
    assert res.converged is True
    assert res.max_pos_err_m < 0.006

    # Physical inertia weighting: heavy prismatic torso vs light arm
    ptree = KinematicTree(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    fk0 = ptree.forward_kinematics(np.zeros(ptree.dof))
    M_diag = ptree.joint_effective_inertia(fk0)
    # Heavy torso carrying 8kg prismatic_link has higher effective inertia than distal arm joints
    assert M_diag[0] > M_diag[6]
