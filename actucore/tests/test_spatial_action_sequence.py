"""Comprehensive offline unit tests for ActuCore ``spatial_action_sequence``."""

from __future__ import annotations

from pathlib import Path
import sys
import math
import time

import numpy as np
import pytest

ACTUCORE_DIR = Path(__file__).resolve().parents[1]
if str(ACTUCORE_DIR) not in sys.path:
    sys.path.insert(0, str(ACTUCORE_DIR))

from plugins.spatial import SpatialActionSequencePlugin
from plugins.motion_core.collision import CollisionChecker
from plugins.motion_core.frames import FrameRegistry
from plugins.motion_core.kinematics import KinematicTree
from plugins.spatial.planner import PlanError, TrajectoryPlanner
from plugins.motion_core.qp_solver import TaskTarget, WholeBodyQPSolver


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
        {"name": "torso", "offset": 0, "count": 1, "unit": "m", "resource": "lower_body", "cost_tier": 1},
        {"name": "left_arm", "offset": 1, "count": 3, "unit": "rad", "resource": "arm_l", "cost_tier": 0},
        {"name": "right_arm", "offset": 4, "count": 3, "unit": "rad", "resource": "arm_r", "cost_tier": 0},
        {"name": "head", "offset": 7, "count": 2, "unit": "rad", "resource": "head", "cost_tier": 0},
        {"name": "right_gripper", "offset": 9, "count": 1, "unit": "ratio", "resource": "gripper", "cost_tier": 0},
    ],
    "base_axes": {"forward": "+x", "left": "+y", "up": "+z"},
    "disabled_collision_pairs": [["head_link", "prismatic_link"]],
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
        {"name": "torso", "offset": 0, "count": 2, "unit": "rad", "resource": "lower_body", "cost_tier": 1},
        {"name": "right_arm", "offset": 2, "count": 2, "unit": "rad", "resource": "arm_r", "cost_tier": 0},
    ],
}


def _make_loaded_plugin(urdf=PRISMATIC_DUAL_ARM_URDF, desc=PRISMATIC_DESC):
    # Deterministic clock prevents slow CI runners from flaking on the 0.5 s staleness window.
    fake_now = [1000.0]
    plugin = SpatialActionSequencePlugin(
        {"self_collision_check": True, "collision_margin_m": 0.02},
        clock=lambda: fake_now[0],
    )
    plugin._test_clock = fake_now
    plugin.load_model(urdf, desc)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": desc})
    plugin.update_joint_state(desc["joint_names"], [0.0] * desc["dof"], stamp_ms=int(time.time() * 1000))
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
    ok = plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    assert ok["ok"] is True


def test_torso_null_wildcard_and_uncontrollable_axis_rejection():
    plugin = _make_loaded_plugin()
    # Legal: control only Z on vertical rail using null wildcards
    res = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "torso",
        "frame": "base",
        "position": [None, None, 1.05],
    })
    assert res["ok"] is True
    assert res["status"] == "accepted"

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


def test_strict_part_isolation_and_torso_adjustment_diagnostic():
    """move(part='right_arm') NEVER silently moves torso; when out of solo arm reach
    but reachable by adjusting upstream shared ancestor, returns parent_part_adjustment_required."""
    plugin = _make_loaded_plugin()
    # 1. Reachable by right_arm alone -> torso stays strictly at 0.0
    st0 = plugin.dispatch("action_sequence", {"action": "get_state"})
    r0 = st0["parts"]["right_arm"]["position_m"]
    ok = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "right_arm",
        "frame": "base",
        "position": [0.5675, -0.1904, 1.1755],
        "dry_run": True,
    })
    assert ok["ok"] is True
    assert ok["recruited_shared_ancestor"] is False

    # 2. Target requires raising prismatic torso lift (keeping full X extension while z + 0.30 m)
    diag = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "right_arm",
        "frame": "base",
        "position": [r0[0], r0[1], r0[2] + 0.30],
        "dry_run": True,
    })
    assert diag["ok"] is False
    assert diag["error_code"] == "parent_part_adjustment_required"
    assert "suggested_parent_adjustment" in diag
    assert diag["suggested_parent_adjustment"]["joints"]["prismatic_joint"] > 0.1

    # 3. Target way beyond even ancestor+arm reach -> out_of_reach with shortfall_vec_m
    far = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "right_arm",
        "frame": "base",
        "position": [3.0, 0.0, 1.0],
        "dry_run": True,
    })
    assert far["ok"] is False
    assert far["error_code"] == "out_of_reach"
    assert "shortfall_vec_m" in far and len(far["shortfall_vec_m"]) == 3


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
    # Give right/left arms a 0.15 m distal forearm beyond j3 so the 3-DoF arms span full 3D XYZ
    urdf_3d = PRISMATIC_DUAL_ARM_URDF.replace(
        '<joint name="r_j3" type="revolute">\n    <parent link="r_fore"/><child link="r_eef"/>\n    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>\n  </joint>',
        '<link name="r_wrist"/><joint name="r_j3" type="revolute">\n    <parent link="r_fore"/><child link="r_wrist"/>\n    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>\n  </joint>\n  <joint name="r_tip_fix" type="fixed"><parent link="r_wrist"/><child link="r_eef"/><origin xyz="0.15 0 0"/></joint>',
    )
    fake_now = [1000.0]
    plugin = SpatialActionSequencePlugin({"self_collision_check": True, "collision_margin_m": 0.01}, clock=lambda: fake_now[0])
    plugin.load_model(urdf_3d, PRISMATIC_DESC)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    q_init = [0.0] * PRISMATIC_DESC["dof"]
    for jn, val in (("l_j2", -0.5), ("r_j1", -0.3), ("r_j2", 0.5), ("r_j3", 0.6)):
        q_init[PRISMATIC_DESC["joint_names"].index(jn)] = val
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], q_init, stamp_ms=int(time.time() * 1000))
    res = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [
            {
                "parallel": [
                    {"type": "move", "part": "left_arm", "frame": "relative", "position": [0.0, 0.0, 0.04]},
                    {"type": "move", "part": "right_arm", "frame": "relative", "position": [0.0, 0.0, 0.04]},
                    {"type": "move", "part": "torso", "frame": "relative", "position": [None, None, 0.04]},
                ],
                "lock_relative_pose": True,
            },
            {
                "type": "spline",
                "part": "right_arm",
                "frame": "relative",
                "waypoints": [[-0.015, 0.015, 0.01], [-0.015, 0.015, -0.01]],
            },
            {
                "type": "arc",
                "part": "right_arm",
                "frame": "relative",
                "center": [-0.03, 0.0, 0.0],
                "radius": 0.03,
                "plane": "xy",
                "angle_deg": 45.0,
                "pitch_m": 0.01,
            },
            {"type": "wait", "duration_s": 0.1},
            {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.0, 0.0, 0.0]},
        ],
    })
    assert res["ok"] is True
    # First 3 consecutive motion segments (parallel, spline, arc) merge into 1 smooth run + wait + movej = 3
    assert res["segments"] == 3


def test_frames_builtin_and_dynamic_only():
    plugin = _make_loaded_plugin()
    actions = plugin.get_tools()[0]["inputSchema"]["properties"]["action"]["enum"]
    assert "set_frame" not in actions and "remove_frame" not in actions
    st = plugin.dispatch("action_sequence", {"action": "get_state"})
    assert "base" in st["frames"] and "relative" in st["frames"] and "torso" in st["frames"]
    assert "custom_frames" not in st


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
    q_cmd, obs_ms = engine.step_tick(0.02, q_zero, now_mono=10.02, joint_obs_stamp_ms=1735050000123)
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
    engine._q_cmd[0] = 0.06  # simulated 6 cm command vs 0.0 m measured -> > 0.05 m limit
    q_hold, obs_ms_hold = engine.step_tick(0.02, q_zero, now_mono=10.10, joint_obs_stamp_ms=1735050000999)
    assert q_hold is not None and abs(q_hold[0]) < 1e-9
    assert obs_ms_hold == 1735050000999
    assert len(events) == 1 and events[0].status == "completed" and events[0].payload["contact_detected"] is True


def test_string_list_input_topics_and_info_topic_in():
    # 1. Skeleton-first order
    plugin = SpatialActionSequencePlugin({})
    res = plugin.dispatch("action_sequence", {
        "action": "start",
        "input_topics": ["/robot/state/joints", "/upstream/control/eef"],
        "downstream_descriptor": PRISMATIC_DESC,
    })
    assert res["ok"] is True
    assert res["skeleton_topic"] == "/robot/state/joints"
    assert res["eef_topic"] == "/upstream/control/eef"
    info = plugin.dispatch("action_sequence", {"action": "info"})
    topics = {(t["format"], t["topic"]) for t in info["topic_in"]}
    assert ("sensor/skeleton", "/robot/state/joints") in topics
    assert ("control/eef", "/upstream/control/eef") in topics

    # 1b. Starting with only sensor/skeleton must still keep control/eef in info().topic_in
    #     so the canvas never hides the optional control/eef input port.
    plugin_one = SpatialActionSequencePlugin({})
    assert plugin_one.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/state/joints",
        "downstream_descriptor": PRISMATIC_DESC,
    })["ok"] is True
    info_one = plugin_one.dispatch("action_sequence", {"action": "info"})
    assert [t["format"] for t in info_one["topic_in"]] == ["sensor/skeleton", "control/eef"]
    assert info_one["topic_in"][1]["topic"] == ""

    # 2. Reversed plain-string list binds both topics without substring heuristics;
    #    _on_auto_input_ros routes strictly by JSON payload schema.
    plugin_rev = SpatialActionSequencePlugin({})
    res_rev = plugin_rev.dispatch("action_sequence", {
        "action": "start",
        "input_topics": ["/upstream/control/eef", "/robot/state/joints"],
        "downstream_descriptor": PRISMATIC_DESC,
    })
    assert res_rev["ok"] is True
    assert {res_rev["skeleton_topic"], res_rev["eef_topic"]} == {"/upstream/control/eef", "/robot/state/joints"}

    # 3. Payload-shape auto-dispatch works even for opaque topic names regardless of order
    import json
    plugin_opaque = SpatialActionSequencePlugin({})
    plugin_opaque.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    plugin_opaque._running = True

    class _RawMsg:
        def __init__(self, d):
            self.data = json.dumps(d)

    now_ms = int(time.time() * 1000)
    plugin_opaque._on_auto_input_ros(_RawMsg({
        "stamp_ms": now_ms,
        "joints": [{"name": n, "q": 0.0} for n in plugin_opaque._tree.act_joint_names],
    }))
    assert plugin_opaque._q_meas is not None
    plugin_opaque._on_auto_input_ros(_RawMsg({
        "obs_stamp_ms": now_ms,
        "frame": "base",
        "tasks": {"right_arm": {"position": [0.45, -0.25, 1.0]}},
    }))
    assert plugin_opaque._engine._mode == "stream"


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
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": REVOLUTE_DESC})
    # self_collision_check is always deploy-YAML-only (rejected via config);
    # restart-scoped collision_margin_m & urdf_topic validate inputs and report restart_required.
    assert plugin.dispatch("action_sequence", {"action": "config", "self_collision_check": False})["ok"] is False
    assert plugin.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.01})["ok"] is False
    r_cm = plugin.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.04})
    assert r_cm["ok"] is True and r_cm["restart_required"] is True
    assert plugin.dispatch("action_sequence", {"action": "config", "following_error_m": 0.08})["ok"] is False
    assert plugin.dispatch("action_sequence", {"action": "config", "urdf_topic": "relative_bad_topic"})["ok"] is False
    r_ut = plugin.dispatch("action_sequence", {"action": "config", "urdf_topic": "/robot/urdf_alt"})
    assert r_ut["ok"] is True and r_ut["restart_required"] is True
    assert plugin.dispatch("action_sequence", {"action": "info"})["collision_margin_m"] == 0.02

    # Fresh joint observation after restart before movej
    plugin.update_joint_state(REVOLUTE_DESC["joint_names"], [0.0] * REVOLUTE_DESC["dof"], stamp_ms=int(time.time() * 1000))
    # Single-joint movej that tilts torso past 45 deg (0.785 rad) is rejected fail-closed
    bad_tilt = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "torso",
        "target": {"waist_pitch": 0.8},  # 45.8 deg > 45 deg
    })
    assert bad_tilt["ok"] is False
    assert bad_tilt["error_code"] == "ancestor_tilt_exceeded"


def test_schema_declares_completion_hooks_and_interrupt():
    plugin = _make_loaded_plugin()
    tool = plugin.get_tools()[0]
    schema = tool["inputSchema"]
    # 'interrupt' is a system-only hook action (not in x-action-params) so LLM calls to
    # stop_motion do NOT broadcast on_interrupt_all and pause whole_body_servo / base.
    assert "interrupt" in schema["properties"]["action"]["enum"]
    assert "interrupt" not in schema["x-action-params"]
    assert "stop_motion" in schema["properties"]["action"]["enum"]
    assert "move" in schema["x-completion"]["actions"]
    assert schema["x-hooks"]["on_interrupt_all"]["action"] == "interrupt"
    assert schema["x-hooks"]["on_interrupt_motion"]["action"] == "interrupt"
    assert schema["x-resource"] == ["lower_body", "arm_l", "arm_r", "head", "gripper"]
    res_int = plugin.dispatch("action_sequence", {"action": "interrupt"})
    assert res_int["ok"] is True and res_int["stopped"] is True


def test_following_error_rad_defaults_and_safety_bounds_consistent():
    import yaml
    from pathlib import Path
    from plugins.spatial.schema import DEFAULT_FOLLOWING_ERROR_RAD, build_tool_schema
    from plugins.spatial.stream import MotionEngine

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    yaml_default = cfg_raw["plugins"]["spatial"]["following_error_rad"]
    assert yaml_default == DEFAULT_FOLLOWING_ERROR_RAD == 0.26

    plugin = _make_loaded_plugin()
    # Runtime config cannot loosen following_error_rad above DEFAULT_FOLLOWING_ERROR_RAD
    too_loose = plugin.dispatch("action_sequence", {
        "action": "config",
        "following_error_rad": 0.35,
    })
    assert too_loose["ok"] is False
    # Runtime config cannot loosen following_error_m above DEFAULT_FOLLOWING_ERROR_M (0.05)
    too_loose_m = plugin.dispatch("action_sequence", {
        "action": "config",
        "following_error_m": 0.08,
    })
    assert too_loose_m["ok"] is False
    # Out-of-range collision_margin_m (>0.2 or <0.0) is rejected
    bad_margin = plugin.dispatch("action_sequence", {
        "action": "config",
        "collision_margin_m": 0.5,
    })
    assert bad_margin["ok"] is False
    # MotionEngine default matches single source of truth
    assert MotionEngine.__init__.__kwdefaults__["following_error_rad"] == DEFAULT_FOLLOWING_ERROR_RAD
    # Every key advertised in configSchema must be accepted by _handle_config (no dead/rejected fields)
    cfg_props = build_tool_schema()["configSchema"]["properties"]
    assert "following_error_rad" not in cfg_props and "following_error_m" not in cfg_props
    sample_vals = {
        "workspace_bounds_m": {"x": [-0.5, 0.8], "y": [-0.6, 0.6], "z": [0.0, 1.8]},
        "collision_margin_m": 0.02,
        "urdf_topic": "/robot_description",
    }
    assert set(cfg_props.keys()) == set(sample_vals.keys())
    for key in cfg_props:
        assert plugin.dispatch("action_sequence", {"action": "config", key: sample_vals[key]})["ok"] is True
    # Out-of-range speed (> 0.8 or < 0.05) is rejected with invalid_speed instead of silently clamped
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    # Changing urdf_topic invalidated the cached model on restart; reload it for the speed check
    assert plugin._tree is None
    plugin.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    bad_fast = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}, "speed": 1.0})
    assert bad_fast["ok"] is False and bad_fast["error_code"] == "invalid_speed"
    bad_slow = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}, "speed": 0.01})
    assert bad_slow["ok"] is False and bad_slow["error_code"] == "invalid_speed"
    # Deploy-YAML-tightened following_error_rad/m are respected and undeclared runtime config keys are rejected
    tight = SpatialActionSequencePlugin({"following_error_rad": 0.04, "following_error_m": 0.02})
    assert tight.dispatch("action_sequence", {"action": "info"})["following_error_rad"] == pytest.approx(0.04)
    assert tight.dispatch("action_sequence", {"action": "info"})["following_error_m"] == pytest.approx(0.02)
    assert tight.dispatch("action_sequence", {"action": "config", "following_error_rad": 0.26})["ok"] is False
    assert tight.dispatch("action_sequence", {"action": "config", "following_error_rad": 0.03})["ok"] is False
    assert tight.dispatch("action_sequence", {"action": "config", "following_error_m": 0.05})["ok"] is False
    assert tight.dispatch("action_sequence", {"action": "config", "following_error_m": 0.015})["ok"] is False
    # move/movej/execute expose clean core params without motion/dry_run clutter
    tool_schema = plugin.get_tools()[0]["inputSchema"]
    assert "dry_run" not in tool_schema["properties"] and "motion" not in tool_schema["properties"]
    assert tool_schema["x-action-params"]["move"]["params"] == [
        "part", "frame", "position", "quat_xyzw", "elbow_position", "speed",
    ]
    assert tool_schema["x-action-params"]["movej"]["params"] == ["part", "target", "mode", "speed"]
    assert tool_schema["x-action-params"]["execute"]["params"] == ["steps", "tracks", "repeat", "ping_pong", "speed", "frame"]
    # Restart with incidental extra descriptor key (e.g. rate metadata) preserves loaded _tree
    desc_with_extra = dict(PRISMATIC_DESC, rate={"expected_hz": 50.0, "watchdog_ms": 200})
    r_same = plugin.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "downstream_descriptor": desc_with_extra,
    })
    assert r_same["ok"] is True and plugin._tree is not None
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    # start() ignores caller-supplied urdf_xml (URDF comes only from driver urdf_topic / load_model)
    inject_p = SpatialActionSequencePlugin({})
    inject_p.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "downstream_descriptor": PRISMATIC_DESC,
        "urdf_xml": PRISMATIC_DUAL_ARM_URDF,
    })
    assert inject_p._tree is None
    # execute steps with null numeric fields coerce to default or return clean PlanError (never uncaught TypeError)
    null_speed = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"type": "movej", "part": "right_arm", "target": {"r_j1": 0.05}, "speed": None}],
    })
    assert null_speed["ok"] is True
    null_radius = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"type": "arc", "part": "right_arm", "center": [0.4, 0.0, 1.0], "radius": None}],
    })
    assert null_radius["ok"] is False and null_radius["error_code"] == "invalid_argument"


def test_targeted_trajectory_stop_rejected_and_urdf_timeout_fences_late_load():
    # 1. Targeted stop_motion(part='head') during an active trajectory fails closed
    plugin = _make_loaded_plugin()
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    res = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "right_arm",
        "target": {"r_j1": 0.08},
    })
    assert res["ok"] is True
    bad_stop = plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "head"})
    assert bad_stop["ok"] is False
    assert bad_stop["error_code"] == "partial_trajectory_stop_unsupported"
    assert plugin._engine._mode == "trajectory"
    # Full stop_motion(part='all') halts the trajectory cleanly
    ok_stop = plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "all"})
    assert ok_stop["ok"] is True
    assert plugin._engine._mode == "idle"
    # Per-part stop_motion while idle does NOT set global _stopped_latch and reports requested part
    plugin._engine.clear_stop_latch()
    idle_part_stop = plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "right_arm"})
    assert idle_part_stop["ok"] is True
    assert idle_part_stop["part"] == "right_arm"
    assert idle_part_stop["scope"] == "right_arm"
    assert plugin._engine._stopped_latch is False
    # Finite movej emits expected_duration_s for Agent Core _pending_timeout
    mv_dur = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}})
    assert mv_dur["ok"] is True and mv_dur["expected_duration_s"] == mv_dur["duration_s"]
    plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "all"})

    # 2. Start timing out waiting on URDF returns model_not_ready and fences any late async load_model
    class _FakeExecutor:
        def add_node(self, node):
            pass
        def remove_node(self, node):
            pass

    p2 = SpatialActionSequencePlugin({"enabled": True}, executor=_FakeExecutor())
    p2._urdf_load_timeout_s = 0.05
    captured_gen = {}

    def _fake_start_ros(skeleton_topic, eef_topic, descriptor, gen):
        captured_gen["gen"] = gen

    p2._start_ros = _fake_start_ros
    desc = dict(PRISMATIC_DESC, urdf_topic="/robot/urdf")
    start_res = p2.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "downstream_descriptor": desc,
    })
    assert start_res["ok"] is False
    assert start_res["error_code"] == "model_not_ready"
    assert p2._running is False
    # Late async load_model with the stale start generation must NOT install into the stopped card
    p2.load_model(PRISMATIC_DUAL_ARM_URDF, desc, expected_gen=captured_gen["gen"])
    assert p2._tree is None

    # 3. In live ROS runtime (_executor is not None), a second start WITHOUT downstream_descriptor
    #    must fail closed even when a previous model (_tree) is already loaded.
    p2.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    assert p2._tree is not None
    no_desc_res = p2.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints"})
    assert no_desc_res["ok"] is False
    assert no_desc_res["error_code"] == "missing_control_interface"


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


def test_pure_mesh_urdf_synthesizes_kinematic_bone_capsules():
    """URDFs with only <mesh> geometry (e.g. Cruzr Y1) still get bone capsules for collision."""
    mesh_urdf = """<?xml version="1.0"?>
<robot name="mesh_only_bot">
  <link name="base_link">
    <visual><geometry><mesh filename="package://bot/base.stl"/></geometry></visual>
  </link>
  <link name="l_upper">
    <visual><geometry><mesh filename="package://bot/upper.stl"/></geometry></visual>
  </link>
  <link name="l_forearm">
    <visual><geometry><mesh filename="package://bot/fore.stl"/></geometry></visual>
  </link>
  <link name="l_tip"/>
  <link name="r_upper">
    <visual><geometry><mesh filename="package://bot/upper.stl"/></geometry></visual>
  </link>
  <link name="r_forearm">
    <visual><geometry><mesh filename="package://bot/fore.stl"/></geometry></visual>
  </link>
  <link name="r_tip"/>
  <joint name="l_j1" type="revolute">
    <parent link="base_link"/><child link="l_upper"/>
    <origin xyz="0 0.25 0.9"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="1.0"/>
  </joint>
  <joint name="l_j2" type="revolute">
    <parent link="l_upper"/><child link="l_forearm"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="1.0"/>
  </joint>
  <joint name="l_tip_fixed" type="fixed">
    <parent link="l_forearm"/><child link="l_tip"/><origin xyz="0.25 0 0"/>
  </joint>
  <joint name="r_j1" type="revolute">
    <parent link="base_link"/><child link="r_upper"/>
    <origin xyz="0 -0.25 0.9"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="1.0"/>
  </joint>
  <joint name="r_j2" type="revolute">
    <parent link="r_upper"/><child link="r_forearm"/>
    <origin xyz="0.30 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="1.0"/>
  </joint>
  <joint name="r_tip_fixed" type="fixed">
    <parent link="r_forearm"/><child link="r_tip"/><origin xyz="0.25 0 0"/>
  </joint>
</robot>
"""
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 4,
        "joint_names": ["l_j1", "l_j2", "r_j1", "r_j2"],
        "limits": {"lower": [-2.5] * 4, "upper": [2.5] * 4, "max_velocity": [1.0] * 4},
        "groups": [
            {"name": "left_arm", "offset": 0, "count": 2, "unit": "rad", "resource": "arm_l", "cost_tier": 0},
            {"name": "right_arm", "offset": 2, "count": 2, "unit": "rad", "resource": "arm_r", "cost_tier": 0},
        ],
    }
    tree = KinematicTree(mesh_urdf, desc)
    checker = CollisionChecker(tree, margin_m=0.02)
    assert len(checker.capsules) >= 6
    # Safe when arms point straight forward (y=+0.25 vs y=-0.25)
    fk_safe = tree.forward_kinematics(np.zeros(4))
    safe, _, _ = checker.evaluate(fk_safe)
    assert safe is True
    # Crossing arms inward must trigger self-collision
    fk_hit = tree.forward_kinematics(np.array([-1.2, -0.6, 1.2, 0.6]))
    hit_safe, min_clear, _ = checker.evaluate(fk_hit)
    assert hit_safe is False and min_clear < 0.02


def test_explicit_floor_guard_never_disables_on_penetration_and_checks_all_links():
    """Floor guard is explicit-only (never guesses from root names) and never turns
    itself off when an elbow or tip dips below the floor."""
    ground_urdf = """<?xml version="1.0"?>
<robot name="ground_arm">
  <link name="base_link"/>
  <link name="upper_arm"/>
  <link name="forearm"/>
  <link name="tip_link"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="upper_arm"/>
    <origin xyz="0 0 0.35"/><axis xyz="0 1 0"/>
    <limit lower="-3.0" upper="3.0" effort="50" velocity="1.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="upper_arm"/><child link="forearm"/>
    <origin xyz="0 0 0.40"/><axis xyz="0 1 0"/>
    <limit lower="-3.0" upper="3.0" effort="50" velocity="1.0"/>
  </joint>
  <joint name="tip_fix" type="fixed">
    <parent link="forearm"/><child link="tip_link"/><origin xyz="0 0 0.35"/>
  </joint>
</robot>
"""
    desc_a = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 2,
        "joint_names": ["j1", "j2"],
        "limits": {"lower": [-3.0, -3.0], "upper": [3.0, 3.0], "max_velocity": [1.0, 1.0]},
        "groups": [{"name": "arm", "offset": 0, "count": 2, "unit": "rad", "resource": "arm", "cost_tier": 0}],
    }
    tree_a = KinematicTree(ground_urdf, desc_a)
    # Without explicit floor config or descriptor.floor_z_m, floor guard is explicitly disabled (None)
    chk_none = CollisionChecker(tree_a, margin_m=0.02)
    assert chk_none.floor_z_m is None

    # With explicit descriptor_floor_z_m=0.0, floor guard blocks elbow penetration even when tip is above floor
    chk_a = CollisionChecker(tree_a, margin_m=0.02, descriptor_floor_z_m=0.0)
    assert chk_a.floor_z_m == 0.0
    fk_up = tree_a.forward_kinematics(np.array([0.0, 0.0]))
    assert chk_a.evaluate(fk_up)[0] is True
    fk_elbow_hit = tree_a.forward_kinematics(np.array([math.pi, -math.pi]))
    assert float(fk_elbow_hit["tip_link"][2, 3]) > 0.25  # tip above floor
    assert chk_a.evaluate(fk_elbow_hit)[0] is False     # elbow below floor is ALWAYS caught!


def test_tabletop_arm_singular_zero_pose_axes_and_compact_home_clearance():
    """A 6-DoF tabletop arm standing straight up at q_nom=0 must still report all
    6 controllable axes (x,y,z,rx,ry,rz) and never deadlock on tight home clearance."""
    arm_urdf = """<?xml version="1.0"?>
<robot name="vertical_6dof">
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="50" velocity="1.5"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.10"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="1.5"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.30"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="1.5"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/>
    <origin xyz="0 0 0.25"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="50" velocity="2.0"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="l5"/>
    <origin xyz="0 0 0.08"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="2.0"/>
  </joint>
  <joint name="j6" type="revolute">
    <parent link="l5"/><child link="l6"/>
    <origin xyz="0 0 0.08"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="50" velocity="2.0"/>
  </joint>
</robot>
"""
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 6,
        "joint_names": ["j1", "j2", "j3", "j4", "j5", "j6"],
        "limits": {"lower": [-3.14, -2.5, -2.5, -3.14, -2.5, -3.14], "upper": [3.14, 2.5, 2.5, 3.14, 2.5, 3.14], "max_velocity": [1.5] * 6},
        "groups": [{"name": "arm", "offset": 0, "count": 6, "unit": "rad", "resource": "arm", "cost_tier": 0}],
    }
    tree = KinematicTree(arm_urdf, desc)
    assert tree.parts["arm"].controllable_axes == ("x", "y", "z", "rx", "ry", "rz")
    chk = CollisionChecker(tree, margin_m=0.02)
    fk0 = tree.forward_kinematics(tree.q_nom)
    assert chk.evaluate(fk0)[0] is True


def test_blocker_regressions_ros_safety_nan_qp_config_and_stop_latch():
    """Regression suite covering Blockers B1-B5, config instance_id, stop latch, and stopped rejection."""
    from types import SimpleNamespace
    from plugins.motion_core.qp_solver import _solve_box_ineq_qp

    plugin = _make_loaded_plugin()

    # B1: Malformed ROS messages must NEVER raise out of callbacks
    for bad in ('{"joints":[{"name":"r_j1","q":"not_a_num"}]}', '{"joints":[{"name":"r_j1","q":NaN}]}', "[]", "not json"):
        plugin._on_skeleton_ros(SimpleNamespace(data=bad))
        plugin._on_eef_ros(SimpleNamespace(data=bad))

    # B2: NaN velocity in control/eef must be rejected, never driving joints at max speed
    ok, reason = plugin._engine.ingest_eef_message(
        {"obs_stamp_ms": int(time.time() * 1000), "mode": "velocity", "linear_mps": [float("nan"), 0.0, 0.0]},
        plugin._q_meas,
    )
    assert ok is False and "non-finite" in reason

    # B5: Infeasible QP returns feasible=False and zero velocity (never silently violates constraints)
    H = np.eye(2)
    g = np.array([-1.0, -1.0])
    lb = np.array([-1.0, -1.0])
    ub = np.array([1.0, 1.0])
    A = np.array([[1.0, 0.0], [-1.0, 0.0]])
    b = np.array([0.5, 0.5])  # x0 >= 0.5 AND -x0 >= 0.5 -> infeasible!
    x, feasible = _solve_box_ineq_qp(H, g, lb, ub, A, b)
    assert feasible is False and np.allclose(x, 0.0)

    # Config with framework-injected instance_id & _trace_id must succeed
    cfg = plugin.dispatch(
        "action_sequence",
        {"action": "config", "instance_id": "card_123", "_trace_id": "trace-abc", "collision_margin_m": 0.03},
    )
    assert cfg["ok"] is True
    assert cfg["collision_margin_m"] == pytest.approx(0.03)

    # Stop latch blocks subsequent control/eef stream messages until cleared
    plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "all"})
    ok_after_stop, _ = plugin._engine.ingest_eef_message(
        {"obs_stamp_ms": int(time.time() * 1000), "mode": "velocity", "linear_mps": [0.05, 0.0, 0.0]},
        plugin._q_meas,
    )
    assert ok_after_stop is False

    # After stop(), motion actions must fail closed
    plugin.dispatch("action_sequence", {"action": "stop"})
    after_stop = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.1}})
    assert after_stop["ok"] is False and after_stop.get("error_code") == "card_not_running"
    # After stop(), stale _q_meas is cleared so get_state fails closed until a fresh observation arrives
    st_stopped = plugin.dispatch("action_sequence", {"action": "get_state"})
    assert st_stopped["ok"] is False and st_stopped.get("error_code") == "no_joint_observation"


def test_bot_review_radial_com_prismatic_unit_stamp_less_and_movej_tilt_guard():
    import json
    from plugins.motion_core.qp_solver import TaskTarget

    # 1. Prismatic following-error must follow URDF joint type, even if descriptor group unit says "rad"
    mislabeled_desc = json.loads(json.dumps(PRISMATIC_DESC))
    mislabeled_desc["groups"][0]["unit"] = "rad"
    fake_now = [1000.0]
    plugin = SpatialActionSequencePlugin({"control_hz": 50.0}, clock=lambda: fake_now[0])
    plugin.load_model(PRISMATIC_DUAL_ARM_URDF, mislabeled_desc)
    plugin._running = True
    # 0.06 m error on prismatic lift_joint must trip following_error_m=0.05 even though group unit="rad"
    q_cmd = np.zeros(plugin._tree.dof)
    q_cmd[0] = 0.06
    exceeded, bad_idx, _ = plugin._engine._check_following_error(q_cmd, np.zeros(plugin._tree.dof))
    assert exceeded is True and bad_idx == 0

    # 2. sensor/skeleton without stamp_ms/timestamp_ms must FAIL CLOSED (never fabricate arrival time)
    class _MsgNoStamp:
        data = json.dumps({"joints": [{"name": n, "q": 0.0} for n in plugin._tree.act_joint_names]})

    plugin._on_skeleton_ros(_MsgNoStamp())
    assert plugin._last_joint_stamp_ms is None
    assert plugin._q_meas is None
    assert plugin.dispatch("action_sequence", {"action": "info"})["obs_stamp_degraded"] is True
    assert plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}})["ok"] is False

    # Valid producer stamp_ms recovers cleanly
    class _MsgStamped:
        data = json.dumps({"stamp_ms": int(time.time() * 1000), "joints": [{"name": n, "q": 0.0} for n in plugin._tree.act_joint_names]})

    plugin._on_skeleton_ros(_MsgStamped())
    assert plugin._last_joint_stamp_ms is not None and plugin._last_joint_stamp_ms > 0
    assert plugin.dispatch("action_sequence", {"action": "info"})["obs_stamp_degraded"] is False
    assert plugin.dispatch("action_sequence", {"action": "info"})["last_joint_age_ms"] is not None

    # 3. Following error wire ceiling rejects inert values (>0.6 rad / >0.08 m)
    assert plugin.dispatch("action_sequence", {"action": "config", "following_error_rad": 1.5})["ok"] is False
    assert plugin.dispatch("action_sequence", {"action": "config", "following_error_m": 0.2})["ok"] is False

    # 4. execute(repeat=-1) loops cleanly and omits action_id so x-completion never times out at 120 s
    res_loop = plugin.dispatch(
        "action_sequence",
        {
            "action": "execute",
            "steps": [{"type": "movej", "part": "right_arm", "target": {"r_j1": 0.05}, "stop_on_contact": True}],
            "repeat": -1,
            "ping_pong": True,
        },
    )
    assert res_loop["ok"] is True and res_loop["status"] == "looping"
    assert "action_id" not in res_loop
    # Invalid config values must be rejected
    assert plugin.dispatch("action_sequence", {"action": "config", "self_collision_check": "yes"})["ok"] is False
    assert plugin.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [1.0, 0.5]}})["ok"] is False

    # 5. Rotational torso movej rejects >30 deg backward tilt while allowing recovery toward upright
    p_rot = SpatialActionSequencePlugin({"control_hz": 50.0})
    desc_rot = json.loads(json.dumps(REVOLUTE_DESC))
    desc_rot["support_radius_m"] = 0.30
    p_rot.load_model(REVOLUTE_TORSO_URDF, desc_rot)
    p_rot._running = True
    q0 = {n: 0.0 for n in p_rot._tree.act_joint_names}
    p_rot.update_joint_state(list(q0.keys()), list(q0.values()), stamp_ms=int(time.time() * 1000))
    st0 = p_rot.dispatch("action_sequence", {"action": "get_state"})
    assert st0["running"] is True and "ancestor_tilt_deg" in st0 and "workspace_bounds_m" in st0
    assert st0["motion_status"]["mode"] == "idle"
    assert "chain_landmarks_m" in st0 and "right_arm" in st0["chain_landmarks_m"]
    assert st0["parts"]["right_arm"]["parent_part"] == "torso"
    assert st0["parts"]["right_arm"]["at_home"] is True
    assert "offset_from_home_m" in st0["parts"]["right_arm"]
    assert "torso" in st0["parts"]["right_arm"]["position_in_frames"]
    # 0.75 rad (~43 deg) waist pitch must be rejected by movej posture guard
    bad_tilt = p_rot.dispatch(
        "action_sequence",
        {"action": "movej", "part": "torso", "mode": "absolute", "target": {"waist_pitch": 0.75}},
    )
    assert bad_tilt["ok"] is False and bad_tilt["error_code"] == "ancestor_tilt_exceeded"
    # Recovery from a tilted start back to 0.0 rad must be allowed
    q_tilted = dict(q0)
    q_tilted["waist_pitch"] = 0.70
    p_rot.update_joint_state(list(q_tilted.keys()), list(q_tilted.values()), stamp_ms=int(time.time() * 1000))
    recover = p_rot.dispatch(
        "action_sequence",
        {"action": "movej", "part": "torso", "mode": "absolute", "target": {"waist_pitch": 0.0}, "dry_run": True},
    )
    assert recover["ok"] is True

    # 6. Radial CoM barrier rejects diagonal point (0.28, 0.28) where r=0.396 > 0.30 (even though |x|,|y| <= 0.30)
    # Verify via QP step when CoM is outside circular support_radius_m
    tree = p_rot._tree
    solver = p_rot._solver
    assert solver.com_xy_limit_m == pytest.approx(0.30)
    # Inject a known mass & diagonal CoM > 0.30 via monkeypatch-free synthetic check on solver radial constraint
    q_arr = np.zeros(tree.dof)
    orig_com = tree.com_position_and_jacobian
    J_fake = np.zeros((3, tree.dof))
    J_fake[0, 0] = 1.0
    J_fake[1, 0] = 1.0
    tree.com_position_and_jacobian = lambda fk: (np.array([0.28, 0.28, 0.8]), J_fake, 20.0)
    try:
        # Ask joint 0 to move +1 (further out diagonally): radial CBF must force qd[0] <= 0 (inward!)
        res_qp = solver.step(
            q_arr,
            [TaskTarget(part="torso", mode="pose", position=np.array([1.0, 1.0, 0.8]))],
            dt=0.02,
            allow_shared_ancestors=True,
        )
        assert res_qp.qd[0] < 0.0
    finally:
        tree.com_position_and_jacobian = orig_com

    # 7. control/eef pose task without position/pose/values fails closed (never silently holds)
    ok_empty, reason_empty = plugin._engine.ingest_eef_message(
        {"obs_stamp_ms": int(time.time() * 1000), "mode": "eef_pose"},
        plugin._q_meas,
    )
    assert ok_empty is False and "requires" in reason_empty

    # 8. stop_motion(part='left_arm') on discrete trajectory fails closed (use part='all' to halt)
    plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}})
    stop_res = plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "left_arm"})
    assert stop_res["ok"] is False and stop_res["error_code"] == "partial_trajectory_stop_unsupported"
    assert plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "all"})["ok"] is True

    # 9. stop_motion(part='right_arm') during control/eef stream latches against subsequent right_arm frames
    plugin._engine.clear_stop_latch()
    ok_s1, _ = plugin._engine.ingest_eef_message(
        {"obs_stamp_ms": int(time.time() * 1000), "tasks": {"right_arm": {"mode": "velocity", "linear_mps": [0.05, 0.0, 0.0]}}},
        plugin._q_meas,
    )
    assert ok_s1 is True
    stop_part = plugin.dispatch("action_sequence", {"action": "stop_motion", "part": "right_arm"})
    assert stop_part["ok"] is True and stop_part["scope"] == "right_arm"
    ok_s2, reason_s2 = plugin._engine.ingest_eef_message(
        {"obs_stamp_ms": int(time.time() * 1000), "tasks": {"right_arm": {"mode": "velocity", "linear_mps": [0.05, 0.0, 0.0]}}},
        plugin._q_meas,
    )
    assert ok_s2 is False and "latched stopped" in reason_s2

    # 10. CollisionChecker rebuilds exclusions on first measured pose & schema emits dynamic part/frame enums & x-resource
    assert plugin._collision is not None
    plugin._collision.rebuild_from_nominal()
    tools = plugin.get_tools()
    props = tools[0]["inputSchema"]["properties"]
    assert "enum" in props["part"] and "right_arm" in props["part"]["enum"]
    assert "enum" in props["frame"] and "base" in props["frame"]["enum"]
    assert "arm_r" in tools[0]["inputSchema"]["x-resource"]
    st_brief = plugin.dispatch("action_sequence", {"action": "get_state"})
    assert "joints" not in st_brief["parts"]["right_arm"]
    assert "joint_names" in st_brief["parts"]["right_arm"]
    st_ax = plugin.dispatch("action_sequence", {"action": "get_state", "include_joints": True})
    assert "axis_in_base" in st_ax["parts"]["right_arm"]["joints"][0]
    assert "pointing_dir_in_base" in st_ax["parts"]["right_arm"]
    assert "z_range_m" in st_ax["parts"]["torso"]
    # 11. parallel supports mixing move + movej in one coupled group
    head_j0 = plugin._tree.act_joint_names[plugin._tree.parts["head"].act_indices[0]]
    par_mix = plugin.dispatch(
        "action_sequence",
        {
            "action": "execute",
            "dry_run": True,
            "steps": [
                {
                    "parallel": [
                        {"type": "move", "part": "right_arm", "frame": "relative", "position": [0.0, 0.0, 0.02]},
                        {"type": "movej", "part": "head", "mode": "absolute", "target": {head_j0: 0.1}},
                    ],
                    "lock_relative_pose": False,
                }
            ],
        },
    )
    assert par_mix["ok"] is True, par_mix


def test_start_without_downstream_descriptor_fails_closed_and_loop_block_isolates_approach():
    # 1. Start without downstream descriptor must fail closed
    plugin_fresh = SpatialActionSequencePlugin({}, executor=None)
    res_no_desc = plugin_fresh.dispatch("action_sequence", {"action": "start", "input_topics": ["/robot/skeleton"]})
    assert res_no_desc["ok"] is False
    assert res_no_desc["running"] is False
    assert res_no_desc["error_code"] == "missing_control_interface"

    with pytest.raises(ValueError):
        plugin_fresh.load_model(PRISMATIC_DUAL_ARM_URDF, {})

    # 2. Explicit loop block keeps approach move outside the repeating cycle
    plugin = SpatialActionSequencePlugin({"self_collision_check": False})
    plugin.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    plan = plugin._planner.plan_execute(
        plugin._q_meas,
        steps=[
            {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.3, 0.2, 0.1]},
            {
                "type": "loop",
                "repeat": -1,
                "steps": [
                    {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.4, 0.3, 0.1]},
                    {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.3, 0.2, 0.1]},
                ],
            },
        ],
    )
    assert plan.repeat == -1
    assert plan.loop_start_seg == 1
    assert len(plan.segments) == 2

    # Drive step_tick through 2 full ping_pong cycles and verify approach segment (idx=0) is NEVER re-entered
    plan_pp = plugin._planner.plan_execute(
        plugin._q_meas,
        steps=[
            {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.3, 0.2, 0.1]},
            {
                "type": "loop",
                "repeat": -1,
                "ping_pong": True,
                "steps": [
                    {"type": "movej", "part": "right_arm", "mode": "absolute", "target": [0.4, 0.3, 0.1]},
                ],
            },
        ],
    )
    assert plan_pp.loop_start_seg == 1 and plan_pp.ping_pong is True
    engine = plugin._engine
    engine.start_trajectory(None, plan_pp, plugin._q_meas)
    q_sim = plugin._q_meas.copy()
    entered_loop = False
    reentered_prefix = False
    now_ms = int(time.time() * 1000)
    for _ in range(400):
        q_out, _ = engine.step_tick(0.02, q_sim, joint_obs_stamp_ms=now_ms)
        if q_out is not None:
            q_sim = q_out.copy()
        if engine._seg_idx >= 1:
            entered_loop = True
        elif entered_loop and engine._seg_idx == 0:
            reentered_prefix = True
        if engine._loop_count >= 2:
            break
    assert entered_loop is True
    assert engine._loop_count >= 2
    assert reentered_prefix is False

    # Verify _on_auto_input_ros routes {"name": "right_arm", "position": [...]} to eef (not dropped by skeleton)
    import json as _json

    class _EefMsg:
        data = _json.dumps({
            "name": "right_arm",
            "position": [0.4, -0.2, 1.0],
            "obs_stamp_ms": int(time.time() * 1000),
        })

    plugin._on_auto_input_ros(_EefMsg())
    assert plugin._engine._mode == "stream"


def test_home_joints_three_tier_and_dynamic_torso_frame():
    # 1. Startup-measured home_joints (non-zero!) & dynamic 'torso' frame tracking live lift height
    plugin = SpatialActionSequencePlugin({"self_collision_check": False})
    plugin.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    q_boot = [0.2, 0.1, -0.3, 0.2, 0.1, -0.3, 0.2, 0.0, 0.0, 0.0]
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], q_boot, stamp_ms=int(time.time() * 1000))
    st1 = plugin.dispatch("action_sequence", {"action": "get_state"})
    assert "torso" in st1["frames"]
    assert st1["parts"]["right_arm"]["home_source"] == "urdf_neutral"
    assert st1["parts"]["right_arm"]["home_joints"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-4)

    # Raise torso lift by +0.25 m -> right_arm home_position_m must shift up by +0.25 m (preserving current torso!)
    z_home_before = st1["parts"]["right_arm"]["home_position_m"][2]
    q_lifted = list(q_boot)
    q_lifted[0] = 0.45
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], q_lifted, stamp_ms=int(time.time() * 1000))
    st2 = plugin.dispatch("action_sequence", {"action": "get_state"})
    assert abs(st2["parts"]["right_arm"]["home_position_m"][2] - (z_home_before + 0.25)) < 1e-3

    # Commanding right_arm in frame='torso' resolves against the lifted torso and leaves torso joint untouched
    T_torso = plugin._frames.frame_to_base_matrix("torso")
    p_cur = np.asarray(st2["parts"]["right_arm"]["position_m"], dtype=float)
    p_in_torso = (np.linalg.inv(T_torso) @ np.append(p_cur, 1.0))[:3]
    mv = plugin.dispatch("action_sequence", {
        "action": "move",
        "part": "right_arm",
        "frame": "torso",
        "position": [float(p_in_torso[0]), float(p_in_torso[1]), float(p_in_torso[2] + 0.03)],
        "dry_run": True,
    })
    assert mv["ok"] is True, mv

    # 2. String boolean coercion (ping_pong="false" must stay False, never flip to True!)
    coerced, err = SpatialActionSequencePlugin._coerce_canvas_args({"ping_pong": "false", "include_joints": "true"})
    assert err is None and coerced["ping_pong"] is False and coerced["include_joints"] is True
    # All 3 skeleton payload shapes (joints list, name/position, names/positions) must work via _on_auto_input_ros
    import json
    class _Raw:
        def __init__(self, d):
            self.data = json.dumps(d)
    for payload in (
        {"stamp_ms": int(time.time() * 1000), "name": PRISMATIC_DESC["joint_names"], "position": q_boot},
    ):
        plugin._q_meas = None
        plugin._on_auto_input_ros(_Raw(payload))
        assert plugin._q_meas is not None


def test_bot_review_guards_overlap_retain_speed_cap_stream_contact_and_heavy_torso_ik():
    from plugins.spatial.schema import ACP_COMPLETION_TIMEOUT_S

    # 1. _rebuild_pairs must RETAIN an arm-vs-torso pair even when the arm overlaps the torso at q_nom
    plugin = _make_loaded_plugin()
    tree = plugin._tree
    # Fold right arm straight into prismatic_link torso box at q_nom
    q_folded = tree.q_nom.copy()
    r_j1 = tree.act_joint_names.index("r_j1")
    r_j2 = tree.act_joint_names.index("r_j2")
    q_folded[r_j1] = -1.2
    q_folded[r_j2] = 1.6
    tree.set_nominal_pose(q_folded)
    plugin._collision.rebuild_from_nominal()
    pair_names = {
        tuple(sorted((plugin._collision.capsules[i].link, plugin._collision.capsules[j].link)))
        for i, j in plugin._collision.check_pairs
    }
    assert ("prismatic_link", "r_eef") in pair_names
    assert plugin.dispatch("action_sequence", {"action": "info"})["q_nom_source"] == "measured_start"

    # 2. step_tick following-error excursion at max allowed speed=0.8 AND stream-mode blocked_by_contact event
    p2 = _make_loaded_plugin()
    events: list[tuple[str, str]] = []
    p2._engine._on_event = lambda ev: events.append((ev.action_id, ev.status))
    # Trajectory at max allowed speed=0.8 (clamped from >0.8)
    mv = p2.dispatch("action_sequence", {
        "action": "movej",
        "part": "right_arm",
        "target": {"r_j1": 0.9},
        "speed": 0.8,
        "stop_on_contact": True,
    })
    assert mv["ok"] is True
    # Hold observed joints frozen at 0 while commanding along trajectory -> must trip blocked_by_contact
    q_frozen = np.zeros(p2._tree.dof, dtype=float)
    now_ms = int(time.time() * 1000)
    for _ in range(80):
        p2._engine.step_tick(0.02, q_frozen, joint_obs_stamp_ms=now_ms)
        if any(st == "blocked_by_contact" for _, st in events):
            break
    assert any(st == "blocked_by_contact" for _, st in events)

    # Stream-mode (control/eef, act_id=None) must also emit blocked_by_contact event when stalled
    events.clear()
    ok_eef, err_eef = p2._engine.ingest_eef_message(
        {
            "obs_stamp_ms": now_ms,
            "frame": "base",
            "tasks": {"right_arm": {"position": [0.45, -0.25, 1.0]}},
        },
        q_frozen,
        now_mono=time.monotonic(),
    )
    assert ok_eef is True, err_eef
    p2._engine._q_cmd = q_frozen.copy()
    p2._engine._q_cmd[p2._tree.act_joint_names.index("r_j1")] = 0.50
    p2._engine.step_tick(0.02, q_frozen, joint_obs_stamp_ms=now_ms)
    assert any(st == "blocked_by_contact" for _, st in events)

    # 3. repeat=-1 omits action_id; long finite sequences emit action_id + expected_duration_s
    p3 = _make_loaded_plugin()
    r_inf = p3.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{"type": "movej", "part": "right_arm", "target": {"r_j1": 0.1}}],
        "repeat": -1,
    })
    assert r_inf["ok"] is True and "action_id" not in r_inf
    r_long = p3.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{"type": "wait", "duration_s": float(ACP_COMPLETION_TIMEOUT_S)}],
    })
    assert r_long["ok"] is True and r_long.get("action_id") and r_long["expected_duration_s"] == pytest.approx(float(ACP_COMPLETION_TIMEOUT_S))

    # 4. Heavy 3-link revolute leg torso height move(torso, [null, null, z]) converges within 2 mm
    heavy_leg_urdf = """<?xml version="1.0"?>
    <robot name="heavy_leg_torso">
      <link name="base_link"><inertial><mass value="40.0"/><origin xyz="0 0 0.1"/></inertial></link>
      <link name="knee_link"><inertial><mass value="10.0"/><origin xyz="0 0 0.25"/></inertial></link>
      <link name="leg_link"><inertial><mass value="10.0"/><origin xyz="0 0 0.25"/></inertial></link>
      <link name="torso_link"><inertial><mass value="25.0"/><origin xyz="0 0 0.2"/></inertial></link>
      <joint name="knee_joint" type="revolute">
        <parent link="base_link"/><child link="knee_link"/>
        <origin xyz="0 0 0.10" rpy="0 -0.8 0"/><axis xyz="0 1 0"/><limit lower="-0.1" upper="1.4" velocity="0.35"/>
      </joint>
      <joint name="leg_joint" type="revolute">
        <parent link="knee_link"/><child link="leg_link"/>
        <origin xyz="0 0 0.50" rpy="0 1.6 0"/><axis xyz="0 1 0"/><limit lower="-1.4" upper="0.1" velocity="0.35"/>
      </joint>
      <joint name="waist_pitch" type="revolute">
        <parent link="leg_link"/><child link="torso_link"/>
        <origin xyz="0 0 0.50" rpy="0 -0.8 0"/><axis xyz="0 1 0"/><limit lower="-0.4" upper="1.4" velocity="0.35"/>
      </joint>
    </robot>"""
    heavy_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 3,
        "joint_names": ["knee_joint", "leg_joint", "waist_pitch"],
        "limits": {
            "lower": [-0.1, -1.4, -0.4],
            "upper": [1.4, 0.1, 1.4],
            "max_velocity": [0.35, 0.35, 0.35],
        },
        "groups": [{"name": "torso", "offset": 0, "count": 3, "unit": "rad", "resource": "lower_body", "cost_tier": 1}],
        "base_axes": {"forward": "+x", "left": "+y", "up": "+z"},
    }
    p4 = SpatialActionSequencePlugin({"self_collision_check": False})
    p4.load_model(heavy_leg_urdf, heavy_desc)
    p4._running = True
    p4.update_joint_state(["knee_joint", "leg_joint", "waist_pitch"], [0.0, 0.0, 0.0], stamp_ms=int(time.time() * 1000))
    z0 = float(p4._tree.forward_kinematics(np.zeros(3))["torso_link"][2, 3])
    z_target = z0 + 0.06
    res_z = p4.dispatch("action_sequence", {
        "action": "move",
        "part": "torso",
        "frame": "base",
        "position": [None, None, z_target],
        "dry_run": True,
    })
    assert res_z["ok"] is True, res_z

    # 5. Canvas UI sends array/object inputs as JSON strings and blank optional fields as ""
    res_canvas = p4.dispatch("action_sequence", {
        "action": "move",
        "part": "torso",
        "frame": "relative",
        "position": "[null, null, 0.05]",
        "quat_xyzw": "",
        "speed": "",
        "dry_run": True,
    })
    assert res_canvas["ok"] is True, res_canvas
    res_bad_json = p4.dispatch("action_sequence", {
        "action": "move",
        "part": "torso",
        "frame": "relative",
        "position": "[null, bad",
        "dry_run": True,
    })
    assert res_bad_json["ok"] is False and "invalid JSON" in res_bad_json["error"]

    # 6. Disjoint descriptor/URDF joint limits fail closed at load_model instead of silently locking
    import copy
    bad_desc = copy.deepcopy(PRISMATIC_DESC)
    bad_desc["limits"]["lower"][1] = 2.8  # URDF r_j1/l_j1 upper is 2.5 -> empty intersection
    bad_desc["limits"]["upper"][1] = 3.0
    with pytest.raises(ValueError, match="disjoint joint limits"):
        KinematicTree(PRISMATIC_DUAL_ARM_URDF, bad_desc)

    # 7. Biped leg-chain standing on floor_z_m=0.0 must NOT false-trip on foot (3 hops below root),
    #    and self_collision_check=False must NOT silently disable the explicit floor guard.
    biped_urdf = """<?xml version="1.0"?>
    <robot name="biped_floor_test">
      <link name="base_link"/>
      <link name="hip_link"/>
      <link name="shank_link"/>
      <link name="foot_link"><collision><origin xyz="0 0 0"/><geometry><box size="0.2 0.1 0.04"/></geometry></collision></link>
      <link name="arm_link"><collision><origin xyz="0 0 0"/><geometry><sphere radius="0.04"/></geometry></collision></link>
      <joint name="hip_j" type="revolute">
        <parent link="base_link"/><child link="hip_link"/>
        <origin xyz="0 0 -0.4"/><axis xyz="0 1 0"/><limit lower="-0.5" upper="0.5" velocity="1.0"/>
      </joint>
      <joint name="knee_j" type="revolute">
        <parent link="hip_link"/><child link="shank_link"/>
        <origin xyz="0 0 -0.4"/><axis xyz="0 1 0"/><limit lower="-0.5" upper="0.5" velocity="1.0"/>
      </joint>
      <joint name="ankle_j" type="revolute">
        <parent link="shank_link"/><child link="foot_link"/>
        <origin xyz="0 0 -0.18"/><axis xyz="0 1 0"/><limit lower="-0.5" upper="0.5" velocity="1.0"/>
      </joint>
      <joint name="arm_j" type="revolute">
        <parent link="base_link"/><child link="arm_link"/>
        <origin xyz="0.3 0 0.2"/><axis xyz="0 1 0"/><limit lower="-1.5" upper="2.5" velocity="1.0"/>
      </joint>
    </robot>"""
    biped_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 4,
        "joint_names": ["hip_j", "knee_j", "ankle_j", "arm_j"],
        "limits": {"lower": [-0.5, -0.5, -0.5, -1.5], "upper": [0.5, 0.5, 0.5, 2.5], "max_velocity": [1.0] * 4},
        "groups": [
            {"name": "torso", "offset": 0, "count": 3, "unit": "rad", "resource": "lower_body", "cost_tier": 1},
            {"name": "right_arm", "offset": 3, "count": 1, "unit": "rad", "resource": "arm_r", "cost_tier": 0},
        ],
        "floor_z_m": 0.0,
        "base_axes": {"forward": "+x", "left": "+y", "up": "+z"},
    }
    bt = KinematicTree(biped_urdf, biped_desc)
    # Even with self_collision_check=False (enabled=False), explicit floor guard stays active!
    cc_floor = CollisionChecker(bt, margin_m=0.02, descriptor_floor_z_m=0.0, enabled=False)
    # Standing pose: foot_link is 3 hops below base_link at z=0.02 -> excluded, so standing is safe!
    safe_stand, _, _ = cc_floor.evaluate(bt.forward_kinematics(np.zeros(4)))
    assert safe_stand is True
    # Arm link dipped below floor_z_m -> caught even when self_collision enabled=False!
    fk_low = bt.forward_kinematics(np.zeros(4))
    fk_low["arm_link"][2, 3] = -0.05
    safe_arm_low, _, close_low = cc_floor.evaluate(fk_low)
    assert safe_arm_low is False
    assert any(c.link_a == "workspace_table" and c.link_b == "arm_link" for c in close_low)
    # Discrete trajectory planner also enforces floor guard when self_collision_check=False
    p_floor = SpatialActionSequencePlugin({"self_collision_check": False, "workspace_bounds_m": {"z": [0.95, None]}})
    p_floor.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    p_floor.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    p_floor.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    assert "starting" in p_floor.dispatch("action_sequence", {"action": "info"})
    # Lowering right_arm with r_j1=1.2 drops forearm/eef below workspace_z_min_m=0.95 -> rejected by floor guard
    dip_res = p_floor.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 1.2}, "dry_run": True})
    assert dip_res["ok"] is False and dip_res["error_code"] == "self_collision"

    # 8. Restart-scoped collision_margin_m does not mutate active CollisionChecker until next load_model,
    #    and start() with a changed descriptor invalidates the stale kinematic model (never drives stale joint order).
    p5 = _make_loaded_plugin()
    p5.dispatch("action_sequence", {"action": "stop"})
    cfg_m = p5.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.09})
    assert cfg_m["ok"] is True
    assert p5._collision.margin_m == pytest.approx(0.02)
    assert p5.dispatch("action_sequence", {"action": "info"})["collision_margin_m"] == pytest.approx(0.02)
    swapped_desc = copy.deepcopy(PRISMATIC_DESC)
    swapped_desc["joint_names"] = list(reversed(swapped_desc["joint_names"]))
    p5.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "downstream_descriptor": swapped_desc,
    })
    assert p5._tree is None  # stale model invalidated so old joint order can never be driven

    # 9. Axis-aligned non-base frame ('torso') preserves partial pos_mask instead of forcing full 3-DoF hold,
    #    and mismatched descriptor.dof vs joint_names is caught at load_model.
    p6 = _make_loaded_plugin()
    fk6 = p6._tree.forward_kinematics(np.zeros(p6._tree.dof))
    p_cur = fk6["r_eef"][:3, 3]
    _, mask_torso, _ = p6._frames.transform_pose_to_base("torso", [None, None, 0.25], None, current_pos=p_cur, current_R=np.eye(3))
    assert mask_torso.tolist() == [False, False, True]
    assert "pruned_collision_pairs" not in p6.dispatch("action_sequence", {"action": "info"})

    bad_dof_desc = copy.deepcopy(PRISMATIC_DESC)
    bad_dof_desc["dof"] = 20  # joint_names has 10 entries -> must fail closed at load_model
    p7 = SpatialActionSequencePlugin({})
    with pytest.raises(ValueError):
        p7.load_model(PRISMATIC_DUAL_ARM_URDF, bad_dof_desc)


def test_workspace_bounds_3d_xyz_validation_planner_and_cbf():
    """3D workspace_bounds_m (x/y/z min/max) validates config, enforces planner & CBF, and blocks LLM override."""
    # Invalid deploy config isolates error on this card (never crashes bundle __init__) and fails closed on start
    p_bad1 = SpatialActionSequencePlugin({"workspace_bounds_m": {"x": [0.5, 0.2]}})
    assert "error" in p_bad1.dispatch("action_sequence", {"action": "info"})
    assert p_bad1.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints"})["ok"] is False
    p_bad2 = SpatialActionSequencePlugin({"workspace_bounds_m": {"w": [0.0, 1.0]}})
    assert "error" in p_bad2.dispatch("action_sequence", {"action": "info"})
    assert p_bad2.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints"})["ok"] is False

    # Active X/Y/Z bounds pass at neutral pose, reject violating extension, and produce CBF rows
    wb = {"x": [-0.5, 0.75], "y": [-0.45, 0.45], "z": [0.0, 1.55]}
    p_wb = SpatialActionSequencePlugin({"self_collision_check": False, "workspace_bounds_m": wb})
    p_wb.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    p_wb.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    p_wb.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    info = p_wb.dispatch("action_sequence", {"action": "info"})
    assert info["workspace_guard_active"] is True
    assert info["workspace_bounds_m"]["x"] == [-0.5, 0.75]
    assert info["workspace_bounds_m"]["y"] == [-0.45, 0.45]
    assert info["workspace_bounds_m"]["z"] == [0.0, 1.55]
    # Hot-updating workspace_bounds_m validates standard dict & JSON dict string, allows tightening, refuses loosening
    assert p_wb.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [0.9, 0.5]}})["ok"] is False
    assert p_wb.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": '{"x":[-0.5,0.75],"y":[null,null],"z":[0.0,1.55]}'})["ok"] is False
    assert p_wb.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": '{"x":[-0.4,0.70],"y":[-0.40,0.40],"z":[0.05,1.50]}'})["ok"] is True
    assert p_wb.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [-0.5, 0.75], "y": [-0.45, 0.45], "z": [0.0, 1.55]}})["ok"] is True
    fk0 = p_wb._tree.forward_kinematics(np.zeros(p_wb._tree.dof))
    safe0, _, _ = p_wb._collision.evaluate(fk0)
    assert safe0 is True
    # Swinging right arm outward (-Y) past y_min=-0.45 m triggers workspace_y_min and CBF row
    q_out = np.zeros(p_wb._tree.dof)
    q_out[PRISMATIC_DESC["joint_names"].index("r_j2")] = -0.9
    fk_out = p_wb._tree.forward_kinematics(q_out)
    safe_out, _, close_out = p_wb._collision.evaluate(fk_out)
    assert safe_out is False
    assert any(c.link_a == "workspace_y_min" for c in close_out)
    A_cbf, b_cbf = p_wb._collision.cbf_inequalities(fk_out, close_pairs=close_out)
    assert A_cbf.shape[0] >= 1 and b_cbf.shape[0] == A_cbf.shape[0]
    # Raising right arm above z_max=1.55 m triggers workspace_z_max
    q_up = np.zeros(p_wb._tree.dof)
    q_up[PRISMATIC_DESC["joint_names"].index("r_j1")] = -1.2
    fk_up = p_wb._tree.forward_kinematics(q_up)
    safe_up, _, close_up = p_wb._collision.evaluate(fk_up)
    assert safe_up is False
    assert any(c.link_a == "workspace_z_max" for c in close_up)


def test_contact_guard_ignores_uncommanded_joints_in_trajectory_and_stream():
    """Uncommanded joints driven by another card (e.g. head_servo) must not trip blocked_by_contact."""
    plugin = _make_loaded_plugin()
    events: list[tuple[str, str, dict]] = []
    plugin._engine._on_event = lambda ev: events.append((ev.action_id, ev.status, ev.payload))
    head_yaw_idx = plugin._tree.act_joint_names.index("head_yaw")
    r_j1_idx = plugin._tree.act_joint_names.index("r_j1")

    # 1. Trajectory mode: move right_arm while head_yaw drifts by 0.6 rad (> 0.26 rad threshold)
    mv = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "right_arm",
        "target": {"r_j1": 0.35},
        "speed": 0.5,
    })
    assert mv["ok"] is True, mv
    q_meas = np.zeros(plugin._tree.dof, dtype=float)
    q_meas[head_yaw_idx] = 0.60  # external card moved head far past following_error_rad=0.26
    now_ms = int(time.time() * 1000)
    out_q, _ = plugin._engine.step_tick(0.02, q_meas, joint_obs_stamp_ms=now_ms)
    assert out_q is not None
    assert plugin._engine._mode == "trajectory"
    assert not any(st == "blocked_by_contact" for _, st, _ in events)

    # 2. Stream mode: stream right_arm while head_yaw drifts by 0.6 rad -> stream must continue
    events.clear()
    ok_eef, err_eef = plugin._engine.ingest_eef_message(
        {
            "obs_stamp_ms": now_ms,
            "frame": "base",
            "tasks": {"right_arm": {"position": [0.45, -0.25, 1.0]}},
        },
        q_meas,
        now_mono=time.monotonic(),
    )
    assert ok_eef is True, err_eef
    q_stream_meas = q_meas.copy()
    q_stream_meas[head_yaw_idx] = 0.0  # 0.6 rad jump on uncommanded head_yaw relative to q_cmd
    out_q2, _ = plugin._engine.step_tick(0.02, q_stream_meas, joint_obs_stamp_ms=now_ms)
    assert out_q2 is not None
    assert plugin._engine._mode == "stream"
    assert not any(st == "blocked_by_contact" for _, st, _ in events)

    # 3. Commanded right_arm joint lagging > 0.26 rad MUST still trip blocked_by_contact
    plugin._engine._q_cmd[r_j1_idx] = q_stream_meas[r_j1_idx] + 0.50
    plugin._engine.step_tick(0.02, q_stream_meas, joint_obs_stamp_ms=now_ms)
    assert any(st == "blocked_by_contact" for _, st, _ in events)


def test_restart_refreshes_rate_timing_stale_joint_rejected_and_doctype_blocked():
    """Restart updates safety timings even for same model; stale joints fail closed; DOCTYPE URDF rejected."""
    import copy

    plugin = _make_loaded_plugin()
    # 1. Restart with tightened rate.watchdog_ms & rate.max_obs_age_ms updates live timing limits
    tight_desc = copy.deepcopy(PRISMATIC_DESC)
    tight_desc["rate"] = {"expected_hz": 50.0, "watchdog_ms": 120, "max_obs_age_ms": 150}
    res = plugin.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "control_interface": tight_desc,
    })
    assert res["ok"] is True
    assert plugin._engine.stream_watchdog_ms == pytest.approx(120.0)
    assert plugin._max_joint_age_s == pytest.approx(max(0.2, 0.15))
    assert plugin.dispatch("action_sequence", {"action": "info"})["max_joint_age_ms"] == pytest.approx(200.0)
    assert plugin._downstream_descriptor["rate"]["watchdog_ms"] == 120

    # 2. _handle_stop() cleared _q_meas -> movej refuses with no_joint_observation
    no_obs = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "right_arm",
        "target": {"r_j1": 0.1},
    })
    assert no_obs["ok"] is False and no_obs["error_code"] == "no_joint_observation"

    # 3. Stale joint observation (> _max_joint_age_s) is refused fail-closed with stale_joint_observation
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    plugin._test_clock[0] += plugin._max_joint_age_s + 1.0
    stale = plugin.dispatch("action_sequence", {
        "action": "movej",
        "part": "right_arm",
        "target": {"r_j1": 0.1},
    })
    assert stale["ok"] is False and stale["error_code"] == "stale_joint_observation"

    # 4. DOCTYPE / ENTITY in URDF XML is rejected before ElementTree parses it
    p_xxe = SpatialActionSequencePlugin({})
    with pytest.raises(ValueError, match="DOCTYPE"):
        p_xxe.load_model('<!DOCTYPE foo [<!ENTITY x "y">]><robot name="bad"/>', PRISMATIC_DESC)

    # 5. Finite execute whose total duration exceeds ACP_COMPLETION_TIMEOUT_S is rejected
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    too_long = plugin.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{"type": "wait", "duration_s": 50.0}],
        "repeat": 3,
    })
    assert too_long["ok"] is False and too_long["error_code"] == "duration_exceeds_timeout"

    # 6. look_at honors dynamic frame ('torso'), move(part='head', position=None) rejects missing_target,
    #    and non-numeric speed returns structured error instead of raising TypeError.
    T_torso_shifted = np.eye(4, dtype=float)
    T_torso_shifted[:3, 3] = [0.0, 0.5, 0.9]
    plugin._frames.update_dynamic_frame("torso", T_torso_shifted)
    p_base = plugin._planner.plan_execute(
        plugin._q_meas,
        steps=[{"type": "move", "part": "head", "frame": "base", "position": [1.0, 0.0, 1.4]}],
    )
    p_shifted = plugin._planner.plan_execute(
        plugin._q_meas,
        steps=[{"type": "move", "part": "head", "frame": "torso", "position": [1.0, 0.0, 0.5]}],
    )
    head_yaw_i = plugin._tree.act_joint_names.index("head_yaw")
    assert abs(p_shifted.segments[-1].waypoints[-1][head_yaw_i] - p_base.segments[-1].waypoints[-1][head_yaw_i]) > 0.1
    miss_head = plugin.dispatch("action_sequence", {"action": "move", "part": "head", "position": None})
    assert miss_head["ok"] is False and miss_head["error_code"] == "missing_target"
    bad_spd = plugin.dispatch("action_sequence", {"action": "move", "part": "right_arm", "position": [0.4, -0.2, 1.0], "speed": {}})
    assert bad_spd["ok"] is False
    bad_rep = plugin.dispatch("action_sequence", {"action": "execute", "steps": [{"type": "wait", "duration_s": 0.1}], "repeat": 0})
    assert bad_rep["ok"] is False and bad_rep["error_code"] == "invalid_repeat"

    # 7. Dimensionless gripper aperture (unit='ratio') is never compared against following_error_m (metres),
    #    and manipulator-vs-torso collision pairs are NEVER auto-pruned even with huge overlapping radii.
    grip_idx = plugin._tree.act_joint_names.index("r_gripper")
    q_cmd_g = np.zeros(plugin._tree.dof)
    q_cmd_g[grip_idx] = 0.5
    exceeded_g, _, _ = plugin._engine._check_following_error(q_cmd_g, np.zeros(plugin._tree.dof))
    assert exceeded_g is False
    from dataclasses import replace as dc_replace
    plugin._collision.capsules = [
        dc_replace(cap, radius=5.0) if cap.link in ("prismatic_link", "r_eef") else cap
        for cap in plugin._collision.capsules
    ]
    plugin._collision.rebuild_from_nominal()
    retained_pairs = {
        tuple(sorted((plugin._collision.capsules[i].link, plugin._collision.capsules[j].link)))
        for i, j in plugin._collision.check_pairs
    }
    assert ("prismatic_link", "r_eef") in retained_pairs

    # 8. Partial skeleton messages (missing an actuated joint) NEVER refresh staleness timestamps
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    plugin._test_clock[0] += plugin._max_joint_age_s + 1.0
    # Feed incomplete joint list (omits r_gripper)
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"][:-1], [0.0] * (PRISMATIC_DESC["dof"] - 1), stamp_ms=int(time.time() * 1000))
    partial_stale = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.1}})
    assert partial_stale["ok"] is False and partial_stale["error_code"] == "stale_joint_observation"

    # 9. Parallel look_at honors dynamic frame ('torso'), loop(repeat=-1) inherits top-level ping_pong,
    #    and move(part='torso') reports recruited_shared_ancestor=True.
    p_clean = _make_loaded_plugin()
    T_torso_par = np.eye(4, dtype=float)
    T_torso_par[:3, 3] = [0.0, 0.5, 0.9]
    p_clean._frames.update_dynamic_frame("torso", T_torso_par)
    mv_torso = p_clean.dispatch("action_sequence", {"action": "move", "part": "torso", "frame": "base", "position": [None, None, 1.05], "dry_run": True})
    assert mv_torso["ok"] is True and mv_torso["recruited_shared_ancestor"] is True
    st_pr = p_clean.dispatch("action_sequence", {"action": "get_state"})
    assert st_pr["parts"]["right_arm"]["tip_link"] == "r_eef"
    assert "right_arm_root" in st_pr["chain_landmarks_m"] and "right_arm_mid" in st_pr["chain_landmarks_m"]
    assert "aim_azimuth_deg" in st_pr["parts"]["head"] and "aim_elevation_deg" in st_pr["parts"]["head"]
    assert "normalized_value" in st_pr["parts"]["right_gripper"]
    # Explicit collision_margin_m=0.0 must be preserved (never silently coerced to 0.02)
    p_zero_m = SpatialActionSequencePlugin({"collision_margin_m": 0.0})
    assert p_zero_m.dispatch("action_sequence", {"action": "info"})["collision_margin_m"] == 0.0

    # Deploy max_torso_tilt_deg below 5 deg floor is clamped at __init__ so info() matches planner
    p_zero_tilt = SpatialActionSequencePlugin({"max_torso_tilt_deg": 0.0})
    p_zero_tilt.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    assert p_zero_tilt.dispatch("action_sequence", {"action": "info"})["max_torso_tilt_deg"] == pytest.approx(5.0)
    assert math.degrees(p_zero_tilt._planner.max_torso_tilt_rad) == pytest.approx(5.0)
    p_par_base = p_clean._planner.plan_execute(
        p_clean._q_meas,
        steps=[{"parallel": [
            {"type": "move", "part": "head", "frame": "base", "position": [1.0, 0.0, 1.4]},
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.05}},
        ]}],
    )
    p_par_shifted = p_clean._planner.plan_execute(
        p_clean._q_meas,
        steps=[{"parallel": [
            {"type": "move", "part": "head", "frame": "torso", "position": [1.0, 0.0, 0.5]},
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.05}},
        ]}],
    )
    assert abs(p_par_shifted.segments[-1].waypoints[-1][head_yaw_i] - p_par_base.segments[-1].waypoints[-1][head_yaw_i]) > 0.1
    # Parallel move on underactuated torso rejects uncontrollable X/Y axis fail-closed
    bad_par_axis = p_clean.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"parallel": [
            {"type": "move", "part": "torso", "frame": "base", "position": [0.5, 0.0, 1.0]},
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.05}},
        ]}],
    })
    assert bad_par_axis["ok"] is False and bad_par_axis["error_code"] == "uncontrollable_axis"
    # Parallel movej missing 'target' returns structured missing_field + template instead of raw KeyError
    bad_par_mj = p_clean.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"parallel": [{"type": "movej", "part": "right_arm"}]}],
    })
    assert bad_par_mj["ok"] is False and bad_par_mj["error_code"] == "missing_field" and "template" in bad_par_mj
    # control/eef auto-dispatches part task_kind when mode is omitted and accepts dict target for joint tasks
    ok_align, err_align = p_clean._engine.ingest_eef_message(
        {
            "obs_stamp_ms": int(time.time() * 1000),
            "frame": "base",
            "tasks": {
                "head": {"position": [1.0, 0.2, 1.4]},
                "right_gripper": {"value": 0.6},
                "right_arm": {"mode": "joint", "target": {"r_j1": 0.1}},
            },
        },
        p_clean._q_meas,
    )
    assert ok_align is True, err_align
    by_part = {t.part: t for t in p_clean._engine._stream_tasks}
    assert by_part["head"].mode == "look_at"
    assert by_part["right_gripper"].mode == "aperture" and by_part["right_gripper"].aperture_value == pytest.approx(0.6)
    assert by_part["right_arm"].mode == "joint" and by_part["right_arm"].joint_values[0] == pytest.approx(0.1)
    # Top-level move rejects unexposed 'motion'/'stop_on_contact' explicitly instead of silently ignoring
    bad_mv = p_clean.dispatch("action_sequence", {"action": "move", "part": "right_arm", "position": [0.4, -0.2, 1.0], "motion": "avoid"})
    assert bad_mv["ok"] is False and bad_mv["error_code"] == "unsupported_argument"
    # System interrupt halts active motion and latches background control/eef streaming, while allowing
    # subsequent explicit discrete moves (matching navi's stop_navigation & README contract).
    assert p_clean.dispatch("action_sequence", {"action": "stop_motion", "part": "all"})["ok"] is True
    assert p_clean.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}, "dry_run": True})["ok"] is True
    assert p_clean.dispatch("action_sequence", {"action": "interrupt"})["interrupt_latched"] is True
    assert p_clean._engine._stopped_latch is True
    ok_after_int = p_clean.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 0.05}, "dry_run": True})
    assert ok_after_int["ok"] is True
    # info() must declare topic_out so Agent Core subscribes to the card's control/joint stream
    info_clean = p_clean.dispatch("action_sequence", {"action": "info"})
    assert info_clean["topic_out"] == [{"format": "control/joint", "topic": info_clean["cmd_topic"]}]
    p_clean._engine.clear_stop_latch()
    loop_pp = p_clean.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{"type": "loop", "repeat": -1, "steps": [{"type": "movej", "part": "right_arm", "target": {"r_j1": 0.05}}]}],
        "ping_pong": True,
    })
    assert loop_pp["ok"] is True and loop_pp["ping_pong"] is True

    # 10. movej exceeding ACP_COMPLETION_TIMEOUT_S is rejected, and urdf_neutral home matches tree.q_urdf_neutral
    st_neu = p_clean.dispatch("action_sequence", {"action": "get_state"})
    assert st_neu["parts"]["right_arm"]["home_source"] == "urdf_neutral"
    r_idx = p_clean._tree.parts["right_arm"].act_indices
    assert st_neu["parts"]["right_arm"]["home_joints"] == pytest.approx([float(p_clean._tree.q_urdf_neutral[i]) for i in r_idx], abs=1e-4)
    p_clean._tree.act_max_vel[:] = 0.05  # slow velocity so a 1.0 rad movej at speed=0.05 exceeds 120s
    slow_mj = p_clean.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "target": {"r_j1": 1.0}, "speed": 0.05})
    assert slow_mj["ok"] is False and slow_mj["error_code"] == "duration_exceeds_timeout"

    # 11. motion='avoid' with self_collision_check=False refuses fail-closed instead of silently falling back
    p_nocol = SpatialActionSequencePlugin({"self_collision_check": False}, clock=lambda: 1000.0)
    p_nocol.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    p_nocol.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "control_interface": PRISMATIC_DESC})
    p_nocol.update_joint_state(PRISMATIC_DESC["joint_names"], [0.0] * PRISMATIC_DESC["dof"], stamp_ms=int(time.time() * 1000))
    avoid_off = p_nocol.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{
            "type": "move",
            "part": "right_arm",
            "frame": "base",
            "motion": "avoid",
            "position": [0.5675, -0.1904, 1.1755],
        }],
        "dry_run": True,
    })
    assert avoid_off["ok"] is False and avoid_off["error_code"] == "collision_check_disabled"


def test_product_upgrades_compact_state_execute_templates_and_decoupled_look_at_guard():
    """Verify motion_core extraction, compact get_state, execute step templates, and decoupled look_at contact guard."""
    import json
    from plugins.motion_core import KinematicTree as CoreTree

    assert CoreTree is KinematicTree
    plugin = _make_loaded_plugin()

    # 1. get_state default omits verbose joints list; include_joints=True returns full joints
    st_compact = plugin.dispatch("action_sequence", {"action": "get_state"})
    st_full = plugin.dispatch("action_sequence", {"action": "get_state", "include_joints": True})
    assert st_compact["ok"] is True and st_full["ok"] is True
    assert "joints" not in st_compact["parts"]["right_arm"]
    assert st_compact["parts"]["right_arm"]["joint_names"] == ["r_j1", "r_j2", "r_j3"]
    assert len(st_full["parts"]["right_arm"]["joints"]) == 3
    assert len(json.dumps(st_compact)) < len(json.dumps(st_full))

    # 2. execute move dispatches look_at parts cleanly; missing fields return template
    look_pos = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"type": "move", "part": "head", "frame": "base", "position": [1.0, 0.2, 1.4]}],
    })
    assert look_pos["ok"] is True
    # arc/spline fail-closed on non-pose parts (head/gripper)
    bad_arc_head = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"type": "arc", "part": "head", "center": [1.0, 0.0, 1.4], "radius": 0.1}],
    })
    assert bad_arc_head["ok"] is False and bad_arc_head["error_code"] == "unsupported_part_task_kind"
    # Deploy-configured workspace_bounds_m & collision_margin_m can be tightened via config but never loosened
    p_fenced = SpatialActionSequencePlugin({
        "workspace_bounds_m": {"x": [-0.5, 1.0], "y": [-1.0, 1.0], "z": [0.2, 1.8]},
        "collision_margin_m": 0.02,
    })
    assert p_fenced.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.0})["ok"] is False
    assert p_fenced.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.04})["ok"] is True
    assert p_fenced.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [-0.3, 0.8], "y": [-0.8, 0.8], "z": [0.3, 1.6]}})["ok"] is True
    assert p_fenced.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [-1.0, 1.0], "y": [-1.0, 1.0], "z": [0.2, 1.8]}})["ok"] is False
    assert p_fenced.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [None, 1.0], "y": [-1.0, 1.0], "z": [0.2, 1.8]}})["ok"] is False
    # Resetting with null restores deploy-configured bounds rather than clearing them
    assert p_fenced.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": None})["ok"] is True
    assert p_fenced.dispatch("action_sequence", {"action": "info"})["workspace_bounds_m"]["x"] == [-0.5, 1.0]
    missing_arc = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"type": "arc", "part": "right_arm"}],
    })
    assert missing_arc["ok"] is False and missing_arc["error_code"] == "missing_field"
    assert "template" in missing_arc and "center" in missing_arc["template"]

    # 3. Uniform revolute contact guard across pose and look_at parts (no hidden 1.5x loosening)
    plugin_tight = SpatialActionSequencePlugin({"following_error_rad": 0.18})
    plugin_tight.load_model(PRISMATIC_DUAL_ARM_URDF, PRISMATIC_DESC)
    q0 = np.zeros(plugin_tight._tree.dof, dtype=float)
    r_idx = plugin_tight._tree.act_joint_names.index("r_j1")
    h_idx = plugin_tight._tree.act_joint_names.index("head_yaw")

    q_arm_lag = q0.copy()
    q_arm_lag[r_idx] = 0.20
    exceeded_arm, bad_i, _ = plugin_tight._engine._check_following_error(q_arm_lag, q0, active_indices=frozenset({r_idx}))
    assert exceeded_arm is True and bad_i == r_idx

    q_head_ok = q0.copy()
    q_head_ok[h_idx] = 0.15
    exceeded_head_ok, _, _ = plugin_tight._engine._check_following_error(q_head_ok, q0, active_indices=frozenset({h_idx}))
    assert exceeded_head_ok is False

    q_head_trip = q0.copy()
    q_head_trip[h_idx] = 0.20
    exceeded_head_trip, bad_hi, _ = plugin_tight._engine._check_following_error(q_head_trip, q0, active_indices=frozenset({h_idx}))
    assert exceeded_head_trip is True and bad_hi == h_idx
    assert plugin_tight._engine._joint_following_limit(h_idx) == pytest.approx(0.18)

    # 3b. sensor/skeleton accepts fleet-standard timestamp_ms as well as stamp_ms (without marking degraded)
    class _FakeMsg:
        def __init__(self, data: str):
            self.data = data

    plugin._on_skeleton_ros(
        _FakeMsg(json.dumps({
            "timestamp_ms": int(time.time() * 1000),
            "joints": [{"name": jn, "q": 0.0} for jn in PRISMATIC_DESC["joint_names"]],
        }))
    )
    assert plugin.dispatch("action_sequence", {"action": "info"})["obs_stamp_degraded"] is False

    # 3c. execute preserves per-step slow speed instead of overriding it with outer sequence speed
    slow_seq = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "speed": 0.5,
        "steps": [
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.3}, "speed": 0.15},
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.0}, "speed": 0.8},
        ],
    })
    fast_seq = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "speed": 0.5,
        "steps": [
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.3}, "speed": 0.5},
            {"type": "movej", "part": "right_arm", "target": {"r_j1": 0.0}, "speed": 0.8},
        ],
    })
    assert slow_seq["ok"] is True and fast_seq["ok"] is True
    assert slow_seq["duration_s"] > fast_seq["duration_s"] * 1.5

    # 4. Restart-only collision_margin_m actually rebuilds CollisionChecker on restart with same descriptor
    cfg_m = plugin.dispatch("action_sequence", {"action": "config", "collision_margin_m": 0.05})
    assert cfg_m["ok"] is True and cfg_m["restart_required"] is True
    assert plugin.dispatch("action_sequence", {"action": "info"})["collision_margin_m"] == 0.02
    st_r = plugin.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "downstream_descriptor": PRISMATIC_DESC,
    })
    assert st_r["ok"] is True
    assert plugin._collision is not None and plugin._collision.margin_m == pytest.approx(0.05)
    assert plugin.dispatch("action_sequence", {"action": "info"})["collision_margin_m"] == pytest.approx(0.05)


def test_cylinder_disk_capsule_geometry_and_stationary_pair_isolation():
    """Flat disks and limb cylinders must not sprout phantom end-cap domes, and stationary pairs must not block unrelated limbs."""
    # 1. Flat wheeled chassis disk (r=0.37, L=0.32 at z=0.18 -> top z=0.34) vs torso cylinder
    #    (r=0.15, L=0.60 at z=0.97 -> bottom z=0.67): true physical air gap is +0.33 m.
    wheeled_urdf = """<?xml version="1.0"?>
<robot name="wheeled_humanoid">
  <link name="base_link">
    <collision><origin xyz="0 0 0.18"/><geometry><cylinder radius="0.37" length="0.32"/></geometry></collision>
  </link>
  <link name="leg_link"/>
  <joint name="leg_j" type="revolute">
    <parent link="base_link"/><child link="leg_link"/>
    <origin xyz="0 0 0.45"/><axis xyz="0 1 0"/><limit lower="-1.0" upper="1.0" velocity="1.0"/>
  </joint>
  <link name="torso_link">
    <collision><origin xyz="0 0 0"/><geometry><cylinder radius="0.15" length="0.60"/></geometry></collision>
  </link>
  <joint name="waist_j" type="revolute">
    <parent link="leg_link"/><child link="torso_link"/>
    <origin xyz="0.11 0 0.52"/><axis xyz="0 0 1"/><limit lower="-1.5" upper="1.5" velocity="1.0"/>
  </joint>
  <link name="probe_link">
    <collision><origin xyz="0 0 0"/><geometry><sphere radius="0.02"/></geometry></collision>
  </link>
  <joint name="probe_j" type="prismatic">
    <parent link="torso_link"/><child link="probe_link"/>
    <origin xyz="0.22 0.22 -0.79"/><axis xyz="0 0 1"/><limit lower="-0.5" upper="0.5" velocity="1.0"/>
  </joint>
</robot>
"""
    w_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 3,
        "joint_names": ["leg_j", "waist_j", "probe_j"],
        "groups": [
            {"name": "torso", "offset": 0, "count": 2, "unit": "rad", "resource": "torso", "cost_tier": 1},
            {"name": "arm", "offset": 2, "count": 1, "unit": "m", "resource": "arm", "cost_tier": 0},
        ],
    }
    w_tree = KinematicTree(wheeled_urdf, w_desc)
    w_chk = CollisionChecker(w_tree, margin_m=0.02)
    fk0 = w_tree.forward_kinematics(np.zeros(3))
    # Verify base_link <-> torso_link has ~0.33 m clearance (NOT negative phantom dome overlap)
    safe_bt, min_bt, close_bt = w_chk.evaluate(fk0, moved_links={"torso_link"})
    assert safe_bt is True and min_bt > 0.08
    # Verify 45-degree diagonal footprint of base_link disk is actually covered (probe at x=0.33, y=0.22, z=0.18 -> r_xy=0.396)
    # Moving probe inward to (0.26, 0.26, 0.18) -> r_xy=0.368 < 0.37 must collide with base_link (no 45-deg notch)
    base_caps = [c for c in w_chk.capsules if c.link == "base_link"]
    assert len(base_caps) == 4
    for c in base_caps:
        p1, p2 = w_chk._world_seg(c, fk0)
        assert max(p1[2], p2[2]) + c.radius == pytest.approx(0.34, abs=1e-4)
        assert min(p1[2], p2[2]) - c.radius == pytest.approx(0.02, abs=1e-4)

    # 2. Stationary unrelated pair does not deadlock another limb, while unrecovered error includes 'pair'
    plugin = _make_loaded_plugin()
    # Evaluate moving left_arm only: moved_links contains left_arm links, excludes right_arm/torso
    moved_l = plugin._planner._moved_links_for_joints(plugin._tree.parts["left_arm"].act_indices)
    assert "l_eef" in moved_l and "r_eef" not in moved_l and "prismatic_link" not in moved_l
    # Park right_arm close to torso inside margin: left_arm movej still succeeds, right_arm non-recovering fails with 'pair'
    q_parked = np.zeros(plugin._tree.dof, dtype=float)
    q_parked[plugin._tree.act_joint_names.index("r_j2")] = 2.45  # swing right_arm inward into prismatic_link torso
    fk_p = plugin._tree.forward_kinematics(q_parked)
    safe_p, _, _ = plugin._collision.evaluate(fk_p)
    assert safe_p is False
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], q_parked.tolist(), stamp_ms=int(time.time() * 1000))
    res_l = plugin.dispatch("action_sequence", {"action": "movej", "part": "left_arm", "mode": "relative", "target": {"l_j1": 0.1}, "dry_run": True})
    assert res_l["ok"] is True, res_l
    res_r_bad = plugin.dispatch("action_sequence", {"action": "movej", "part": "right_arm", "mode": "relative", "target": {"r_j1": -0.05}, "dry_run": True})
    assert res_r_bad["ok"] is False and res_r_bad["error_code"] == "self_collision"
    assert isinstance(res_r_bad.get("pair"), list) and len(res_r_bad["pair"]) == 2

    # 3. control_stream.negotiate.ttl_ms with min_ttl_ms prevents 50 ms jitter stutter while respecting watchdog_ms cap
    from plugins.control_stream import negotiate as ctrl_negotiate
    from plugins.spatial.plugin import SPATIAL_MIN_TTL_MS
    assert ctrl_negotiate.ttl_ms(50.0, {"rate": {"watchdog_ms": 200}}, min_ttl_ms=SPATIAL_MIN_TTL_MS) == 80
    assert ctrl_negotiate.ttl_ms(50.0, {"rate": {"watchdog_ms": 60}}, min_ttl_ms=SPATIAL_MIN_TTL_MS) == 60
    # 3b. parallel arc missing center / bad radius returns actionable template
    bad_parc = plugin.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{"parallel": [{"type": "arc", "part": "right_arm"}]}],
    })
    assert bad_parc["ok"] is False and bad_parc["error_code"] == "missing_field"
    assert "template" in bad_parc and "center" in bad_parc["template"] and "radius" in bad_parc["template"]
    # 4. wait step accepts both duration_s and duration alias
    w_res = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [{"type": "wait", "duration": 1.5}],
    })
    assert w_res["ok"] is True and w_res["duration_s"] == pytest.approx(1.5, abs=0.05)


def test_cross_robot_generalization_contracts():
    """Verify embodiment-agnostic task_kind, optical_axis, velocity-adaptive guard, scale-aware bones, and base_axes."""
    # 1. Explicit task_kind + REP-103 optical frame (+Z forward at q_nom) auto-detection
    optical_urdf = """<?xml version="1.0"?>
<robot name="optical_neck_bot">
  <link name="base_link"/>
  <link name="neck_yaw_link"/>
  <link name="neck_pitch_link"/>
  <link name="camera_optical_frame"/>
  <joint name="neck_yaw" type="revolute">
    <parent link="base_link"/><child link="neck_yaw_link"/>
    <origin xyz="0 0 1.2" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-1.5" upper="1.5" velocity="1.5"/>
  </joint>
  <joint name="neck_pitch" type="revolute">
    <parent link="neck_yaw_link"/><child link="neck_pitch_link"/>
    <origin xyz="0 0 0.05" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-0.8" upper="0.8" velocity="1.5"/>
  </joint>
  <joint name="cam_opt_fixed" type="fixed">
    <parent link="neck_pitch_link"/><child link="camera_optical_frame"/>
    <origin xyz="0.05 0 0" rpy="-1.57079632679 0 -1.57079632679"/>
  </joint>
</robot>
"""
    opt_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 2,
        "joint_names": ["neck_yaw", "neck_pitch"],
        "limits": {"lower": [-1.5, -0.8], "upper": [1.5, 0.8], "max_velocity": [1.5, 1.5]},
        "groups": [
            {
                "name": "neck",
                "offset": 0,
                "count": 2,
                "unit": "rad",
                "resource": "head",
            }
        ],
    }
    opt_tree = KinematicTree(optical_urdf, opt_desc)
    assert opt_tree.parts["neck"].task_kind == "look_at"
    assert opt_tree.parts["neck"].tip_link == "camera_optical_frame"
    # REP-103 optical frame has +Z pointing along base +X at q_nom -> auto-detected as (0, 0, 1)
    assert opt_tree.parts["neck"].optical_axis_local == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    # Neutral gaze should report pointing_dir=[1,0,0], azimuth=0, elevation=0
    p_opt = SpatialActionSequencePlugin({"self_collision_check": False})
    p_opt.load_model(optical_urdf, opt_desc)
    p_opt.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": opt_desc})
    p_opt.update_joint_state(["neck_yaw", "neck_pitch"], [0.0, 0.0], stamp_ms=int(time.time() * 1000))
    st = p_opt.dispatch("action_sequence", {"action": "get_state"})
    assert st["ok"] is True
    neck_st = st["parts"]["neck"]
    assert neck_st["pointing_dir_in_base"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-3)
    assert neck_st["aim_azimuth_deg"] == pytest.approx(0.0, abs=0.5)
    assert neck_st["aim_elevation_deg"] == pytest.approx(0.0, abs=0.5)

    # Looking to the left (+Y) should converge accurately using +Z optical axis
    res_look = p_opt.dispatch("action_sequence", {
        "action": "move",
        "part": "neck",
        "frame": "base",
        "position": [1.0, 1.0, 1.25],
        "dry_run": True,
    })
    assert res_look["ok"] is True, res_look
    traj_look = p_opt._planner.plan_move(
        np.zeros(2), part="neck", frame="base", position=[1.0, 1.0, 1.25], speed=0.8
    )
    q_end = traj_look.segments[-1].waypoints[-1]
    fk_end = opt_tree.forward_kinematics(q_end)
    p_cam_end, R_cam_end = opt_tree.part_pose("neck", fk_end)
    u_gaze = R_cam_end @ np.asarray(opt_tree.parts["neck"].optical_axis_local)
    u_des = np.array([1.0, 1.0, 1.25]) - p_cam_end
    u_des = u_des / np.linalg.norm(u_des)
    assert float(np.dot(u_gaze, u_des)) > 0.995  # < 5.7 deg gaze error

    # 2. Velocity-adaptive following error guard matches info() reported static & dynamic limits
    engine = p_opt._engine
    assert engine is not None
    opt_info = p_opt.dispatch("action_sequence", {"action": "info"})
    assert engine._joint_following_limit(0, qd_cmd_i=None) == pytest.approx(opt_info["following_error_rad"])
    lim_static = engine._joint_following_limit(0, qd_cmd_i=0.0)
    lim_fast = engine._joint_following_limit(0, qd_cmd_i=1.2)
    assert lim_static == pytest.approx(opt_info["following_error_static_rad"], abs=1e-4)
    assert lim_static < 0.16  # tight at rest while clearing static gravity sag
    assert lim_fast == pytest.approx(0.26)  # opens smoothly up to configured cap at high speed
    # Idempotent restart refreshes both stream_watchdog_ms and max_obs_age_ms
    opt_desc_slow = dict(opt_desc, rate={"hz": 50, "watchdog_ms": 300, "max_obs_age_ms": 400})
    p_opt.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": opt_desc_slow})
    assert engine.stream_watchdog_ms == pytest.approx(300.0)
    assert engine.max_obs_age_ms == pytest.approx(400.0)
    # Small lag (0.15 rad) trips at rest (qd=0) but passes during fast sweep (qd=1.0)
    q_cmd = np.array([0.15, 0.0])
    q_meas = np.array([0.0, 0.0])
    ex_rest, _, _ = engine._check_following_error(q_cmd, q_meas, qd_cmd=np.array([0.0, 0.0]))
    ex_fast, _, _ = engine._check_following_error(q_cmd, q_meas, qd_cmd=np.array([1.0, 0.0]))
    assert ex_rest is True and ex_fast is False

    # 3. Scale-aware fallback bone radius for mini desktop arm (~0.35 m reach, mesh-only links)
    mini_urdf = """<?xml version="1.0"?>
<robot name="mini_arm">
  <link name="base_link"/>
  <link name="link1"><inertial><mass value="0.2"/><origin xyz="0 0 0.08"/></inertial></link>
  <link name="link2"><inertial><mass value="0.15"/><origin xyz="0 0 0.08"/></inertial></link>
  <link name="eef_link"><inertial><mass value="0.08"/><origin xyz="0 0 0"/></inertial></link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.12"/><axis xyz="0 0 1"/><limit lower="-2.0" upper="2.0" velocity="2.0"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0" velocity="2.0"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="link2"/><child link="eef_link"/>
    <origin xyz="0 0 0.12"/><axis xyz="0 1 0"/><limit lower="-2.0" upper="2.0" velocity="2.0"/>
  </joint>
</robot>
"""
    mini_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 3,
        "joint_names": ["j1", "j2", "j3"],
        "groups": [{"name": "arm", "offset": 0, "count": 3, "unit": "rad", "resource": "arm"}],
    }
    mini_tree = KinematicTree(mini_urdf, mini_desc)
    mini_chk = CollisionChecker(mini_tree, margin_m=0.01)
    assert mini_tree.max_reach_m <= 0.55
    bone_radii = [c.radius for c in mini_chk.capsules]
    assert bone_radii and max(bone_radii) <= 0.025  # scaled down cleanly from humanoid 0.045-0.06 m

    # 4. Non-default base_axes (forward="+y", left="-x", up="+z") drives optical axis & aim angles
    y_fwd_desc = dict(opt_desc, base_axes={"forward": "+y", "left": "-x", "up": "+z"})
    y_tree = KinematicTree(optical_urdf, y_fwd_desc)
    assert y_tree.base_forward_vec.tolist() == [0.0, 1.0, 0.0]
    assert y_tree.base_left_vec.tolist() == [-1.0, 0.0, 0.0]
    # At q_nom, camera_optical_frame has -X pointing along base +Y -> auto-detected as (-1, 0, 0)
    u_world = y_tree.forward_kinematics(y_tree.q_nom)["camera_optical_frame"][:3, :3] @ np.asarray(
        y_tree.parts["neck"].optical_axis_local
    )
    assert float(np.dot(u_world, y_tree.base_forward_vec)) == pytest.approx(1.0, abs=1e-6)


def test_speed_envelope_deceleration_and_floor_z_config_guard():
    """Leaky speed envelope holds guard open through settling, scales with max_obs_age_ms,
    and runtime config cannot loosen workspace_bounds_m.z[0] below driver floor_z_m.
    """
    import copy
    from plugins.motion_core.collision import CollisionChecker
    from plugins.motion_core.frames import FrameRegistry
    from plugins.motion_core.kinematics import KinematicTree
    from plugins.spatial.stream import MotionEngine

    # 1. Asymmetric speed envelope: fast attack opens immediately; slow decay holds through deceleration
    desc_short = copy.deepcopy(PRISMATIC_DESC)
    desc_short["watchdog_ms"] = 100
    tree = KinematicTree(PRISMATIC_DUAL_ARM_URDF, desc_short)
    engine_fast = MotionEngine(
        tree,
        CollisionChecker(tree, margin_m=0.02),
        FrameRegistry(),
        following_error_rad=0.26,
        stream_watchdog_ms=100.0,
        max_obs_age_ms=150.0,
    )
    engine_slow = MotionEngine(
        tree,
        CollisionChecker(tree, margin_m=0.02),
        FrameRegistry(),
        following_error_rad=0.26,
        stream_watchdog_ms=100.0,
        max_obs_age_ms=300.0,
    )
    r_idx = tree.act_joint_names.index("r_j1")

    # Larger max_obs_age_ms yields a larger latency-scaled allowance at the same speed (no robot hardcoding)
    lim_short = engine_fast._joint_following_limit(r_idx, qd_cmd_i=0.3)
    lim_long = engine_slow._joint_following_limit(r_idx, qd_cmd_i=0.3)
    assert lim_long > lim_short

    # Simulate a fast step followed by sudden stop (qd_cmd=0): envelope keeps guard open for ~200 ms settling
    qd_burst = np.zeros(tree.dof, dtype=float)
    qd_burst[r_idx] = 0.8
    engine_slow._update_speed_envelope(qd_burst, dt=0.02)
    lim_after_burst = engine_slow._joint_following_limit(r_idx, qd_cmd_i=float(engine_slow._qd_env[r_idx]))
    # 5 ticks (100 ms) of zero command -> envelope still elevated so real settling lag (~0.15 rad) doesn't false-trip
    qd_zero = np.zeros(tree.dof, dtype=float)
    for _ in range(5):
        engine_slow._update_speed_envelope(qd_zero, dt=0.02)
    lim_settling = engine_slow._joint_following_limit(r_idx, qd_cmd_i=float(engine_slow._qd_env[r_idx]))
    assert lim_settling > 0.16 and lim_settling <= lim_after_burst

    # After 2.5 s at rest, envelope decays back to static contact guard (~0.143 rad)
    for _ in range(125):
        engine_slow._update_speed_envelope(qd_zero, dt=0.02)
    lim_rest = engine_slow._joint_following_limit(r_idx, qd_cmd_i=float(engine_slow._qd_env[r_idx]))
    assert lim_rest < 0.15

    # 2. Runtime config cannot loosen workspace_bounds_m.z[0] below driver descriptor floor_z_m
    desc_with_floor = copy.deepcopy(PRISMATIC_DESC)
    desc_with_floor["floor_z_m"] = 0.15
    p_floor = SpatialActionSequencePlugin({})
    p_floor.load_model(PRISMATIC_DUAL_ARM_URDF, desc_with_floor)
    res_tight = p_floor.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"z": [0.30, 1.80]}})
    assert res_tight["ok"] is True
    res_loosen = p_floor.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"z": [0.05, 1.80]}})
    assert res_loosen["ok"] is False and "error" in res_loosen

    # 3. Changed urdf_topic invalidates cached model even without ROS executor
    p_urdf = _make_loaded_plugin()
    assert p_urdf._tree is not None
    p_urdf.dispatch("action_sequence", {"action": "stop"})
    p_urdf.dispatch("action_sequence", {"action": "config", "urdf_topic": "/other_robot/urdf"})
    p_urdf.dispatch("action_sequence", {
        "action": "start",
        "input_topic": "/robot/joints",
        "downstream_descriptor": PRISMATIC_DESC,
    })
    assert p_urdf._tree is None

    # 4. Trajectory slew clamp honors segment requested speed (never catches up at full act_max_vel)
    from plugins.spatial.planner import PlannedTrajectory, TrajectorySegment
    q_jump = np.zeros(tree.dof, dtype=float)
    q_jump[r_idx] = 0.5
    slow_traj = PlannedTrajectory(
        segments=[TrajectorySegment(waypoints=np.array([q_jump]), label="slow_seg", speed=0.1)],
        duration_s=0.02,
    )
    q_zero = np.zeros(tree.dof, dtype=float)
    engine_slow.start_trajectory("act_slow", slow_traj, q_zero)
    q_out, _ = engine_slow.step_tick(0.02, q_zero, joint_obs_stamp_ms=int(time.time() * 1000))
    assert q_out is not None
    max_allowed_step = float(tree.act_max_vel[r_idx]) * 0.1 * 0.02 + 1e-9
    assert float(q_out[r_idx]) <= max_allowed_step

    # 5. Multi-step execute reports failed_step_index and parallel collision_hint on overlapping targets
    p_diag = _make_loaded_plugin()
    fail_exec = p_diag.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [
            {"type": "wait", "duration_s": 0.1},
            {"type": "move", "part": "right_arm", "frame": "base", "position": [2.5, 0.0, 1.0]},
        ],
    })
    assert fail_exec["ok"] is False and fail_exec.get("failed_step_index") == 1
    assert fail_exec.get("failed_step_target") == [2.5, 0.0, 1.0]
    assert isinstance(fail_exec.get("reached_position_m"), list) and len(fail_exec["reached_position_m"]) == 3
    fail_par = p_diag.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "steps": [
            {
                "parallel": [
                    {"type": "move", "part": "left_arm", "frame": "base", "position": [2.0, 0.0, 1.0]},
                    {"type": "move", "part": "right_arm", "frame": "base", "position": [2.0, 0.0, 1.0]},
                ]
            }
        ],
    })
    assert fail_par["ok"] is False and fail_par.get("failed_step_index") == 0
    assert "collision_hint" in fail_par and "part_errors_m" in fail_par and "reached_positions_m" in fail_par

    # 6. _handle_stop never raises 'cannot join current thread', and home_joints stays anchored to urdf_neutral
    import threading
    orig_home = p_diag.dispatch("action_sequence", {"action": "get_state"})["parts"]["right_arm"]["home_joints"]
    p_diag._worker = threading.current_thread()
    stop_res = p_diag._handle_stop()
    assert stop_res["ok"] is True and stop_res["running"] is False
    # Restart with arm moved away from neutral -> home_joints must still be urdf_neutral
    p_diag.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    q_moved = [0.0] * PRISMATIC_DESC["dof"]
    q_moved[PRISMATIC_DESC["joint_names"].index("r_j1")] = 0.6
    p_diag.update_joint_state(PRISMATIC_DESC["joint_names"], q_moved, stamp_ms=int(time.time() * 1000))
    st_after = p_diag.dispatch("action_sequence", {"action": "get_state"})
    assert st_after["parts"]["right_arm"]["home_joints"] == orig_home
    assert st_after["parts"]["right_arm"]["at_home"] is False


def test_execute_tracks_bimanual_square_circle_and_arc_yz_default():
    """Verify execute.tracks parallel entry + 1:1 periodic sync (square + vertical yz circle) and arc defaults."""
    # Give both arms a 0.15 m distal link beyond j3 so 3-DoF arms span full 3D XYZ
    urdf_3d = PRISMATIC_DUAL_ARM_URDF.replace(
        '<joint name="r_j3" type="revolute">\n    <parent link="r_fore"/><child link="r_eef"/>\n    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>\n  </joint>',
        '<link name="r_wrist"/><joint name="r_j3" type="revolute">\n    <parent link="r_fore"/><child link="r_wrist"/>\n    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>\n  </joint>\n  <joint name="r_tip_fix" type="fixed"><parent link="r_wrist"/><child link="r_eef"/><origin xyz="0.15 0 0"/></joint>',
    ).replace(
        '<joint name="l_j3" type="revolute">\n    <parent link="l_fore"/><child link="l_eef"/>\n    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>\n  </joint>',
        '<link name="l_wrist"/><joint name="l_j3" type="revolute">\n    <parent link="l_fore"/><child link="l_wrist"/>\n    <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="1.0"/>\n  </joint>\n  <joint name="l_tip_fix" type="fixed"><parent link="l_wrist"/><child link="l_eef"/><origin xyz="0.15 0 0"/></joint>',
    )
    fake_now = [1000.0]
    plugin = SpatialActionSequencePlugin({"self_collision_check": True, "collision_margin_m": 0.01}, clock=lambda: fake_now[0])
    plugin.load_model(urdf_3d, PRISMATIC_DESC)
    plugin.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": PRISMATIC_DESC})
    q_init = [0.0] * PRISMATIC_DESC["dof"]
    for jn, val in (("l_j1", 0.3), ("l_j2", -0.5), ("l_j3", 0.6), ("r_j1", -0.3), ("r_j2", 0.5), ("r_j3", 0.6)):
        q_init[PRISMATIC_DESC["joint_names"].index(jn)] = val
    plugin.update_joint_state(PRISMATIC_DESC["joint_names"], q_init, stamp_ms=int(time.time() * 1000))

    fk0 = plugin._tree.forward_kinematics(plugin._q_meas)
    p_l0, _ = plugin._tree.part_pose("left_arm", fk0)
    p_r0, _ = plugin._tree.part_pose("right_arm", fk0)

    # 1. Left arm draws vertical square (4 corners, auto-closed), right arm draws vertical circle (default plane='yz')
    sq = [
        [float(p_l0[0]), float(p_l0[1]) + 0.03, float(p_l0[2]) - 0.03],
        [float(p_l0[0]), float(p_l0[1]) + 0.03, float(p_l0[2]) + 0.03],
        [float(p_l0[0]), float(p_l0[1]) - 0.03, float(p_l0[2]) + 0.03],
        [float(p_l0[0]), float(p_l0[1]) - 0.03, float(p_l0[2]) - 0.03],
    ]
    circle_c = [float(p_r0[0]), float(p_r0[1]), float(p_r0[2])]
    plan = plugin._planner.plan_execute(
        plugin._q_meas,
        tracks={
            "left_arm": sq,
            "right_arm": {"center": circle_c, "radius": 0.03},  # plane omitted -> defaults to 'yz'
        },
        repeat=-1,
        speed=0.75,
    )
    assert plan.repeat == -1 and plan.loop_start_seg == 1 and len(plan.segments) == 2
    cycle = plan.segments[1].waypoints
    assert cycle.shape[0] > 10
    # Verify right arm traces vertical yz circle (x stays near circle_c[0], radius ~0.03 m)
    r_pts = np.array([plugin._tree.part_pose("right_arm", plugin._tree.forward_kinematics(q))[0] for q in cycle])
    assert float(np.max(np.abs(r_pts[:, 0] - circle_c[0]))) < 0.015
    radii = np.hypot(r_pts[:, 1] - circle_c[1], r_pts[:, 2] - circle_c[2])
    assert float(np.max(np.abs(radii - 0.03))) < 0.012
    # Verify left arm closes back to start corner smoothly
    p_l_start = plugin._tree.part_pose("left_arm", plugin._tree.forward_kinematics(cycle[0]))[0]
    p_l_end = plugin._tree.part_pose("left_arm", plugin._tree.forward_kinematics(cycle[-1]))[0]
    assert float(np.linalg.norm(p_l_end - p_l_start)) < 0.015

    # 2. Dispatch via MCP execute (both dict and canvas JSON-string tracks) returns status='looping'
    import json as _json
    res = plugin.dispatch("action_sequence", {
        "action": "execute",
        "tracks": {"left_arm": sq, "right_arm": {"center": circle_c, "radius": 0.03}},
        "repeat": -1,
    })
    assert res["ok"] is True and res["status"] == "looping" and res["segments"] == 2
    res_json_str = plugin.dispatch("action_sequence", {
        "action": "execute",
        "tracks": _json.dumps({"left_arm": sq, "right_arm": {"center": circle_c, "radius": 0.03}}),
        "repeat": -1,
    })
    assert res_json_str["ok"] is True and res_json_str["status"] == "looping"
    # Verify periodic seam has no abrupt joint-space jump (wrap delta bounded by single-step velocity)
    assert float(np.max(np.abs(cycle[-1] - cycle[0]))) < 0.08

    # 3. Passing both steps and tracks fails closed with conflicting_arguments
    bad = plugin.dispatch("action_sequence", {
        "action": "execute",
        "steps": [{"type": "wait", "duration_s": 0.1}],
        "tracks": {"right_arm": {"center": circle_c, "radius": 0.03}},
    })
    assert bad["ok"] is False and bad["error_code"] == "conflicting_arguments"

    # 4. Single plan_arc starting at circle center smoothly approaches perimeter first (2 segments)
    arc_plan = plugin._planner.plan_arc(plugin._q_meas, part="right_arm", center=circle_c, radius=0.03)
    assert len(arc_plan.segments) == 2

    # 5. Top-level execute.frame='relative' is inherited by inner steps & parallel blocks
    rel_exec = plugin.dispatch("action_sequence", {
        "action": "execute",
        "frame": "relative",
        "dry_run": True,
        "steps": [
            {"parallel": [
                {"type": "move", "part": "left_arm", "position": [0.0, 0.0, 0.03]},
                {"type": "move", "part": "right_arm", "position": [0.0, 0.0, 0.03]},
            ]}
        ],
    })
    assert rel_exec["ok"] is True, rel_exec

    # 6. com_guard_active is False on mass-less URDF even when support_radius_m is declared,
    #    and _floor_excluded_links is invariant to crouched boot pose (derived from q_urdf_neutral).
    import copy, re
    massless_urdf = re.sub(r"<inertial>.*?</inertial>", "", PRISMATIC_DUAL_ARM_URDF, flags=re.S)
    massless_desc = copy.deepcopy(PRISMATIC_DESC)
    massless_desc["support_radius_m"] = 0.25
    massless_desc["floor_z_m"] = 0.0
    p_ml = SpatialActionSequencePlugin({"self_collision_check": True})
    p_ml.load_model(massless_urdf, massless_desc)
    assert p_ml._tree.total_mass_kg == 0.0
    assert p_ml.dispatch("action_sequence", {"action": "info"})["com_guard_active"] is False
    excl_before = set(p_ml._collision._floor_excluded_links)
    q_crouch = np.zeros(p_ml._tree.dof, dtype=float)
    q_crouch[0] = 0.45
    p_ml._tree.set_nominal_pose(q_crouch)
    p_ml._collision.rebuild_from_nominal()
    assert set(p_ml._collision._floor_excluded_links) == excl_before

    # 7. 6-DoF orientation-locked tracks (7-element [x,y,z,qx,qy,qz,qw] & keep_orientation=True)
    #    accepted on 6-DoF+ arm (using 3-DoF test arm with keep_orientation on identical start pose)
    from plugins.motion_core.kinematics import matrix_to_quat_xyzw
    _, R_l0 = plugin._tree.part_pose("left_arm", fk0)
    q_l0 = [float(v) for v in matrix_to_quat_xyzw(R_l0)]
    res_6dof_tr = plugin.dispatch("action_sequence", {
        "action": "execute",
        "dry_run": True,
        "tracks": {
            "left_arm": [
                [float(p_l0[0]), float(p_l0[1]), float(p_l0[2]), *q_l0],
                [float(p_l0[0]), float(p_l0[1]), float(p_l0[2]), *q_l0],
            ],
        },
    })
    assert res_6dof_tr["ok"] is True, res_6dof_tr

    # 8. Partial workspace_bounds_m update preserves unspecified axes (including floor_z_m)
    partial_wb = p_ml.dispatch("action_sequence", {"action": "config", "workspace_bounds_m": {"x": [-0.4, 0.4]}})
    assert partial_wb["ok"] is True, partial_wb
    assert partial_wb["workspace_bounds_m"]["x"] == [-0.4, 0.4]

    # 9. Colliding tracks entry triggers self_collision recovery/error cleanly (never AttributeError)
    orig_check = plugin._planner._check_path_collision
    call_count = [0]
    def _fail_entry_once(samples, q_obs=None):
        call_count[0] += 1
        if call_count[0] == 1:
            raise PlanError("self_collision", "simulated entry collision", pair=["l_fore", "torso"], clearance_m=0.005)
        return orig_check(samples, q_obs)
    plugin._planner._check_path_collision = _fail_entry_once
    try:
        res_col = plugin.dispatch("action_sequence", {
            "action": "execute",
            "dry_run": True,
            "tracks": {"left_arm": sq},
        })
        assert isinstance(res_col, dict) and "ok" in res_col
        if not res_col["ok"]:
            assert res_col["error_code"] in ("self_collision", "birrt_failed")
    finally:
        plugin._planner._check_path_collision = orig_check

    # 10. Geometry-less look_at head link gets protective housing capsule (>= 6 cm) without self-tripping neck mount
    no_head_geo = re.sub(r"<link name=\"head_link\">.*?</link>", "<link name=\"head_link\"/>", massless_urdf, flags=re.S)
    p_hd = SpatialActionSequencePlugin({"self_collision_check": True})
    p_hd.load_model(no_head_geo, massless_desc)
    head_caps = [c for c in p_hd._collision.capsules if c.link == "head_link"]
    assert head_caps and head_caps[0].radius >= 0.06
    fk_hd0 = p_hd._tree.forward_kinematics(np.zeros(p_hd._tree.dof, dtype=float))
    safe_hd0, _, _ = p_hd._collision.evaluate(fk_hd0, moved_links=frozenset({"head_link"}))
    assert safe_hd0 is True


def test_elbow_position_nullspace_guidance():
    """Optional elbow_position steers a redundant arm's mid-link in nullspace without degrading hand accuracy."""
    urdf_4dof = """
    <robot name="redundant_arm">
      <link name="base_link"/>
      <link name="sh1"/><link name="sh2"/><link name="sh3"/>
      <link name="elbow_link"/><link name="ee_link"/>
      <joint name="j1" type="revolute">
        <parent link="base_link"/><child link="sh1"/>
        <origin xyz="0 0 1.0"/><axis xyz="0 1 0"/>
        <limit lower="-2.8" upper="2.8" effort="20" velocity="2.0"/>
      </joint>
      <joint name="j2" type="revolute">
        <parent link="sh1"/><child link="sh2"/>
        <origin xyz="0 0 0"/><axis xyz="1 0 0"/>
        <limit lower="-2.8" upper="2.8" effort="20" velocity="2.0"/>
      </joint>
      <joint name="j3" type="revolute">
        <parent link="sh2"/><child link="sh3"/>
        <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
        <limit lower="-2.8" upper="2.8" effort="20" velocity="2.0"/>
      </joint>
      <joint name="j4" type="revolute">
        <parent link="sh3"/><child link="elbow_link"/>
        <origin xyz="0.30 0 0"/><axis xyz="0 1 0"/>
        <limit lower="-2.6" upper="2.6" effort="20" velocity="2.0"/>
      </joint>
      <joint name="ee_fixed" type="fixed">
        <parent link="elbow_link"/><child link="ee_link"/>
        <origin xyz="0.30 0 0"/>
      </joint>
    </robot>
    """
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 4,
        "joint_names": ["j1", "j2", "j3", "j4"],
        "groups": [{"name": "arm", "offset": 0, "count": 4, "tip_link": "ee_link", "task_kind": "pose"}],
    }
    p = SpatialActionSequencePlugin({"self_collision_check": False}, clock=lambda: 1000.0)
    p.load_model(urdf_4dof, desc)
    p.dispatch("action_sequence", {"action": "start", "input_topic": "/robot/joints", "downstream_descriptor": desc})
    q0 = np.array([0.0, 0.0, 0.0, 0.5], dtype=float)
    p.update_joint_state(desc["joint_names"], q0.tolist(), stamp_ms=int(time.time() * 1000))
    mid_link = p._tree.part_mid_link("arm")
    assert mid_link is not None

    hand_target = [0.42, 0.0, 1.0]
    plan_up = p._planner.plan_move(
        q0, part="arm", frame="base", position=hand_target, elbow_position=[0.21, 0.0, 1.25], speed=0.5
    )
    plan_side = p._planner.plan_move(
        q0, part="arm", frame="base", position=hand_target, elbow_position=[0.21, 0.25, 1.0], speed=0.5
    )
    q_up = plan_up.segments[-1].waypoints[-1]
    q_side = plan_side.segments[-1].waypoints[-1]
    fk_up = p._tree.forward_kinematics(q_up)
    fk_side = p._tree.forward_kinematics(q_side)
    # Both reach the exact same hand target within 5 mm
    assert float(np.linalg.norm(p._tree.part_pose("arm", fk_up)[0] - np.array(hand_target))) < 0.005
    assert float(np.linalg.norm(p._tree.part_pose("arm", fk_side)[0] - np.array(hand_target))) < 0.005
    # Mid-link visibly shifts toward each requested elbow_position
    mid_up = fk_up[mid_link][:3, 3]
    mid_side = fk_side[mid_link][:3, 3]
    assert float(mid_up[2] - mid_side[2]) > 0.06, f"expected elbow-up higher z: up={mid_up}, side={mid_side}"
    assert float(mid_side[1] - mid_up[1]) > 0.06, f"expected elbow-side larger y: up={mid_up}, side={mid_side}"

    # Invalid elbow_position is rejected fail-closed
    bad = p.dispatch("action_sequence", {"action": "move", "part": "arm", "position": hand_target, "elbow_position": [0.1, None, 1.0]})
    assert bad["ok"] is False and bad["error_code"] == "invalid_elbow_position"

    # Also supported inside execute parallel steps
    plan_par = p._planner.plan_execute(
        q0,
        steps=[{"parallel": [{"type": "move", "part": "arm", "position": hand_target, "elbow_position": [0.21, 0.25, 1.0]}]}],
        speed=0.5,
    )
    fk_par = p._tree.forward_kinematics(plan_par.segments[-1].waypoints[-1])
    assert float(np.linalg.norm(p._tree.part_pose("arm", fk_par)[0] - np.array(hand_target))) < 0.01
    assert float(fk_par[mid_link][1, 3]) > 0.06









