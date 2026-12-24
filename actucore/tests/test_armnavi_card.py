"""Card contract, negotiation, tool-envelope collision, and full closed-loop
`armnavi -> ik (PR #544) -> simulated 7-DoF arm` integration tests."""

from __future__ import annotations

from pathlib import Path
import time
import zlib

import numpy as np
import pytest
import yaml

from ik_fixtures import (
    ARM_JOINTS,
    SEVEN_DOF_URDF,
    dual_arm_with_gripper_descriptor as _dual_arm_with_gripper_descriptor,
    single_arm_descriptor as _single_arm_descriptor,
)
from plugins.armnavi import ArmNaviPlugin
from plugins.armnavi import geometry as G
from plugins.armnavi import profile as Prof
from plugins.ik import IKPlugin
from plugins.ik.collision import SelfCollisionChecker


def _encode_depth_map(depth_m: float, width: int = 640, height: int = 480) -> bytes:
    arr = np.full((height, width), int(round(depth_m * 1000.0)), dtype="<u2")
    return zlib.compress(arr.tobytes())


def _camera_info_eye_to_hand(
    *,
    cam_pos_base=(0.40, 0.0, 1.00),
    cam_id="realsense/overhead/main",
    width=640,
    height=480,
) -> dict:
    # Overhead camera looking straight down (-Z_base): optical +Z = -Z_base, +X = -Y_base, +Y = -X_base
    mat = [
        [0.0, -1.0, 0.0, float(cam_pos_base[0])],
        [-1.0, 0.0, 0.0, float(cam_pos_base[1])],
        [0.0, 0.0, -1.0, float(cam_pos_base[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]
    base = {
        "schema": "motus.camera/1",
        "id": cam_id,
        "width": width,
        "height": height,
        "K": [600.0, 0.0, width / 2.0, 0.0, 600.0, height / 2.0, 0.0, 0.0, 1.0],
        "half_fov_rad": 0.49,
        "source": "measured",
        "extrinsics": {
            "schema": "motus.camera_extrinsics/1",
            "mount": "eye_to_hand",
            "parent_frame": "base_link",
            "matrix": mat,
            "source": "measured",
        },
    }
    return {
        "/cam/objects": {**base, "topic": "/cam/objects", "format": "data/json"},
        "/cam/depth": {**base, "topic": "/cam/depth", "format": "image/depth-zlib"},
    }


def _make_ik(desc: dict | None = None, **cfg_over) -> IKPlugin:
    cfg = {
        "urdf_xml": SEVEN_DOF_URDF,
        "tip_link": "ee_link",
        "base_link": "base_link",
        "topic": "/actucore/ik/cmd",
        "self_collision_check": True,
        **cfg_over,
    }
    ik = IKPlugin(cfg, executor=None)
    if desc is not None:
        res = ik.dispatch("ik", {
            "action": "start",
            "control_interface": desc,
            "input_topics": ["/arm/state/joint", "/actucore/armnavi/cmd"],
        })
        assert res["state"] == "running", res
    return ik


# ── Card Schema & Config Consistency Contract ────────────────────────────────


def test_armnavi_schema_and_config_yaml_defaults_match():
    card = ArmNaviPlugin({}, executor=None)
    assert "_" not in card.PREFIX
    tools = card.get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "armnavi"
    assert tool["type"] == "processor"
    actions = tool["inputSchema"]["properties"]["action"]["enum"]
    for req in ("start", "stop", "info", "config", "approach", "align_and_insert", "retreat", "pick", "place", "set_profile"):
        assert req in actions
    assert tool["inputSchema"]["x-completion"]["actions"] == ["approach", "align_and_insert", "retreat", "pick", "place"]
    assert tool["inputSchema"]["x-hooks"]["on_interrupt_all"]["action"] == "stop_motion"
    assert tool["topic_out"][0]["format"] == "control/eef"
    assert tool["topic_out"][1]["format"] == "image/jpeg"

    # Pin configSchema defaults to actucore/config.yaml so neither drifts silently
    cfg_yaml = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    file_cfg = cfg_yaml["plugins"]["armnavi"]
    schema_props = tool["configSchema"]["properties"]
    for key, spec in schema_props.items():
        assert key in file_cfg, f"config.yaml 缺少 configSchema 字段 {key}"
        assert file_cfg[key] == spec["default"], f"{key}: yaml={file_cfg[key]!r} != schema={spec['default']!r}"


# ── Negotiation & Startup Refusal Guards ─────────────────────────────────────


def test_armnavi_refuses_direct_wiring_to_joint_position_servo():
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": _single_arm_descriptor(),  # mode = joint_position
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(),
    })
    assert res["state"] == "error"
    assert "joint_position" in res["message"]
    assert "ik" in res["message"]


def test_armnavi_refuses_missing_extrinsics_when_control_wired_and_allows_observe_only():
    ik = _make_ik(_single_arm_descriptor())
    eef_desc = ik.dispatch("ik", {"action": "info"})["control_interface"]
    cam_no_extr = {
        "/cam/objects": {"schema": "motus.camera/1", "topic": "/cam/objects", "id": "camA", "width": 640, "height": 480, "half_fov_rad": 0.5},
        "/cam/depth": {"schema": "motus.camera/1", "topic": "/cam/depth", "id": "camA", "width": 640, "height": 480, "half_fov_rad": 0.5},
    }

    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": eef_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_no_extr,
    })
    assert res["state"] == "error"
    assert "外参" in res["message"]

    # Without downstream control_interface: starts in observe-only mode and reports degradation
    res_obs = card.dispatch("armnavi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/depth"],
        "camera_info": cam_no_extr,
    })
    assert res_obs["state"] == "running"
    assert any("外参" in note for note in res_obs["degraded"])
    # Trying to approach without extrinsics still refuses loudly
    ap = card.dispatch("armnavi", {"action": "approach", "target": "cup"})
    assert ap["state"] == "error"
    card.dispatch("armnavi", {"action": "stop"})


def test_armnavi_rejects_mismatched_camera_ids_and_frame_mismatch():
    ik = _make_ik(_single_arm_descriptor())
    eef_desc = ik.dispatch("ik", {"action": "info"})["control_interface"]

    bad_ids = _camera_info_eye_to_hand()
    bad_ids["/cam/depth"]["id"] = "realsense/different/depth"
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": eef_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": bad_ids,
    })
    assert res["state"] == "error"
    assert "不同相机" in res["message"]

    bad_frame = _camera_info_eye_to_hand()
    bad_frame["/cam/depth"]["extrinsics"]["parent_frame"] = "pelvis"
    bad_frame["/cam/objects"]["extrinsics"]["parent_frame"] = "pelvis"
    res2 = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": eef_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": bad_frame,
    })
    assert res2["state"] == "error"
    assert "坐标系不匹配" in res2["message"]


# ── PR #544 IK Upstream Contract & Tool Envelope Collision ───────────────────


def test_ik_exposes_upstream_eef_control_interface_both_idle_and_running():
    ik_idle = _make_ik(None)
    idle_info = ik_idle.dispatch("ik", {"action": "info"})
    assert idle_info["control_interface"]["control_interface"] == "motus.control/1"
    assert idle_info["control_interface"]["mode"] == "eef_pose"
    assert idle_info["control_interface"]["dof"] == 7
    assert any(
        p["topic"] == "/actucore/ik/eef_pose" and p["format"] == "state/eef"
        for p in idle_info["topic_out"]
    )

    ik_run = _make_ik(_single_arm_descriptor())
    run_info = ik_run.dispatch("ik", {"action": "info"})
    assert run_info["control_interface"]["frame"] == "base_link"
    assert "workspace" in run_info["control_interface"]
    assert "default" in run_info["control_interface"]["arms"]


def test_ik_self_collision_checker_with_tool_envelope_catches_hand_hit():
    # Fold the 7-DoF arm back so ee_link approaches base_link at ~0.18m:
    # bare wrist passes, while attaching a 0.22m tool envelope pointing toward base triggers collision!
    checker_bare = SelfCollisionChecker(SEVEN_DOF_URDF, safety_margin_m=0.01)
    checker_tool = SelfCollisionChecker(
        SEVEN_DOF_URDF,
        safety_margin_m=0.01,
        tool_envelopes=[{
            "link": "ee_link",
            "local_b": [0.0, 0.0, 0.22],
            "radius_m": 0.07,
            "label": "arm:tool",
        }],
    )
    # Find a folded configuration where ee_link points back toward base_link
    q_folded = {
        "j1": 0.0,
        "j2": 1.1,
        "j3": 0.0,
        "j4": 2.35,
        "j5": 0.0,
        "j6": 1.1,
        "j7": 0.0,
    }
    res_bare = checker_bare.check(q_folded)
    res_tool = checker_tool.check(q_folded)
    assert res_tool.min_clearance_m < res_bare.min_clearance_m
    assert res_tool.colliding is True
    assert res_tool.pair is not None and "arm:tool" in res_tool.pair


# ── End-to-End Closed-Loop: armnavi -> PR #544 ik -> Simulated 7-DoF Arm ────


@pytest.mark.parametrize(
    "hand_profile,target_base",
    [
        (
            {
                "schema": Prof.SCHEMA,
                "name": "rm75_2f_gripper",
                "tcp_offset": [0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0],
                "approach_mode": "top_down",
                "standoff_m": 0.09,
                "insert_depth_m": 0.06,
                "retreat_m": 0.10,
                "envelope_radius_m": 0.05,
            },
            np.array([0.32, 0.06, 0.30], dtype=np.float64),
        ),
        (
            {
                "schema": Prof.SCHEMA,
                "name": "linkerhand_l20",
                "tcp_offset": [0.02, 0.0, 0.10, 0.0, 0.7071067811865476, 0.0, 0.7071067811865476],
                "approach_mode": "side",
                "standoff_m": 0.10,
                "insert_depth_m": 0.06,
                "retreat_m": 0.10,
                "envelope_radius_m": 0.07,
            },
            np.array([0.35, -0.05, 0.42], dtype=np.float64),
        ),
    ],
)
def test_closed_loop_armnavi_through_ik_card_approach_insert_retreat(hand_profile, target_base):
    """Full end-to-end simulation without ROS:
    1. Start PR #544 `IKPlugin` on 7-DoF URDF with `tool_envelope` from `hand_profile`.
    2. Start `ArmNaviPlugin` negotiating against `ik.info()['control_interface']` and
       adopting `eef_profile` from the hand driver.
    3. Project `target_base` into synthetic overhead camera (VOP bbox + metric depth).
    4. Run closed-loop `approach` -> verify TCP reaches `target - standoff * approach_dir`
       and returns structured handoff payload.
    5. Run `align_and_insert` (with custom hand `offset_tcp`) -> verify TCP advances along +Z_tcp.
    6. Run `retreat` -> verify TCP lifts cleanly while preserving grasp orientation.
    """
    # 1. Start IK card at 20 Hz matching the simulated loop dt=0.05s
    ik = _make_ik(_single_arm_descriptor(expected_hz=20.0), max_pos_step_m=0.04, max_rot_step_rad=0.20)
    ik_info = ik.dispatch("ik", {"action": "info"})

    # 2. Start armnavi negotiating against ik's upstream eef_pose control_interface
    cam_pos = (0.35, 0.0, 1.10)
    cam_info = _camera_info_eye_to_hand(cam_pos_base=cam_pos)
    armnavi = ArmNaviPlugin(
        {
            "rate_hz": 20.0,
            "max_linear_speed_m_s": 0.15,
            "max_angular_speed_rad_s": 0.80,
            "insert_speed_m_s": 0.10,
            "retreat_speed_m_s": 0.12,
            "transit_clearance_m": 0.06,
            "settle_s": 0.08,
            "min_table_z_m": 0.05,
        },
        executor=None,
    )
    start_res = armnavi.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
        "eef_profile": hand_profile,
    })
    assert start_res["state"] == "running", start_res
    assert start_res["profile"]["name"] == hand_profile["name"]

    # Initialize simulated 7-DoF arm in a natural forward-bent posture
    q_sim = [0.0, 0.45, 0.0, 1.15, 0.0, 0.60, 0.0]

    def _sync_sensors(now_ms: int):
        # Publish simulated joint state into IK
        ik._on_json_input(type("Msg", (), {
            "data": f'{{"values": {list(q_sim)}, "stamp_ms": {now_ms}}}'
        })())
        # Read FK pose from IK and feed into armnavi
        pose_res = ik.dispatch("ik", {"action": "get_pose"})
        assert pose_res["ok"], pose_res
        armnavi.ingest_json({
            "arm": pose_res["arm"],
            "frame": pose_res["frame"],
            "pose": pose_res["pose"],
            "stamp_ms": now_ms,
        }, now_ms=now_ms)

        # Synthetic overhead camera projection of `target_base`
        intr = armnavi._intrinsics
        extr = armnavi._extrinsics
        u_px, v_px, z_cam = G.pose_to_matrix((0, 0, 0, 0, 0, 0, 1))[0, 0], 0.0, 0.0
        from plugins.armnavi import camera as cam_mod
        proj = cam_mod.base_to_pixel(target_base, extr, intr)
        assert proj is not None
        u_px, v_px, z_cam = proj
        u_n, v_n = u_px / intr.width, v_px / intr.height
        # Inject depth map + VOP bbox centred on projected target
        depth_arr = np.full((intr.height, intr.width), z_cam, dtype=np.float32)
        with armnavi._obs_lock:
            armnavi._depth_map = depth_arr
            armnavi._depth_ms = now_ms
        armnavi.ingest_json({
            "objects": [{
                "name": "cup",
                "color": {"name": "white"},
                "confidence": 0.92,
                "bbox_norm": [u_n - 0.05, v_n - 0.05, u_n + 0.05, v_n + 0.05],
                "position": [u_n * 2 - 1, v_n * 2 - 1],
            }],
            "timestamp": now_ms / 1000.0,
        }, now_ms=now_ms)

    # 3. Trigger approach and step closed loop
    now_ms = int(time.time() * 1000)
    _sync_sensors(now_ms)
    ap = armnavi.dispatch("armnavi", {"action": "approach", "target": "cup#white"})
    assert ap["state"] == "running" and ap["action_id"].startswith("armnavi_")

    arrived_dec = None
    for tick in range(160):
        now_ms = max(now_ms + 50, int(time.time() * 1000))
        _sync_sensors(now_ms)
        cmd, dec = armnavi.next_command(now_ms=now_ms, dt=0.05)
        if cmd is not None:
            # Refresh joint feedback right before IK solve so slow QEMU emulation never trips 300ms staleness
            import json
            live_ms = int(time.time() * 1000)
            ik._on_json_input(type("Msg", (), {"data": f'{{"values": {list(q_sim)}, "stamp_ms": {live_ms}}}'})())
            ik._on_json_input(type("Msg", (), {"data": json.dumps(cmd)})())
            jcmd = ik.next_command()
            assert jcmd is not None, f"IK rejected armnavi command at tick {tick}: {ik._last_reject_reason}"
            assert jcmd["mode"] == "joint_position" and jcmd["dof"] == 7
            q_sim = list(jcmd["values"])
        if dec.status == "arrived":
            arrived_dec = dec
            break
        assert dec.status != "failed", f"approach failed at tick {tick}: {dec.reason}"

    assert arrived_dec is not None and arrived_dec.handoff is not None
    handoff = arrived_dec.handoff
    tcp_arrived = handoff["tcp_pose_base"]
    app_dir = np.array(handoff["approach_dir_base"], dtype=np.float64)
    # Stand-off is anchored on the object's front 3D foreground edge (so a ~5 cm cup
    # pulls back by ~2.5 cm along `-approach_dir` relative to its center).
    delta_from_tgt = target_base - np.array(tcp_arrived[:3], dtype=np.float64)
    axial_standoff = float(np.dot(delta_from_tgt, app_dir))
    lateral_err = float(np.linalg.norm(delta_from_tgt - axial_standoff * app_dir))
    assert hand_profile["standoff_m"] - 0.02 <= axial_standoff <= hand_profile["standoff_m"] + 0.045
    assert lateral_err < 0.02

    # 4. Run `align_and_insert` with a 1cm lateral hand-driver offset + axial insert
    ins = armnavi.dispatch("armnavi", {
        "action": "align_and_insert",
        "offset_tcp": [0.01, 0.0, 0.0],
        "refine_visual": False,
    })
    assert ins["state"] == "running"
    ins_arrived = None
    for tick in range(80):
        now_ms = max(now_ms + 50, int(time.time() * 1000))
        _sync_sensors(now_ms)
        cmd, dec = armnavi.next_command(now_ms=now_ms, dt=0.05)
        if cmd is not None:
            import json
            live_ms = int(time.time() * 1000)
            ik._on_json_input(type("Msg", (), {"data": f'{{"values": {list(q_sim)}, "stamp_ms": {live_ms}}}'})())
            ik._on_json_input(type("Msg", (), {"data": json.dumps(cmd)})())
            jcmd = ik.next_command()
            assert jcmd is not None, f"IK rejected insert at tick {tick}: {ik._last_reject_reason}"
            q_sim = list(jcmd["values"])
        if dec.status == "arrived":
            ins_arrived = dec
            break
        assert dec.status != "failed", f"insert failed: {dec.reason}"
    assert ins_arrived is not None

    # Verify TCP moved forward along +Z_tcp by ~insert_depth_m
    pose_after_ins = ik.dispatch("ik", {"action": "get_pose"})["pose"]
    tcp_after_ins = G.flange_to_tcp(pose_after_ins, armnavi._profile.tcp_offset)
    delta_along_z = float(np.dot(
        np.array(tcp_after_ins[:3]) - np.array(tcp_arrived[:3]),
        np.array(handoff["approach_dir_base"]),
    ))
    assert delta_along_z == pytest.approx(hand_profile["insert_depth_m"], abs=0.02)

    # 5. Run `retreat` vertically
    ret = armnavi.dispatch("armnavi", {"action": "retreat", "direction": "up"})
    assert ret["state"] == "running"
    ret_arrived = None
    for tick in range(80):
        now_ms = max(now_ms + 50, int(time.time() * 1000))
        _sync_sensors(now_ms)
        cmd, dec = armnavi.next_command(now_ms=now_ms, dt=0.05)
        if cmd is not None:
            import json
            live_ms = int(time.time() * 1000)
            ik._on_json_input(type("Msg", (), {"data": f'{{"values": {list(q_sim)}, "stamp_ms": {live_ms}}}'})())
            ik._on_json_input(type("Msg", (), {"data": json.dumps(cmd)})())
            jcmd = ik.next_command()
            assert jcmd is not None, f"IK rejected retreat at tick {tick}: {ik._last_reject_reason}"
            q_sim = list(jcmd["values"])
        if dec.status == "arrived":
            ret_arrived = dec
            break
        assert dec.status != "failed", f"retreat failed: {dec.reason}"
    assert ret_arrived is not None
    pose_after_ret = ik.dispatch("ik", {"action": "get_pose"})["pose"]
    tcp_after_ret = G.flange_to_tcp(pose_after_ret, armnavi._profile.tcp_offset)
    assert tcp_after_ret[2] - tcp_after_ins[2] == pytest.approx(hand_profile["retreat_m"], abs=0.02)
    assert G.quat_angle(tcp_after_ret[3:7], tcp_after_ins[3:7]) < 0.08


def test_dual_arm_ik_stream_routing_preserves_other_arm():
    """Streaming `control/eef` with `arm: 'arm_r'` moves only `arm_r` while preserving `arm_l`."""
    dual_urdf = SEVEN_DOF_URDF.replace(
        "</robot>",
        """
  <link name="r_l1"/><link name="r_l2"/><link name="r_l3"/>
  <link name="r_l4"/><link name="r_l5"/><link name="r_l6"/><link name="r_ee"/>
  <joint name="r_j1" type="revolute"><parent link="base_link"/><child link="r_l1"/>
    <origin xyz="0 -0.20 0.20" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8" effort="50" velocity="2.0"/></joint>
  <joint name="r_j2" type="revolute"><parent link="r_l1"/><child link="r_l2"/>
    <origin xyz="0 0 0.12" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="50" velocity="2.0"/></joint>
  <joint name="r_j3" type="revolute"><parent link="r_l2"/><child link="r_l3"/>
    <origin xyz="0 0 0.14" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8" effort="50" velocity="2.0"/></joint>
  <joint name="r_j4" type="revolute"><parent link="r_l3"/><child link="r_l4"/>
    <origin xyz="0 0 0.16" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="50" velocity="2.0"/></joint>
  <joint name="r_j5" type="revolute"><parent link="r_l4"/><child link="r_l5"/>
    <origin xyz="0 0 0.14" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8" effort="50" velocity="2.0"/></joint>
  <joint name="r_j6" type="revolute"><parent link="r_l5"/><child link="r_l6"/>
    <origin xyz="0 0 0.12" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="50" velocity="2.0"/></joint>
  <joint name="r_j7" type="revolute"><parent link="r_l6"/><child link="r_ee"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="50" velocity="2.0"/></joint>
</robot>""",
    )
    ik = _make_ik(
        _dual_arm_with_gripper_descriptor(),
        urdf_xml=dual_urdf,
        tip_link="",
        self_collision_check=False,
    )
    info = ik.dispatch("ik", {"action": "info"})
    assert set(info["control_interface"]["arms"]) == {"arm_l", "arm_r"}

    import json
    state16 = [0.1, 0.4, 0.0, 1.0, 0.0, 0.5, 0.0, 0.3, 0.0, 0.4, 0.0, 1.0, 0.0, 0.5, 0.0, 0.7]
    ik._on_json_input(type("Msg", (), {"data": json.dumps({"values": state16, "stamp_ms": 1000})})())
    cur_r = ik.dispatch("ik", {"action": "get_pose", "arm": "arm_r"})["pose"]
    target_r = [cur_r[0] + 0.015, cur_r[1], cur_r[2], *cur_r[3:7]]

    ik._on_json_input(type("Msg", (), {"data": json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "arm": "arm_r",
        "values": target_r,
        "stamp_ms": 1050,
    })})())
    cmd = ik.next_command()
    assert cmd is not None and cmd["dof"] == 16
    # Left arm (0..6) and both grippers (7, 15) untouched; right arm (8..14) moved!
    assert cmd["values"][0:8] == pytest.approx(state16[0:8], abs=1e-9)
    assert cmd["values"][15] == pytest.approx(state16[15], abs=1e-9)
    assert not np.allclose(cmd["values"][8:15], state16[8:15], atol=1e-4)


def test_eye_in_hand_closed_loop_approach_with_moving_wrist_camera():
    """Eye-in-hand mode composes live `T_base_flange @ T_flange_cam` every tick so a
    camera mounted on the wrist tracks a static target in `base_link` accurately."""
    import json
    from plugins.armnavi import camera as cam_mod

    ik = _make_ik(_single_arm_descriptor(expected_hz=20.0), max_pos_step_m=0.04, max_rot_step_rad=0.20)
    ik_info = ik.dispatch("ik", {"action": "info"})

    # Camera mounted on flange (+5cm along +Z_flange, aligned with flange optical axis)
    cam_decl = {
        "schema": "motus.camera/1",
        "id": "realsense/wrist/d405",
        "width": 640,
        "height": 480,
        "K": [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
        "source": "measured",
        "extrinsics": {
            "schema": "motus.camera_extrinsics/1",
            "mount": "eye_in_hand",
            "parent_frame": "ee_link",
            "translation": [0.0, 0.0, 0.04],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "source": "measured",
        },
    }
    cam_info = {
        "/wrist/objects": {**cam_decl, "topic": "/wrist/objects", "format": "data/json"},
        "/wrist/depth": {**cam_decl, "topic": "/wrist/depth", "format": "image/depth-zlib"},
    }
    profile = {
        "schema": Prof.SCHEMA,
        "name": "wrist_2f",
        "tcp_offset": [0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0],
        "approach_mode": "top_down",
        "standoff_m": 0.14,  # keeps target outside 0.12m depth min range
        "insert_depth_m": 0.06,
        "envelope_radius_m": 0.05,
    }
    armnavi = ArmNaviPlugin(
        {
            "rate_hz": 20.0,
            "max_linear_speed_m_s": 0.15,
            "max_angular_speed_rad_s": 0.80,
            "transit_trigger_xy_m": 0.30,
            "settle_s": 0.08,
            "min_table_z_m": 0.05,
        },
        executor=None,
    )
    res = armnavi.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/wrist/objects", "/wrist/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
        "eef_profile": profile,
    })
    assert res["state"] == "running", res

    # Start arm above workspace looking downward so the target is inside the wrist FOV
    q_down = G.build_approach_rotation((0.0, 0.0, -1.0), approach_mode="top_down")
    seed = [0.0, 0.25, 0.0, 1.05, 0.0, 1.85, 0.0]
    sol0 = ik._solver.solve((0.32, 0.0, 0.49, *q_down), seed)
    assert sol0.converged
    q_sim = list(sol0.joints)
    target_base = np.array([0.36, 0.04, 0.20], dtype=np.float64)

    now_ms = int(time.time() * 1000)

    def _sync_wrist(t_ms: int):
        ik._on_json_input(type("Msg", (), {"data": json.dumps({"values": q_sim, "stamp_ms": t_ms})})())
        pose_res = ik.dispatch("ik", {"action": "get_pose"})
        flange = pose_res["pose"]
        armnavi.ingest_json({"arm": pose_res["arm"], "frame": "base_link", "pose": flange, "stamp_ms": t_ms}, now_ms=t_ms)
        T_flange = G.pose_to_matrix(flange)
        proj = cam_mod.base_to_pixel(target_base, armnavi._extrinsics, armnavi._intrinsics, flange_matrix_base=T_flange)
        assert proj is not None
        u_px, v_px, z_cam = proj
        u_n, v_n = u_px / 640.0, v_px / 480.0
        with armnavi._obs_lock:
            armnavi._depth_map = np.full((480, 640), z_cam, dtype=np.float32)
            armnavi._depth_ms = t_ms
        armnavi.ingest_json({
            "objects": [{
                "name": "bottle",
                "confidence": 0.90,
                "bbox_norm": [u_n - 0.05, v_n - 0.05, u_n + 0.05, v_n + 0.05],
                "position": [u_n * 2 - 1, v_n * 2 - 1],
            }],
            "timestamp": t_ms / 1000.0,
        }, now_ms=t_ms)

    _sync_wrist(now_ms)
    ap = armnavi.dispatch("armnavi", {"action": "approach", "target": "bottle"})
    assert ap["state"] == "running"

    arrived = None
    for tick in range(120):
        now_ms += 50
        _sync_wrist(now_ms)
        cmd, dec = armnavi.next_command(now_ms=now_ms, dt=0.05)
        if cmd is not None:
            ik._on_json_input(type("Msg", (), {"data": json.dumps(cmd)})())
            jcmd = ik.next_command()
            assert jcmd is not None, f"IK rejected at tick {tick}: {ik._last_reject_reason}"
            q_sim = list(jcmd["values"])
        if dec.status == "arrived":
            arrived = dec
            break
        assert dec.status != "failed", dec.reason

    assert arrived is not None and arrived.handoff is not None

    # Verify list_visible_objects reports 3D base coordinates + 5 contact faces
    listed = armnavi.dispatch("armnavi", {"action": "list_visible_objects"})
    assert listed["count"] == 1
    obj0 = listed["objects"][0]
    assert np.allclose(obj0["position_base"], target_base, atol=0.01)
    assert set(obj0["faces_m"].keys()) == {"left", "right", "front", "back", "top"}
    assert len(obj0["size_m"]) == 3 and isinstance(obj0["yaw_deg"], float)


def test_dynamic_body_mount_and_debug_view_render():
    """Camera declaring `vendor.body_mount` (`motus.camera_mount/1`) starts without
    static extrinsics and activates once a mount transform arrives; view.render draws cleanly."""
    from plugins.armnavi import view as view_mod

    ik = _make_ik(_single_arm_descriptor(expected_hz=20.0))
    eef_desc = ik.dispatch("ik", {"action": "info"})["control_interface"]
    cam_decl = {
        "schema": "motus.camera/1",
        "id": "kuavo/head/rgb",
        "width": 640,
        "height": 480,
        "K": [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
        "source": "measured",
        "vendor": {
            "body_mount": {
                "schema": "motus.camera_mount/1",
                "mode": "dynamic",
                "length_unit": "m",
                "transform_direction": "body_from_camera",
                "parent_frame": "base_link",
                "child_frame": "head_optical",
                "topic": "/kuavo/camera/mount",
            }
        },
    }
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": eef_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": {
            "/cam/objects": {**cam_decl, "topic": "/cam/objects"},
            "/cam/depth": {**cam_decl, "topic": "/cam/depth"},
        },
    })
    assert res["state"] == "running", res
    assert card._dynamic_mount_topic == "/kuavo/camera/mount"
    assert card._extrinsics is None

    # Ingest one live motus.camera_mount/1 message
    kind = card.ingest_json({
        "schema": "motus.camera_mount/1",
        "mode": "dynamic",
        "status": "available",
        "length_unit": "m",
        "transform_direction": "body_from_camera",
        "parent_frame": "base_link",
        "child_frame": "head_optical",
        "stamp_ns": int(time.time() * 1e9),
        "matrix": [
            [0.0, -1.0, 0.0, 0.35],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    })
    assert kind == "camera_mount"
    assert card._extrinsics is not None and card._extrinsics.mount == "eye_to_hand"

    # Optional debug view rendering check (skip cleanly only if cv2 absent)
    pytest.importorskip("cv2")
    frame = view_mod.render(
        depth_m=np.full((480, 640), 0.75, dtype=np.float32),
        rgb_jpeg=None,
        decision=None,
        track={"state": "confirmed", "position_base": [0.35, 0.0, 0.25]},
        profile_name="parallel_gripper",
        box=(0.45, 0.45, 0.55, 0.55),
        intrinsics=card._intrinsics,
        extrinsics=card._extrinsics,
    )
    assert frame.shape == (480, 640, 3)
    jpg = view_mod.encode(frame)
    assert jpg[:2] == b"\xff\xd8"


def test_armnavi_with_ik_fed_by_sensor_skeleton_full_body():
    """Verify end-to-end compatibility with PR #544 commit de0b84d6:
    `ik` receives shuffled full-body `sensor/skeleton` (`valid: True, joints: [...]`),
    aligns by joint name, publishes FK to `armnavi`, and streams `armnavi`'s `control/eef`
    to `control/joint` seamlessly."""
    import json
    from plugins.armnavi import camera as cam_mod

    ik = _make_ik(_single_arm_descriptor(expected_hz=20.0), max_pos_step_m=0.04, max_rot_step_rad=0.20)
    ik_info = ik.dispatch("ik", {"action": "info"})

    armnavi = ArmNaviPlugin(
        {
            "rate_hz": 20.0,
            "max_linear_speed_m_s": 0.15,
            "max_angular_speed_rad_s": 0.80,
            "settle_s": 0.05,
            "min_table_z_m": 0.05,
        },
        executor=None,
    )
    res = armnavi.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(cam_pos_base=(0.35, 0.0, 1.10)),
        "eef_profile": {
            "schema": Prof.SCHEMA,
            "name": "rm75_2f_gripper",
            "tcp_offset": [0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0],
            "approach_mode": "top_down",
            "standoff_m": 0.09,
            "insert_depth_m": 0.06,
            "envelope_radius_m": 0.05,
        },
    })
    assert res["state"] == "running", res

    q_sim = [0.0, 0.45, 0.0, 1.15, 0.0, 0.60, 0.0]
    target_base = np.array([0.32, 0.06, 0.30], dtype=np.float64)
    now_ms = int(time.time() * 1000)

    def _sync_skeleton(t_ms: int):
        # Feed shuffled full-body sensor/skeleton payload into IK (PR #544 de0b84d6 format)
        skeleton_joints = (
            [{"name": "leg_l1_joint", "q": 0.12}]
            + [{"name": n, "q": v} for n, v in reversed(list(zip(ARM_JOINTS, q_sim)))]
            + [{"name": "head_yaw_joint", "q": -0.05}]
        )
        ik._on_json_input(type("Msg", (), {
            "data": json.dumps({"valid": True, "joints": skeleton_joints, "stamp_ms": t_ms})
        })())
        pose_res = ik.dispatch("ik", {"action": "get_pose"})
        assert pose_res["ok"]
        armnavi.ingest_json({
            "arm": pose_res["arm"],
            "frame": pose_res["frame"],
            "pose": pose_res["pose"],
            "stamp_ms": t_ms,
        }, now_ms=t_ms)
        proj = cam_mod.base_to_pixel(target_base, armnavi._extrinsics, armnavi._intrinsics)
        assert proj is not None
        u_n, v_n, z_cam = proj[0] / 640.0, proj[1] / 480.0, proj[2]
        with armnavi._obs_lock:
            armnavi._depth_map = np.full((480, 640), z_cam, dtype=np.float32)
            armnavi._depth_ms = t_ms
        armnavi.ingest_json({
            "objects": [{
                "name": "cup",
                "confidence": 0.92,
                "bbox_norm": [u_n - 0.05, v_n - 0.05, u_n + 0.05, v_n + 0.05],
                "position": [u_n * 2 - 1, v_n * 2 - 1],
            }],
            "timestamp": t_ms / 1000.0,
        }, now_ms=t_ms)

    _sync_skeleton(now_ms)
    assert armnavi.dispatch("armnavi", {"action": "approach", "target": "cup"})["state"] == "running"

    arrived = None
    for tick in range(160):
        now_ms = max(now_ms + 50, int(time.time() * 1000))
        _sync_skeleton(now_ms)
        cmd, dec = armnavi.next_command(now_ms=now_ms, dt=0.05)
        if cmd is not None:
            # Refresh live skeleton right before IK solve so slow QEMU emulation never trips 300ms staleness
            live_ms = int(time.time() * 1000)
            skeleton_joints = (
                [{"name": "leg_l1_joint", "q": 0.12}]
                + [{"name": n, "q": v} for n, v in reversed(list(zip(ARM_JOINTS, q_sim)))]
                + [{"name": "head_yaw_joint", "q": -0.05}]
            )
            ik._on_json_input(type("Msg", (), {
                "data": json.dumps({"valid": True, "joints": skeleton_joints, "stamp_ms": live_ms})
            })())
            ik._on_json_input(type("Msg", (), {"data": json.dumps(cmd)})())
            jcmd = ik.next_command()
            assert jcmd is not None, f"IK rejected at tick {tick}: {ik._last_reject_reason}"
            q_sim = list(jcmd["values"])
        if dec.status == "arrived":
            arrived = dec
            break
        assert dec.status != "failed", dec.reason

    assert arrived is not None and arrived.handoff is not None


def test_armnavi_canvas_schema_pixel_bbox_auto_approach_and_auto_arm():
    """Regression suite for real-robot findings:
    1. `topic_in` exposes 3 clean ports (no unused `state/joint` dot).
    2. `approach_mode` enum starts with `'auto'` so canvas `<select>` never overrides `eef_profile`.
    3. Pixel-only VOP `bbox` (without `bbox_norm`) is normalised using camera dimensions.
    4. `arm='auto'` automatically picks the nearest arm and applies its mirrored `tcp_offset`.
    """
    card = ArmNaviPlugin({}, executor=None)
    tool = card.get_tools()[0]
    in_formats = [p["format"] for p in tool["topic_in"]]
    assert in_formats == ["data/json", "image/jpeg", "image/depth-zlib", "state/eef", "state/grasp"]
    assert tool["inputSchema"]["properties"]["approach_mode"]["enum"][0] == "auto"
    assert tool["inputSchema"]["properties"]["arm"]["default"] == "auto"

    # Start with dual-arm descriptor (mirrored left/right TCP offsets) & side approach profile
    dual_desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "base_link",
        "rate": {"expected_hz": 15, "max_hz": 30, "max_obs_age_ms": 300},
        "limits": {
            "lower": [-0.8, -0.8, 0.0, -1, -1, -1, -1],
            "upper": [0.8, 0.8, 1.0, 1, 1, 1, 1],
            "max_velocity": [0.15, 0.15, 0.15, 0.8, 0.8, 0.8, 0.8],
        },
        "arms": {
            "arm_l": {"workspace": {"shoulder_origin_m": [0.0, 0.20, 0.40], "max_reach_m": 0.54}},
            "arm_r": {"workspace": {"shoulder_origin_m": [0.0, -0.20, 0.40], "max_reach_m": 0.54}},
        },
    }
    mirrored_profile = {
        "schema": Prof.SCHEMA,
        "name": "dual_inspire",
        "tcp_offset": [0.03, 0.0, -0.095, 1.0, 0.0, 0.0, 0.0],
        "approach_mode": "side",
        "standoff_m": 0.12,
        "arms": {
            "arm_l": {"tcp_offset": [0.03, 0.0, -0.095, 0.0, 1.0, 0.0, 0.0]},
            "arm_r": {"tcp_offset": [0.03, 0.0, -0.095, 1.0, 0.0, 0.0, 0.0]},
        },
    }
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": dual_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(cam_pos_base=(0.40, 0.0, 1.00)),
        "eef_profile": mirrored_profile,
    })
    assert res["state"] == "running", res

    now_ms = int(time.time() * 1000)
    with card._obs_lock:
        card._depth_map = np.full((480, 640), 0.70, dtype=np.float32)
        card._depth_ms = now_ms
    # Pixel-only VOP bbox (real VOP wire format) placed on the LEFT side (u=190 -> y_base > 0)
    vop_pixel_msg = {
        "objects": [{"name": "bottle", "confidence": 0.90, "bbox": [165.0, 210.0, 215.0, 270.0]}],
    }
    card.ingest_json(vop_pixel_msg, now_ms=now_ms)
    card.ingest_json(vop_pixel_msg, now_ms=now_ms + 50)
    # Feed dual-arm FK snapshot
    card.ingest_json({
        "arm": "arm_l",
        "frame": "base_link",
        "pose": [0.20, 0.20, 0.35, 0.0, 0.0, 0.0, 1.0],
        "arms": {
            "arm_l": {"frame": "base_link", "pose": [0.20, 0.20, 0.35, 0.0, 0.0, 0.0, 1.0]},
            "arm_r": {"frame": "base_link", "pose": [0.20, -0.20, 0.35, 0.0, 0.0, 0.0, 1.0]},
        },
        "stamp_ms": now_ms,
    }, now_ms=now_ms)

    assert card._objects["objects"][0]["bbox_norm"][0] == pytest.approx(165.0 / 640.0, abs=1e-3)
    vis = card.dispatch("armnavi", {"action": "list_visible_objects"})
    assert vis["objects"], vis
    b = vis["objects"][0]
    # Overhead camera has optical +X = -Y_base, so u=190 (< cx=320) maps to +Y_base (~+0.15 m, arm_l)
    assert b["position_base"][1] > 0.10
    assert b["suggested_arm"] == "arm_l"
    assert b["reachable"] is True

    # Canvas sends approach_mode='auto' and arm='auto' -> preserves 'side' and picks arm_l's tcp_offset
    ap = card.dispatch("armnavi", {"action": "approach", "target": "bottle", "arm": "auto", "approach_mode": "auto"})
    assert ap["state"] == "running"
    assert card._state.profile.approach_mode == "side"
    for k in range(3):
        card.ingest_json(vop_pixel_msg, now_ms=now_ms + 100 + k * 50)
        cmd, dec = card.next_command(now_ms=now_ms + 100 + k * 50, dt=0.05)
    assert card._state.arm == "arm_l"
    assert card._state.profile.tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))


def test_runtime_config_preserves_explicit_min_table_z_on_torso_frame():
    """Operator setting min_table_z_m via config on a torso_link robot must NOT be overwritten
    by workspace_lower[2] when adopt_descriptor re-runs."""
    torso_desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "joint_names": ["x", "y", "z", "qx", "qy", "qz", "qw"],
        "limits": {
            "lower": [0.10, -0.50, -0.45, -1, -1, -1, -1],
            "upper": [0.70, 0.50, 0.55, 1, 1, 1, 1],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
    }
    cam_info = _camera_info_eye_to_hand()
    for decl in cam_info.values():
        decl["extrinsics"] = {**decl["extrinsics"], "parent_frame": "torso_link"}
    card = ArmNaviPlugin({"rate_hz": 15.0}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": torso_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
    })
    assert res["state"] == "running", res
    # Before explicit config, torso_link adopts workspace_lower[2] (-0.45) with a degraded warning
    assert card._config.min_table_z_m == pytest.approx(-0.45)

    # Operator explicitly sets min_table_z_m = 0.05 -> must stick!
    cfg = card.dispatch("armnavi", {"action": "config", "min_table_z_m": 0.05})
    assert cfg["status"] == "configured"
    assert card._config.min_table_z_m == pytest.approx(0.05)

    # Even setting min_table_z_m == 0.02 (default value) explicitly via config must stick
    cfg2 = card.dispatch("armnavi", {"action": "config", "min_table_z_m": 0.02})
    assert cfg2["status"] == "configured"
    assert card._config.min_table_z_m == pytest.approx(0.02)

    # Subsequent unrelated config call must still preserve explicit min_table_z_m
    cfg3 = card.dispatch("armnavi", {"action": "config", "max_linear_speed_m_s": 0.10})
    assert cfg3["status"] == "configured"
    assert card._config.min_table_z_m == pytest.approx(0.02)


def test_retreat_stamps_obs_stamp_ms_from_live_eef_feedback():
    """Retreat commands are computed from live flange feedback and must stamp obs_stamp_ms
    with _eef_ms rather than ts_ms so downstream staleness checks remain active."""
    ik = _make_ik(_single_arm_descriptor(expected_hz=20.0))
    ik_info = ik.dispatch("ik", {"action": "info"})
    card = ArmNaviPlugin({"rate_hz": 20.0}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(),
    })
    assert res["state"] == "running", res

    eef_ts = 1_700_000_000_000
    card.ingest_json({
        "arm": "arm",
        "frame": "base_link",
        "pose": [0.35, 0.0, 0.35, 0.0, 0.0, 0.0, 1.0],
        "stamp_ms": eef_ts,
    }, now_ms=eef_ts)

    ret = card.dispatch("armnavi", {"action": "retreat", "distance_m": 0.08, "lift_m": 0.04})
    assert ret["state"] == "running"

    cmd_ts = eef_ts + 120
    cmd, dec = card.next_command(now_ms=cmd_ts, dt=0.05)
    assert cmd is not None and dec.publishes is True
    assert cmd["stamp_ms"] == cmd_ts
    assert cmd["obs_stamp_ms"] == eef_ts
    assert cmd["obs_stamp_ms"] < cmd["stamp_ms"]


def test_dual_arm_live_flange_fails_closed_on_missing_arm_and_frame_mismatch():
    """Never substitute arm_l's flange pose when arm_r is requested and missing, and fail closed
    when incoming EEF feedback frame disagrees with expected control frame."""
    ik = _make_ik(_single_arm_descriptor(expected_hz=20.0))
    ik_info = ik.dispatch("ik", {"action": "info"})
    card = ArmNaviPlugin({"rate_hz": 20.0}, executor=None)
    assert card.dispatch("armnavi", {
        "action": "start",
        "control_interface": ik_info["control_interface"],
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(),
    })["state"] == "running"

    ts = int(time.time() * 1000)
    # Only arm_l present in _eef_poses -> requesting arm_r MUST return None (never arm_l's pose!)
    card.ingest_json({
        "arm": "arm_l",
        "frame": "base_link",
        "pose": [0.25, 0.20, 0.35, 0.0, 0.0, 0.0, 1.0],
        "stamp_ms": ts,
    }, now_ms=ts)
    with card._obs_lock:
        assert card._live_flange_pose_locked("arm_l", now_ms=ts) is not None
        assert card._live_flange_pose_locked("left_arm", now_ms=ts) is not None
        assert card._live_flange_pose_locked("arm_r", now_ms=ts) is None
        assert card._live_flange_pose_locked("right_arm", now_ms=ts) is None

    # Wrong frame (torso_link != base_link) -> fails closed!
    card.ingest_json({
        "arm": "arm_l",
        "frame": "torso_link",
        "pose": [0.25, 0.20, 0.35, 0.0, 0.0, 0.0, 1.0],
        "stamp_ms": ts + 10,
    }, now_ms=ts + 10)
    with card._obs_lock:
        assert card._live_flange_pose_locked("arm_l", now_ms=ts + 10) is None


def test_runtime_config_preserves_driver_eef_profile_and_stop_motion_preserves_arm():
    """Regression tests for PR review findings:
    1. Tuning `standoff_m` via `config` must preserve the driver-declared `eef_profile`
       (including mirrored left/right `arms` TCP offsets) instead of reverting to `parallel_gripper`,
       and must invalidate `cmd_tcp_pose` / `goal_tcp_pose` so the next tick re-anchors cleanly.
    2. `stop_motion` must preserve the selected `arm` and its mirrored `for_arm(arm)` profile.
    """
    dual_desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "base_link",
        "rate": {"expected_hz": 15, "max_hz": 30, "max_obs_age_ms": 300},
        "limits": {
            "lower": [-0.8, -0.8, 0.0, -1, -1, -1, -1],
            "upper": [0.8, 0.8, 1.0, 1, 1, 1, 1],
        },
        "arms": {
            "arm_l": {"workspace": {"shoulder_origin_m": [0.0, 0.20, 0.40], "max_reach_m": 0.54}},
            "arm_r": {"workspace": {"shoulder_origin_m": [0.0, -0.20, 0.40], "max_reach_m": 0.54}},
        },
    }
    driver_profile = {
        "schema": Prof.SCHEMA,
        "name": "inspire_hand_tianyi2",
        "tcp_offset": [0.03, 0.0, 0.14, 0.0, 0.70710678, 0.0, 0.70710678],
        "approach_mode": "side",
        "standoff_m": 0.12,
        "arms": {
            "arm_l": {"tcp_offset": [0.03, 0.0, -0.095, 0.0, 1.0, 0.0, 0.0]},
            "arm_r": {"tcp_offset": [0.03, 0.0, -0.095, 1.0, 0.0, 0.0, 0.0]},
        },
    }
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": dual_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(),
        "eef_profile": driver_profile,
    })
    assert res["state"] == "running", res
    assert card._profile.name == "inspire_hand_tianyi2"

    # Start approach on arm_l and simulate an active command anchor
    assert card.dispatch("armnavi", {"action": "approach", "target": "cup", "arm": "arm_l"})["state"] == "running"
    assert card._state.arm == "arm_l"
    assert card._state.profile.tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))
    card._state.cmd_tcp_pose = (0.3, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)
    card._state.goal_tcp_pose = (0.4, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)

    # Tune standoff_m via runtime `config` -> driver profile & mirrored arm_l TCP MUST survive!
    cfg = card.dispatch("armnavi", {"action": "config", "standoff_m": 0.16})
    assert cfg["status"] == "configured"
    assert card._profile.name == "inspire_hand_tianyi2"
    assert card._profile.approach_mode == "side"
    assert card._profile.standoff_m == pytest.approx(0.16)
    assert card._profile.for_arm("arm_l").tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert card._profile.for_arm("arm_l").standoff_m == pytest.approx(0.16)
    assert card._profile.for_arm("arm_r").tcp_offset[3:] == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert card._state.profile.tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert card._state.profile.standoff_m == pytest.approx(0.16)
    assert card._state.cmd_tcp_pose is None
    assert card._state.goal_tcp_pose is None

    # `stop_motion` MUST preserve selected arm ("arm_l") and its mirrored TCP offset!
    stopped = card.dispatch("armnavi", {"action": "stop_motion"})
    assert stopped["state"] == "running"
    assert card._state.arm == "arm_l"
    assert card._state.profile.tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))


def test_unknown_action_returns_error_dict():
    """Unknown actions on armnavi must return an explicit error dict (matching ik), never None."""
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {"action": "does_not_exist"})
    assert isinstance(res, dict)
    assert res["state"] == "error"
    assert "does_not_exist" in res["message"]


def test_normalise_boxes_does_not_guess_units_from_small_pixel_bbox():
    """A small pixel bbox near the origin `[0, 0, 1, 1]` must be divided by frame size,
    not misread as normalized full-frame `[0, 0, 1, 1]`; explicit `bbox_units='norm'` is respected."""
    card = ArmNaviPlugin({}, executor=None)
    with card._obs_lock:
        card._objects_frame = (640, 480)
    payload = {
        "objects": [
            {"name": "tiny_pixel_box", "bbox": [0.0, 0.0, 1.0, 1.0]},
            {"name": "explicit_norm_box", "bbox": [0.1, 0.2, 0.3, 0.4], "bbox_units": "norm"},
        ]
    }
    card._normalise_boxes(payload)
    assert payload["objects"][0]["bbox_norm"] == pytest.approx([0.0, 0.0, 1.0 / 640.0, 1.0 / 480.0])
    assert payload["objects"][1]["bbox_norm"] == pytest.approx([0.1, 0.2, 0.3, 0.4])


def test_unvalidated_dynamic_mount_surfaces_degraded_warning():
    """A dynamic `vendor.mounts` entry declaring `accuracy_validated: false` must surface
    an explicit warning in `info()['degraded']`."""
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "rate": {"expected_hz": 15, "max_hz": 30},
        "limits": {
            "lower": [-0.8, -0.8, -0.6, -1, -1, -1, -1],
            "upper": [0.8, 0.8, 0.8, 1, 1, 1, 1],
        },
    }
    cam_info = {
        "/cam/depth": {
            "topic": "/cam/depth",
            "width": 640,
            "height": 480,
            "K": [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0],
            "vendor": {
                "mounts": [
                    {
                        "schema": "motus.camera_mount/1",
                        "mode": "dynamic",
                        "length_unit": "m",
                        "transform_direction": "body_from_camera",
                        "parent_frame": "torso_link",
                        "topic": "/cam/torso_mount",
                        "accuracy_validated": False,
                    }
                ]
            },
        }
    }
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
    })
    assert res["state"] == "running", res
    degraded = card.dispatch("armnavi", {"action": "info"})["degraded"]
    assert any("accuracy_validated=false" in msg for msg in degraded), degraded


def test_actucore_config_yaml_armnavi_defaults_match_policy_config():
    """Guard against drift between `actucore/config.yaml` and `armnavi.policy.Config`."""
    import dataclasses
    from pathlib import Path
    import yaml
    from plugins.armnavi.policy import Config as ArmNaviConfig

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    yaml_armnavi = data["plugins"]["armnavi"]
    defaults = dataclasses.asdict(ArmNaviConfig())
    mismatches = {}
    for key, dc_val in defaults.items():
        if key in yaml_armnavi and yaml_armnavi[key] is not None and yaml_armnavi[key] != dc_val:
            mismatches[key] = (yaml_armnavi[key], dc_val)
    assert mismatches == {}, f"config.yaml drifted from policy.Config: {mismatches}"


def test_dynamic_mount_waits_blind_before_first_packet_instead_of_failing():
    """Starting approach/pick right after start() before the first dynamic camera_mount
    sample arrives must hold in BLIND instead of permanently failing on tick 1."""
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "limits": {
            "lower": [-0.2, -0.8, -0.7, -1, -1, -1, -1],
            "upper": [0.9, 0.8, 0.6, 1, 1, 1, 1],
            "max_velocity": [0.15, 0.15, 0.15, 0.8, 0.8, 0.8, 0.8],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
    }
    cam_info = {
        "/cam/depth": {
            "schema": "motus.camera/1",
            "width": 640,
            "height": 480,
            "K": [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0],
            "vendor": {
                "mounts": [{
                    "schema": "motus.camera_mount/1",
                    "mode": "dynamic",
                    "length_unit": "m",
                    "transform_direction": "body_from_camera",
                    "parent_frame": "torso_link",
                    "topic": "/cam/torso_mount",
                    "accuracy_validated": False,
                }]
            },
        }
    }
    card = ArmNaviPlugin({}, executor=None)
    assert card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
    })["state"] == "running"
    now_ms = int(time.time() * 1000)
    card.ingest_json({
        "arm": "arm_r", "frame": "torso_link",
        "pose": [0.1, -0.25, -0.5, 0.0, 0.0, 0.0, 1.0], "stamp_ms": now_ms,
    }, now_ms=now_ms)
    assert card.dispatch("armnavi", {"action": "approach", "target": "bottle"})["state"] == "running"
    # Tick BEFORE any dynamic mount sample arrives -> must hold in BLIND, NOT FAILED!
    cmd, dec = card.next_command(now_ms=now_ms + 50, dt=0.05)
    assert cmd is None
    assert dec.status == "blind", dec
    assert card._state.failed_reason == ""


def test_bind_inputs_rejects_missing_vop_when_only_eef_state_is_wired():
    """Wiring only depth + ik state/eef without VOP must fail start with missing detection input,
    instead of misbinding the EEF pose topic as VOP objects."""
    card = ArmNaviPlugin({}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": {
            "control_interface": "motus.control/1",
            "mode": "eef_pose",
            "dof": 7,
            "frame": "base_link",
            "limits": {
                "lower": [-0.5, -0.5, 0.0, -1, -1, -1, -1],
                "upper": [0.8, 0.5, 0.9, 1, 1, 1, 1],
            },
            "rate": {"expected_hz": 15.0, "max_hz": 30.0},
        },
        "input_topics": ["/cam/depth", "/actucore/ik/eef_pose"],
        "input_bindings": [
            {"topic": "/cam/depth", "format": "image/depth-zlib"},
            {"topic": "/actucore/ik/eef_pose", "format": "state/eef"},
        ],
        "camera_info": _camera_info_eye_to_hand(),
    })
    assert res["state"] == "error"
    assert "缺少检测输入" in res["message"]


def test_explicit_min_table_z_equal_to_default_sticks_on_torso_frame():
    """Explicitly passing min_table_z_m=0.02 in initial card config must NOT be overwritten
    by workspace_lower[2] on a torso_link robot."""
    torso_desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "limits": {
            "lower": [0.10, -0.50, -0.45, -1, -1, -1, -1],
            "upper": [0.70, 0.50, 0.55, 1, 1, 1, 1],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
    }
    cam_info = _camera_info_eye_to_hand()
    for decl in cam_info.values():
        decl["extrinsics"] = {**decl["extrinsics"], "parent_frame": "torso_link"}
    card = ArmNaviPlugin({"rate_hz": 15.0, "min_table_z_m": 0.02}, executor=None)
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": torso_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
    })
    assert res["state"] == "running", res
    assert card._config.min_table_z_m == pytest.approx(0.02)


def test_vop_future_producer_clock_still_expires_on_local_receive_time():
    """A VOP producer whose clock runs ahead must NOT make stale detections look fresh forever."""
    card = ArmNaviPlugin({"rate_hz": 15.0, "max_obs_age_ms": 500}, executor=None)
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "base_link",
        "limits": {
            "lower": [-0.5, -0.5, 0.0, -1, -1, -1, -1],
            "upper": [0.8, 0.5, 0.9, 1, 1, 1, 1],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
    }
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(),
    })
    assert res["state"] == "running", res
    t0_ms = 1_700_000_000_000
    # Producer timestamp is 60 seconds in the future!
    card.ingest_json(
        {"objects": [{"label": "cup", "confidence": 0.9, "bbox": [0.45, 0.45, 0.55, 0.55]}], "image_stamp": (t0_ms + 60_000) / 1000.0},
        now_ms=t0_ms,
    )
    with card._obs_lock:
        card._depth_map = np.full((64, 64), 0.7, dtype=np.float32)
        card._depth_ms = t0_ms + 1_200
    # 1200 ms after local receipt (> 500 ms max_obs_age_ms): must fail closed (None) despite future image_stamp
    cands, _, has_extr = card._build_candidates_3d(target="cup", live_flange=None, now_ms=t0_ms + 1_200)
    assert has_extr is True
    assert cands is None


def test_post_acp_sanitizes_nan_and_inf_instead_of_dropping_completion(monkeypatch):
    """Non-finite floats in an ACP result payload must serialize as JSON null rather than raising ValueError."""
    import json
    from plugins import acp as acp_mod

    captured = {}

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"

    def _fake_urlopen(req, timeout=None, context=None):
        captured["body"] = req.data.decode("utf-8")
        return _Resp()

    monkeypatch.setattr(acp_mod.urllib.request, "urlopen", _fake_urlopen)
    ok = acp_mod.post_acp(
        "act-123",
        "armnavi",
        "completed",
        {
            "reason": "done",
            "position_error_m": float("nan"),
            "np_nan": np.float32("nan"),
            "np_int": np.int64(7),
            "nested": [float("inf"), np.float64(1.25)],
        },
    )
    assert ok is True
    parsed = json.loads(captured["body"])
    assert parsed["result"]["position_error_m"] is None
    assert parsed["result"]["np_nan"] is None
    assert parsed["result"]["np_int"] == 7
    assert parsed["result"]["nested"] == [None, 1.25]


def test_align_and_insert_and_retreat_normalize_auto_arm_and_preserve_target():
    """Passing schema default `arm='auto'` into `align_and_insert` / `retreat` must resolve
    to `last_handoff.arm` (never store literal `'auto'`), and `retreat` must preserve
    `last_target_base` so unrelated background obstacles stay active in IK."""
    from plugins.armnavi import policy as policy_mod
    from plugins.armnavi.scene import ObstacleSphere, SceneSnapshot

    card = ArmNaviPlugin({"rate_hz": 15.0}, executor=None)
    desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "base_link",
        "limits": {
            "lower": [-0.5, -0.5, 0.0, -1, -1, -1, -1],
            "upper": [0.8, 0.5, 0.9, 1, 1, 1, 1],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
    }
    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": _camera_info_eye_to_hand(),
    })
    assert res["state"] == "running", res

    card._state.last_handoff = policy_mod.HandoffSnapshot(
        target="bottle",
        arm="arm_l",
        frame="base_link",
        profile_name="dexterous_hand",
        approach_mode="side",
        standoff_m=0.12,
        target_position_base=(0.40, 0.15, 0.30),
        target_extent_m=(0.06, 0.18),
        tcp_pose_base=(0.28, 0.15, 0.30, 0.0, 0.0, 0.0, 1.0),
        flange_pose_base=(0.28, 0.15, 0.30, 0.0, 0.0, 0.0, 1.0),
        approach_dir_base=(1.0, 0.0, 0.0),
        recommended_insert_m=0.14,
    )
    card._state.last_target_base = (0.40, 0.15, 0.30)

    ins = card.dispatch("armnavi", {"action": "align_and_insert", "arm": "auto"})
    assert ins["state"] == "running" and ins["arm"] == "arm_l"
    assert card._state.arm == "arm_l"

    ret = card.dispatch("armnavi", {"action": "retreat", "arm": "auto"})
    assert ret["state"] == "running" and ret["arm"] == "arm_l"
    assert card._state.arm == "arm_l"
    assert card._state.last_target_base == (0.40, 0.15, 0.30)

    # During retreat, only target-neighbourhood obstacles are exempted; far obstacle stays!
    now_ms = 1_700_000_000_000
    card.ingest_json(
        {
            "frame": "base_link",
            "arm": "arm_l",
            "pose": [0.35, 0.15, 0.30, 0.0, 0.0, 0.0, 1.0],
            "arms": {"arm_l": {"pose": [0.35, 0.15, 0.30, 0.0, 0.0, 0.0, 1.0], "stamp_ms": now_ms}},
            "stamp_ms": now_ms,
        },
        now_ms=now_ms,
    )
    far_obs = ObstacleSphere(center=(0.40, -0.35, 0.30), radius_m=0.06)
    near_obs = ObstacleSphere(center=(0.41, 0.15, 0.30), radius_m=0.05)
    card._last_scene = SceneSnapshot(
        frame="base_link", table=None, obstacles=(near_obs, far_obs), stamp_ms=now_ms
    )
    card._last_scene_depth_ms = now_ms
    cmd, _ = card.next_command(now_ms=now_ms, dt=0.066)
    assert cmd is not None and "scene" in cmd
    obs_centers = [o["center"] for o in cmd["scene"]["obstacles"]]
    assert len(obs_centers) == 1 and obs_centers[0][1] < -0.30


def test_config_action_resets_min_table_z_and_updates_scene_depth_bounds():
    """Runtime `config` updates `_scene_estimator._min_depth_m/_max_depth_m` and allows
    clearing an explicit `min_table_z_m` back to `None`."""
    card = ArmNaviPlugin({"rate_hz": 15.0, "min_table_z_m": 0.15}, executor=None)
    torso_desc = {
        "control_interface": "motus.control/1",
        "mode": "eef_pose",
        "dof": 7,
        "frame": "torso_link",
        "limits": {
            "lower": [-0.2, -0.6, -0.6, -1, -1, -1, -1],
            "upper": [0.7, 0.6, 0.6, 1, 1, 1, 1],
        },
        "rate": {"expected_hz": 15.0, "max_hz": 30.0},
    }
    cam_info = _camera_info_eye_to_hand()
    for decl in cam_info.values():
        decl["extrinsics"] = {**decl["extrinsics"], "parent_frame": "torso_link"}
    assert card.dispatch("armnavi", {
        "action": "start",
        "control_interface": torso_desc,
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "camera_info": cam_info,
    })["state"] == "running"
    assert card._explicit_min_table_z is True
    assert card._config.min_table_z_m == pytest.approx(0.15)

    res = card.dispatch("armnavi", {
        "action": "config",
        "min_depth_m": 0.25,
        "max_depth_m": 2.2,
        "min_table_z_m": None,
    })
    assert res["status"] == "configured"
    assert card._scene_estimator._min_depth_m == pytest.approx(0.25)
    assert card._scene_estimator._max_depth_m == pytest.approx(2.2)
    assert card._explicit_min_table_z is False
    assert card._config.min_table_z_m == pytest.approx(-0.6)


def test_role_of_respects_data_json_format_even_when_topic_ends_with_image():
    """Explicit `format='data/json'` must never be overridden by a `/image` or `/depth` suffix,
    and retired `image/depth-z16` must be rejected loudly at start."""
    card = ArmNaviPlugin({}, executor=None)
    assert card._role_of("/custom/vop/image", "data/json") == "json"
    assert card._role_of("/custom/vop/depth", "data/json") == "json"
    assert card._role_of("/cam/depth", "image/depth-zlib") == "depth_map"
    assert card._role_of("/cam/depth", "image/depth-z16") == "retired_depth_z16"

    res = card.dispatch("armnavi", {
        "action": "start",
        "control_interface": {
            "control_interface": "motus.control/1",
            "mode": "eef_pose",
            "dof": 7,
            "frame": "base_link",
            "rate": {"expected_hz": 15.0, "max_hz": 30.0, "watchdog_ms": 500},
            "limits": {"lower": [-1.2, -1.2, -0.4, -1, -1, -1, -1], "upper": [1.2, 1.2, 1.5, 1, 1, 1, 1]},
        },
        "input_topics": ["/cam/objects", "/cam/depth", "/actucore/ik/eef_pose"],
        "input_bindings": [
            {"topic": "/cam/objects", "format": "data/json"},
            {"topic": "/cam/depth", "format": "image/depth-z16"},
            {"topic": "/actucore/ik/eef_pose", "format": "state/eef"},
        ],
        "camera_info": _camera_info_eye_to_hand(),
    })
    assert res["state"] == "error"
    assert "image/depth-z16" in res["message"]
    assert "image/depth-zlib" in res["message"]


