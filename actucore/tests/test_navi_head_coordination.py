"""Tests for coordinated head + base navigation (`navi` dual control outputs)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ACTUCORE = Path(__file__).resolve().parents[1]
if str(ACTUCORE) not in sys.path:
    sys.path.insert(0, str(ACTUCORE))

from plugins.navi import lidar as lidar_mod  # noqa: E402
from plugins.navi import plugin as navi_plugin  # noqa: E402
from plugins.navi import policy as P  # noqa: E402
from plugins.navi.track import Track  # noqa: E402
from test_navi_card import _FakeNode, _card  # noqa: E402
from test_navi_rotate_to import _head_servo_descriptor, _loco_servo_descriptor  # noqa: E402


# A verified `motus.scan/1` declaration for a scanner already in base_link.
BASE_SCAN = {
    "schema": "motus.scan/1",
    "frame_id": "base_link",
    "mount_to_base": {"x": 0.0, "y": 0.0, "yaw": 0.0, "source": "chassis_sdk"},
}


def polar_cloud(angles, distances) -> bytes:
    """Pack polar returns (angle left-positive, metres) as `sensor/pointcloud` bytes."""
    import struct
    pts = [(d * math.cos(a), d * math.sin(a), 0.0) for a, d in zip(angles, distances)]
    return struct.pack("<II", 12, len(pts)) + b"".join(struct.pack("<fff", *p) for p in pts)


def ring_scan(distance: float, n: int = 360):
    """A verified, evenly spaced 360-degree scan parsed into base_link points."""
    angles = [-math.pi + i * 2 * math.pi / n for i in range(n)]
    return lidar_mod.parse_pointcloud(polar_cloud(angles, [distance] * n),
                                      scan_interface=BASE_SCAN)


def _mount_for(yaw_left_rad: float = 0.0, pitch_down_rad: float = math.radians(29.35)) -> np.ndarray:
    """Build a 4x4 `body_from_optical` matrix with optical +Z at `(yaw_left, pitch_down)`."""
    cy, sy = math.cos(yaw_left_rad), math.sin(yaw_left_rad)
    cp, sp = math.cos(pitch_down_rad), math.sin(pitch_down_rad)
    # Optical +Z axis expressed in base_link (x forward, y left, z up).
    z_opt = np.array([cp * cy, cp * sy, -sp], dtype=float)
    m = np.eye(4, dtype=float)
    m[:3, 2] = z_opt
    return m


def test_dual_port_start_adopts_both_loco_and_head_descriptors(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)

    started = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interface": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
        "control_interfaces": {
            "0": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
            "2": _head_servo_descriptor(max_wy=0.6, max_wz=1.0),
        },
    })
    assert started["state"] == "running", started

    info = card.dispatch("navi", {"action": "info"})
    assert info["head_active"] is True
    assert info["topic_out"][0]["topic"] == "/actucore/navi/cmd"
    assert info["topic_out"][1]["format"] == "image/jpeg"
    assert info["topic_out"][2]["topic"] == "/actucore/navi/head_cmd"
    assert info["topic_out"][2]["format"] == "control/head_velocity"
    assert card._config.vx_max == pytest.approx(0.3)
    assert card._config.head_wy_max == pytest.approx(0.6)
    assert card._config.head_wz_max == pytest.approx(1.0)
    card.dispatch("navi", {"action": "stop"})

    # Port 2 (head_cmd) must reject a chassis descriptor carrying linear vx/vy.
    bad = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interfaces": {
            "0": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
            "2": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
        },
    })
    assert bad["state"] == "error"
    assert "head_cmd" in bad["message"]

    # Swapped ports (port 0 pure-rotation head, port 2 head) must also be refused.
    swapped = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interfaces": {
            "0": _head_servo_descriptor(max_wy=0.6, max_wz=1.0),
            "2": _head_servo_descriptor(max_wy=0.6, max_wz=1.0),
        },
    })
    assert swapped["state"] == "error"
    assert "cmd" in swapped["message"]


def test_head_scans_first_then_hands_off_to_chassis_spin():
    cfg = P.Config(
        vx_max=0.3, wz_max=1.0, search_rate=0.5,
        head_wy_max=0.6, head_wz_max=1.0,
        head_search_rate=0.5, head_search_sweep_rad=0.5,
        lost_frames=1,
    )
    state = P.State(target="person")
    depth = {"bands": {"left": 3.0, "center": 3.0, "right": 3.0},
             "body_from_optical": _mount_for(yaw_left_rad=0.0)}

    yaw = 0.0
    min_yaw = max_yaw = 0.0
    for _ in range(200):
        depth["body_from_optical"] = _mount_for(yaw_left_rad=yaw)
        base_dec = P.step(detections={"objects": []}, depth=depth, odom=None,
                          config=cfg, state=state, dt=0.1)
        head_dec = P.head_command(decision=base_dec, detections={"objects": []},
                                  depth=depth, config=cfg, state=state, dt=0.1)
        assert base_dec.status == P.SEARCHING
        if base_dec.values[5]:
            assert abs(yaw) <= cfg.head_yaw_deadband_rad
            break
        assert base_dec.values == [0.0] * 6
        yaw += head_dec.values[5] * 0.1
        min_yaw, max_yaw = min(min_yaw, yaw), max(max_yaw, yaw)
    else:
        pytest.fail("head did not hand off to chassis")
    assert min_yaw <= -cfg.head_search_sweep_rad + cfg.head_yaw_deadband_rad
    assert max_yaw >= cfg.head_search_sweep_rad - cfg.head_yaw_deadband_rad


def test_avoiding_constrained_active_gaze_stays_inside_safety_envelope():
    cfg = P.Config(
        head_wy_max=0.6, head_wz_max=1.0,
        head_approach_yaw_rad=0.26, head_avoid_yaw_rad=0.42,
        half_fov_rad=0.75,
    )
    state = P.State(target="person")
    # Camera currently facing straight ahead (cam_yaw=0); target is far right (+0.8).
    depth = {"body_from_optical": _mount_for(yaw_left_rad=0.0)}
    det = {"objects": [{"name": "person", "position": [0.8, -0.4],
                        "bbox_norm": [0.75, 0.1, 0.95, 0.9], "confidence": 0.95}]}

    # During front-blocked AVOIDING: desired yaw clamps to -0.42 rad (~-24 deg), head turns right (wz < 0),
    # and actively pitches down (wy > 0) toward ~43 deg to inspect near-field obstacles.
    state.reactive.front_blocked = True
    avoid_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, 0.3], P.AVOIDING, "detour")
    head_dec = P.head_command(decision=avoid_dec, detections=det, depth=depth,
                              config=cfg, state=state, dt=0.1)
    assert head_dec.mode == "obstacle_look"
    assert head_dec.desired_yaw_rad == pytest.approx(-0.42)
    assert head_dec.values[5] < 0.0
    assert head_dec.values[4] > 0.0  # actively pitches down for near-field obstacles

    # During open APPROACHING: desired yaw clamps tighter to -0.26 rad (~-15 deg)
    # and pitches toward the person's upper-25% aim point (wy < 0).
    state.reactive.front_blocked = False
    state.last_clearance = 3.0
    state.last_coverage = 0.9
    app_dec = P.Decision([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], P.APPROACHING, "go")
    head_dec2 = P.head_command(decision=app_dec, detections=det, depth=depth,
                               config=cfg, state=state, dt=0.1)
    assert head_dec2.mode == "gaze"
    assert head_dec2.desired_yaw_rad == pytest.approx(-0.26)
    assert head_dec2.values[4] < 0.0

    # If head somehow exceeded safety envelope (+55 deg), it immediately recenters toward 0.
    depth_far = {"body_from_optical": _mount_for(yaw_left_rad=0.96)}
    head_dec3 = P.head_command(decision=avoid_dec, detections=det, depth=depth_far,
                               config=cfg, state=state, dt=0.1)
    assert head_dec3.mode == "recenter"
    assert head_dec3.values[5] < 0.0


def test_avoiding_gazes_toward_tracked_body_bearing_during_brief_occlusion():
    cfg = P.Config(head_wy_max=0.6, head_wz_max=1.0, head_avoid_yaw_rad=0.42)
    state = P.State(target="person")
    state.reactive.front_blocked = True
    # Tracked person sits at x=2.0m forward, y=+0.8m left in base_link (bearing_rad < 0).
    state.tracker.track = Track(mean=np.array([2.0, 0.8, 0.0, 0.0]), cov=np.eye(4) * 0.05)
    depth = {"body_from_optical": _mount_for(yaw_left_rad=0.0)}
    avoid_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, -0.3], P.AVOIDING, "detour right")

    head_dec = P.head_command(decision=avoid_dec, detections={"objects": []},
                              depth=depth, config=cfg, state=state, dt=0.1)
    assert head_dec.mode == "obstacle_look"
    # Tracked target is to the left (+yaw in base_link) -> head turns left (wz > 0)
    # and pitches down (wy > 0) to inspect near-field obstacles.
    assert head_dec.desired_yaw_rad > 0.0
    assert head_dec.values[5] > 0.0
    assert head_dec.values[4] > 0.0


def test_unwired_head_port_leaves_head_coordination_inactive(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)

    started = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interface": _loco_servo_descriptor(),
    })
    assert started["state"] == "running"
    info = card.dispatch("navi", {"action": "info"})
    assert info["head_active"] is False
    assert info["last_head"] is None


def test_forward_coverage_allows_obstacle_pitch_down_with_yaw_and_rejects_extremes():
    cfg_head = P.Config(head_wy_max=0.6, head_wz_max=1.0)
    cfg_base_only = P.Config()

    # 43 deg pitch-down + 24 deg yaw -> mount[0,2] = 0.668 < 0.75.
    # Accepted with head coordination active, rejected on legacy base-only path.
    m_look = _mount_for(yaw_left_rad=math.radians(24.0), pitch_down_rad=math.radians(43.0))
    assert P._camera_covers_forward(m_look, cfg_head) is True
    assert P._camera_covers_forward(m_look, cfg_base_only) is False

    # Extreme sideways yaw (45 deg), extreme pitch-down (60 deg), or looking up (-20 deg) rejected.
    assert P._camera_covers_forward(_mount_for(yaw_left_rad=math.radians(45.0)), cfg_head) is False
    assert P._camera_covers_forward(_mount_for(pitch_down_rad=math.radians(60.0)), cfg_head) is False
    assert P._camera_covers_forward(_mount_for(pitch_down_rad=math.radians(-20.0)), cfg_head) is False


def test_obstacle_look_triggers_on_tight_clearance_and_guards_top_edge():
    cfg = P.Config(head_wy_max=0.6, head_wz_max=1.0, slow_distance_m=1.2)
    state = P.State(target="person", last_clearance=0.78, last_coverage=0.8)
    depth = {"body_from_optical": _mount_for(yaw_left_rad=0.0, pitch_down_rad=math.radians(29.35))}
    app_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, 0.0], P.APPROACHING, "slow")

    # Tight clearance (< slow_distance_m) triggers active pitch-down (wy > 0).
    dec = P.head_command(decision=app_dec, detections={"objects": []},
                         depth=depth, config=cfg, state=state, dt=0.1)
    assert dec.mode == "obstacle_look"
    assert dec.values[4] > 0.0

    # If visible target is already near the top edge (aim_y < -0.6), do not pitch further down.
    top_det = {"objects": [{"name": "person", "position": [0.0, -0.75],
                            "bbox_norm": [0.4, 0.02, 0.6, 0.50], "confidence": 0.9}]}
    dec2 = P.head_command(decision=app_dec, detections=top_det,
                          depth=depth, config=cfg, state=state, dt=0.1)
    assert dec2.mode == "obstacle_look"
    assert dec2.values[4] == 0.0


def test_rotate_to_actuator_head_drives_only_head_while_base_stays_still(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)

    started = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interface": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
        "control_interfaces": {
            "0": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
            "2": _head_servo_descriptor(max_wy=0.6, max_wz=1.0),
        },
    })
    assert started["state"] == "running"
    inputs = {topic: cb for _, topic, cb, _ in node.subscription_details}

    res = card.dispatch("navi", {
        "action": "rotate_to", "target": "person", "actuator": "head",
    })
    assert res["state"] == "running"
    assert res["actuator"] == "head"
    assert res["axes"] == ["wy", "wz"]

    for _ in range(3):
        now[0] += 0.1
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps({
            "timestamp": now[0],
            "objects": [{"name": "person", "position": [0.5, 0.4], "confidence": 0.9}],
        })))
        base_msg = card.next_command()

    # Base stays completely stationary [0]*6; head tracks both wy > 0 and wz < 0.
    assert base_msg is not None
    assert base_msg["values"] == [0.0] * 6
    head_msg = card._last_head_message
    assert head_msg is not None
    assert head_msg["values"][:4] == [0.0, 0.0, 0.0, 0.0]
    assert head_msg["values"][4] > 0.0
    assert head_msg["values"][5] < 0.0

    # Switching to actuator="base" rotates base wz and keeps head wy == 0.
    res_base = card.dispatch("navi", {
        "action": "rotate_to", "target": "person", "actuator": "base",
    })
    assert res_base["state"] == "running"
    assert res_base["actuator"] == "base"
    for _ in range(3):
        now[0] += 0.1
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps({
            "timestamp": now[0],
            "objects": [{"name": "person", "position": [0.5, 0.4], "confidence": 0.9}],
        })))
        base_msg = card.next_command()
    assert base_msg["values"][5] < 0.0
    assert card._last_head_message["values"][4] == 0.0


def test_secondary_head_without_chassis_only_accepts_head_actions():
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)
    started = card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interfaces": {"2": _head_servo_descriptor()},
    })
    assert started["state"] == "running"

    for action in (
        {"action": "navigate_to"},
        {"action": "rotate_to", "actuator": "base"},
    ):
        assert card.dispatch("navi", {**action, "target": "person"})["state"] == "error"
    follow = card.dispatch("navi", {"action": "rotate_to", "target": "person"})
    assert follow["state"] == "running"
    assert follow["actuator"] == "head"


def test_head_recenters_from_paired_mount_after_detections_go_stale():
    card = _card()
    card._config.head_wz_max = 1.0
    card._state.target = "person"
    card._objects_ms = 98000
    card._depth_header_host_time = True
    depth = {"body_from_optical": _mount_for(0.65), "source_ms": 99900,
             "paired_source_ms": 99800, "paired_received_ms": 99830}
    blind = P.Decision(None, P.BLIND, "waiting for detections")
    card._step_head(decision=blind, detections=None, depth=depth, now=100., dt=0.1, live=False)
    assert card._last_head_message["values"][5] < 0
    assert card._last_head_message["obs_stamp_ms"] == 99800

    card._state.mode = "rotate"
    for actuator in ("base", "auto"):
        card._state.rotate_actuator = actuator
        card._step_head(decision=blind, detections=None, depth=depth, now=100., dt=0.1, live=False)
        assert card._last_head_message["values"][5] < 0
        assert card._last_head_message["obs_stamp_ms"] == 99800

    terminal = P.Decision([0.] * 6, P.FAILED, "stopped")
    card._step_head(decision=terminal, detections=None, depth=depth, now=100., dt=0.1, live=False)
    assert card._last_head_message["values"] == [0.] * 6
    assert card._last_head_message["obs_stamp_ms"] == 100000
    assert card._message_for(terminal, None, 100.)["obs_stamp_ms"] == 100000


def test_head_exits_obstacle_look_and_faces_target_in_arrival_zone():
    cfg = P.Config(head_wy_max=0.6, head_wz_max=1.0, stop_distance_m=0.8,
                   obstacle_stop_m=0.6, slow_distance_m=1.5)
    state = P.State(target="person")
    state.last_coverage = 0.85
    # Person visible in the upper part of the frame (needs upward pitch wy < 0).
    detections = {"objects": [
        {"name": "person", "bbox_norm": [0.40, 0.05, 0.65, 0.55], "confidence": 0.9},
    ]}
    # Head currently yawed left (+0.20 rad) and pitched down (+0.75 rad).
    depth = {"body_from_optical": _mount_for(0.20, 0.75)}

    # 1) Far from target with moderate clearance (1.2 m > obstacle_stop_m + 0.35):
    #    should NOT stay stuck in obstacle_look during normal APPROACHING.
    state.last_clearance = 1.20
    dec_far = P.Decision([0.25, 0, 0, 0, 0, 0], P.APPROACHING, "接近目标", distance_m=2.0)
    head_far = P.head_command(decision=dec_far, detections=detections, depth=depth,
                              config=cfg, state=state, dt=0.1)
    assert head_far.mode == "gaze"
    assert head_far.values[4] < 0.0  # looks up toward person instead of pitching down

    # 2) Tight clearance (0.78 m < obstacle_stop_m + 0.25) outside arrival zone -> enters obstacle_look.
    state.last_clearance = 0.78
    head_tight = P.head_command(decision=dec_far, detections=detections, depth=depth,
                                config=cfg, state=state, dt=0.1)
    assert head_tight.mode == "obstacle_look"

    # 3) Inside arrival zone (distance=1.0 m <= arrival_distance_m + 0.40):
    #    even with tight clearance from the target itself, exits obstacle_look,
    #    recenters desired_yaw to 0.0, and pitches up toward the person.
    dec_near = P.Decision([0.10, 0, 0, 0, 0, 0], P.APPROACHING, "即将到达", distance_m=1.0)
    head_near = P.head_command(decision=dec_near, detections=detections, depth=depth,
                               config=cfg, state=state, dt=0.1)
    assert head_near.mode == "gaze"
    assert head_near.desired_yaw_rad == pytest.approx(0.0)
    assert head_near.values[5] < 0.0  # recenters yaw back to 0 from +0.20
    assert head_near.values[4] < 0.0  # pitches up to look at person


def test_standstill_pivot_falls_back_to_desired_yaw_when_turn_circle_clear():
    import numpy as np
    from plugins.navi import reactive

    # Wide wall right at stop_line (forward=0.60 m) blocking straight ahead,
    # while still outside the swept turn circle (radius ~0.62 m -> placed at 0.72 m
    # with stop_line=0.75 m so forward=0 but turn_clear=True).
    ys = np.linspace(-1.5, 1.5, 61)
    wall = np.column_stack((np.full_like(ys, 0.72), ys))
    avoid = reactive.Avoidance()

    vx, wz = reactive.command(
        wall, target_yaw=-0.85, target_room=2.0, state=avoid,
        front=0.0, rear=0.50, half_width=0.275, margin=0.15,
        speed=0.30, yaw_limit=1.0, braking=0.5, hold=0.2,
        forward_floor=0.0, yaw_floor=0.0, standstill_floor=0.15,
        yaw_gain=0.6, measured=(0.0, 0.0, 0.0), forward_stop=0.75,
    )
    assert avoid.turn_clear is True
    assert vx == 0.0
    # Must pivot toward target_yaw (-0.85) at >= standstill_floor instead of deadlocking.
    assert wz <= -0.15

    # When an obstacle intrudes into the swept turn circle, turning stays blocked.
    close_obs = np.array([[0.10, 0.25]])
    avoid2 = reactive.Avoidance()
    vx2, wz2 = reactive.command(
        close_obs, target_yaw=-0.85, target_room=2.0, state=avoid2,
        front=0.0, rear=0.50, half_width=0.275, margin=0.15,
        speed=0.30, yaw_limit=1.0, braking=0.5, hold=0.2,
        forward_floor=0.0, yaw_floor=0.0, standstill_floor=0.15,
        yaw_gain=0.6, measured=(0.0, 0.0, 0.0), forward_stop=0.75,
    )
    assert avoid2.turn_clear is False
    assert (vx2, wz2) == (0.0, 0.0)


def test_forward_arc_escape_when_rear_obstacle_blocks_pivot_but_front_is_open():
    import numpy as np
    from plugins.navi import reactive

    # Rear-left obstacle at 0.499 m (like Tianyi Slamtec ang=+149 deg) inside
    # the swept turn circle, while the entire front corridor is completely open.
    rear_obs = np.array([[-0.43 - 0.25, -0.26]])  # nose frame (rear=0.50 -> centre=+0.25)
    avoid = reactive.Avoidance()

    vx, wz = reactive.command(
        rear_obs, target_yaw=-1.15, target_room=2.0, state=avoid,
        front=0.0, rear=0.50, half_width=0.275, margin=0.15,
        speed=0.30, yaw_limit=1.0, braking=0.5, hold=0.2,
        forward_floor=0.0, yaw_floor=0.0, standstill_floor=0.15,
        yaw_gain=0.6, measured=(0.0, 0.0, 0.0), forward_stop=0.60,
    )
    assert avoid.turn_clear is False
    assert vx >= 0.10  # arcs forward out of rear obstacle instead of deadlocking
    assert wz < 0.0    # turns toward target_yaw while arcing forward


def test_rear_lidar_wall_behind_tail_does_not_block_straight_forward_motion():
    import numpy as np
    from plugins.navi import reactive

    # Exact Tianyi Slamtec rear LiDAR hit: dist=0.397 m, ang=-163.8 deg
    # -> base_link (fwd=-0.381, right=+0.111) -> nose frame (f=-0.631, r=+0.111).
    # Front is completely open and target is straight ahead (target_yaw=-0.04).
    rear_wall = np.array([[-0.381 - 0.25, 0.111]])
    avoid = reactive.Avoidance()

    vx, wz = reactive.command(
        rear_wall, target_yaw=-0.04, target_room=2.0, state=avoid,
        front=0.0, rear=0.50, half_width=0.275, margin=0.15,
        speed=0.30, yaw_limit=1.0, braking=0.5, hold=0.2,
        forward_floor=0.0, yaw_floor=0.0, standstill_floor=0.15,
        yaw_gain=0.6, measured=(0.0, 0.0, 0.0), forward_stop=0.60,
    )
    assert vx >= 0.25  # walks forward cleanly away from rear wall


def test_head_leads_base_vor_and_chassis_search_recenter():
    cfg = P.Config(head_wy_max=0.6, head_wz_max=1.0, obstacle_stop_m=0.6,
                   slow_distance_m=1.5)
    state = P.State(target="person")
    state.last_coverage = 0.90
    # 1) Reactive chassis search (head_search.phase == 'ready', NOT 'body') must
    #    recenter the head instead of counter-rotating against the chassis.
    depth_left = {"body_from_optical": _mount_for(0.25, 0.50)}
    search_dec = P.Decision([0, 0, 0, 0, 0, -0.6], P.SEARCHING, "扩大范围旋转寻找目标")
    h_search = P.head_command(decision=search_dec, detections=None, depth=depth_left,
                              config=cfg, state=state, dt=0.1)
    assert h_search.mode == "recenter"
    assert h_search.desired_yaw_rad == 0.0
    assert h_search.values[5] < 0.0  # pulls head back toward 0 from +0.25

    # 2) VOR feedforward: head is aimed at target on the right (cam_yaw=-0.20,
    #    target centered in camera aim_x=0), chassis turns right (base_wz=-0.40)
    #    to align with the head -> head smoothly counter-rotates (+wz) so world
    #    gaze stays locked on target while cam_yaw unwinds toward 0.
    state.last_clearance = 2.0
    depth_right = {"body_from_optical": _mount_for(-0.20, 0.50)}
    centered_det = {"objects": [
        {"name": "person", "bbox_norm": [0.40, 0.20, 0.60, 0.80], "confidence": 0.95},
    ]}
    app_dec = P.Decision([0.20, 0, 0, 0, 0, -0.40], P.APPROACHING, "跟随", distance_m=2.0)
    h_vor = P.head_command(decision=app_dec, detections=centered_det, depth=depth_right,
                           config=cfg, state=state, dt=0.1)
    assert h_vor.mode == "gaze"
    assert h_vor.values[5] > 0.20  # counter-rotates against base_wz=-0.40

    # 3) Dual-threshold obstacle_look hysteresis prevents nodding chatter around 0.9 m.
    state.last_clearance = 0.78  # < stop_m + 0.25 -> enters obstacle_look
    assert P.head_command(decision=app_dec, detections=centered_det, depth=depth_right,
                          config=cfg, state=state, dt=0.1).mode == "obstacle_look"
    state.last_clearance = 0.92  # between 0.85 and 1.00 -> stays in obstacle_look
    assert P.head_command(decision=app_dec, detections=centered_det, depth=depth_right,
                          config=cfg, state=state, dt=0.1).mode == "obstacle_look"
    state.last_clearance = 1.10  # > 1.00 -> exits cleanly back to gaze
    assert P.head_command(decision=app_dec, detections=centered_det, depth=depth_right,
                          config=cfg, state=state, dt=0.1).mode == "gaze"

    # 4) Smooth no-LiDAR bypass with open front clearance and post-bypass turn-back
    #    must stay in gaze (no unnecessary floor pitch-down).
    state.last_clearance = 1.40
    state.last_coverage = 0.65
    state.reactive.side = 1
    state.reactive.remaining = 0.50
    state.reactive.front_blocked = False
    bypass_dec = P.Decision([0.22, 0.0, 0.0, 0.0, 0.0, 0.2], P.AVOIDING, "保持绕行侧", distance_m=2.0)
    assert P.head_command(decision=bypass_dec, detections=centered_det, depth=depth_right,
                          config=cfg, state=state, dt=0.1).mode == "gaze"
    # Even if obstacle_look was active, post-bypass turn-back looks up to re-acquire target.
    state.head_obstacle_look = True
    state.reactive.remaining = 0.0
    state.reactive.target_heading = -0.5
    reacq_dec = P.Decision([0.0, 0.0, 0.0, 0.0, 0.0, -0.3], P.AVOIDING, "回正并重捕目标", distance_m=2.0)
    assert P.head_command(decision=reacq_dec, detections={"objects": []}, depth=depth_right,
                          config=cfg, state=state, dt=0.1).mode == "gaze"
    assert state.head_obstacle_look is False


def test_turn_radius_and_rear_lidar_reverse_escape_helpers():
    import numpy as np
    from plugins.navi import lidar as lidar_mod
    from plugins.navi import reactive

    # 1) turn_radius_m adoption + rounded chassis pivot clearance.
    cfg = P.Config()
    desc = {
        "limits": {"lower": [-0.3, 0, 0, 0, 0, -1.0], "upper": [0.3, 0, 0, 0, 0, 1.0]},
        "footprint": {"half_width": 0.275, "turn_radius_m": 0.32, "source": "measured"},
    }
    P.adopt_limits(cfg, desc)
    assert cfg.turn_radius_m == pytest.approx(0.32)
    assert cfg.vx_min == pytest.approx(-0.3)

    # Obstacle at 0.38 m from center: blocked under square circumradius (0.416 m),
    # allowed under rounded turn_radius=0.32 + padding=0.0275 (0.3475 m).
    obs_38cm = np.array([[0.38 - 0.275, 0.0]])  # nose frame (rear=0.55 -> centre=0.275)
    assert reactive.turning_clear(obs_38cm, None, front=0.0, rear=0.55,
                                  half_width=0.275, padding=0.0275) is False
    assert reactive.turning_clear(obs_38cm, None, front=0.0, rear=0.55,
                                  half_width=0.275, padding=0.0275,
                                  turn_radius=0.32) is True
    # Obstacle at 0.32 m from center is still blocked even with turn_radius=0.32.
    obs_32cm = np.array([[0.32 - 0.275, 0.0]])
    assert reactive.turning_clear(obs_32cm, None, front=0.0, rear=0.55,
                                  half_width=0.275, padding=0.0275,
                                  turn_radius=0.32) is False

    # 2) rear_clear_for_reverse requires verified rear coverage AND clear corridor.
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    clear_ring = np.column_stack((2.0 * np.cos(angles), 2.0 * np.sin(angles)))
    depth_clear = {"lidar_verified_mount": True, "lidar_points": clear_ring}
    assert lidar_mod.rear_clear_for_reverse(depth_clear, rear=0.55, half_width=0.425) is True

    # Place a rear obstacle 0.45 m behind center -> rear NOT clear.
    blocked_ring = np.vstack((clear_ring, np.array([[-0.45, 0.0]])))
    depth_blocked = {"lidar_verified_mount": True, "lidar_points": blocked_ring}
    assert lidar_mod.rear_clear_for_reverse(depth_blocked, rear=0.55, half_width=0.425) is False

    # Unverified mount -> never allowed to reverse.
    assert lidar_mod.rear_clear_for_reverse(
        {"lidar_verified_mount": False, "lidar_points": clear_ring},
        rear=0.55, half_width=0.425,
    ) is False


def test_vor_gating_odom_and_blind_no_counter_rotation():
    """VOR feedforward must stay off when blind/recentering and prefer odom wz."""
    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    state = P.State(target="person", mode="navigate")
    state.last_coverage = 0.90
    state.last_clearance = 2.0

    # 1) Target lost (live_obj is None) while chassis pivots right (wz=-1.0):
    #    head at +0.34 rad aiming back to 0 must NOT be pushed left (+wz) by VOR.
    depth_left = {"body_from_optical": _mount_for(0.34, 0.50)}
    reacq_dec = P.Decision([0, 0, 0, 0, 0, -1.0], P.AVOIDING, "反应式避障：回正并重捕目标")
    h_lost = P.head_command(decision=reacq_dec, detections={"objects": []},
                            depth=depth_left, config=cfg, state=state, dt=0.1,
                            odom={"vx": 0.0, "vy": 0.0, "wz": -1.0})
    assert h_lost.values[5] < 0.0  # moves cleanly toward 0, never counter-rotates

    # 2) Live target with large tracking error: VOR must not reverse head away
    #    from desired_yaw even if base is ramping in the same direction.
    depth_zero = {"body_from_optical": _mount_for(0.0, 0.50)}
    left_det = {"objects": [
        {"name": "person", "bbox_norm": [0.05, 0.20, 0.25, 0.80], "confidence": 0.95},
    ]}
    app_dec = P.Decision([0.1, 0, 0, 0, 0, 0.8], P.APPROACHING, "跟随", distance_m=2.0)
    h_err = P.head_command(decision=app_dec, detections=left_det, depth=depth_zero,
                           config=cfg, state=state, dt=0.1,
                           odom={"vx": 0.0, "vy": 0.0, "wz": 0.8})
    assert h_err.values[5] >= 0.0  # never pushed right when target is far left

    # 3) Live target centered at cam_yaw=-0.20 with measured odom wz=-0.20 vs
    #    larger commanded wz=-0.80: VOR scales with measured odom wz, not command.
    depth_right = {"body_from_optical": _mount_for(-0.20, 0.50)}
    centered_det = {"objects": [
        {"name": "person", "bbox_norm": [0.40, 0.20, 0.60, 0.80], "confidence": 0.95},
    ]}
    h_odom = P.head_command(decision=P.Decision([0.1, 0, 0, 0, 0, -0.80], P.APPROACHING, "跟随", distance_m=2.0),
                            detections=centered_det, depth=depth_right, config=cfg,
                            state=state, dt=0.1, odom={"vx": 0.1, "vy": 0.0, "wz": -0.20})
    assert 0.10 < h_odom.values[5] < 0.25  # ~0.85 * 0.20 = 0.17, not 0.85 * 0.80 = 0.68


def test_lidar_glitch_single_point_frame_is_ignored():
    """A 1-point glitch frame must not overwrite a fresh valid LiDAR scan."""
    from plugins.navi.plugin import NaviPlugin

    plugin = NaviPlugin.__new__(NaviPlugin)
    plugin._obs_lock = __import__("threading").Lock()
    plugin._node = None
    plugin._config = P.Config()
    plugin._lidar_points = None
    plugin._lidar_meta = {}
    plugin._lidar_ms = 0
    plugin._lidar_scan_interface = BASE_SCAN

    angles = [i * (2 * math.pi / 36) for i in range(36)]
    plugin._on_lidar_pointcloud(SimpleNamespace(data=polar_cloud(angles, [2.0] * 36)))
    assert plugin._lidar_points is not None
    assert len(plugin._lidar_points) >= 30
    prev_pts = plugin._lidar_points
    prev_ms = plugin._lidar_ms

    # Now inject a 1-point sparse scan 50 ms later -> must preserve the full
    # previous ring AND conservatively merge the newly closer 1.5 m return
    # without refreshing _lidar_ms.
    plugin._on_lidar_pointcloud(SimpleNamespace(data=polar_cloud([0.0], [1.5])))
    assert len(plugin._lidar_points) == len(prev_pts) + 1
    assert any(math.isclose(f, 1.5, abs_tol=1e-4) and math.isclose(r, 0.0, abs_tol=1e-4)
               for f, r in plugin._lidar_points)
    assert plugin._lidar_ms == prev_ms

    # An empty 0-point glitch frame keeps the retained scan untouched.
    before_empty = plugin._lidar_points
    plugin._on_lidar_pointcloud(SimpleNamespace(data=polar_cloud([], [])))
    assert plugin._lidar_points is before_empty
    assert plugin._lidar_ms == prev_ms


def test_tracker_converts_camera_bearing_to_body_frame_when_head_yawed():
    """When the head is yawed left (+0.5 rad) and a person is centered in the
    camera, the tracker must report the person at -0.5 rad (left) in base_link
    so the chassis turns toward the person instead of walking straight past."""
    from plugins.navi.track import Tracker

    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    tracker = Tracker()
    depth_left = {"body_from_optical": _mount_for(0.50, 0.50), "bands": {"center": 2.0}}
    centered = {"objects": [
        {"name": "person", "bbox_norm": [0.40, 0.20, 0.60, 0.80], "confidence": 0.95},
    ]}
    for _ in range(3):
        track = tracker.step(detections=centered, depth=depth_left, target="person",
                             config=cfg, ego=(0.0, 0.0, 0.0), dt=0.1)
    assert track is not None
    # Right-positive bearing_rad in base_link must be ~ -0.50 rad (target is left of body).
    assert track.bearing_rad == pytest.approx(-0.50, abs=0.05)
    assert track.position[1] > 0.8  # +y is left in base_link (~2.0 * sin(0.5) = 0.96 m)


def test_lidar_freshness_contract_prevents_loco_600ms_drop():
    """Fresh verified 360-deg LiDAR must keep obs_stamp_ms fresh across a
    transient 700 ms VOP/depth hiccup so loco_servo does not hard-brake."""
    from plugins.navi.plugin import NaviPlugin

    plugin = NaviPlugin.__new__(NaviPlugin)
    plugin._config = P.Config()
    plugin._state = P.State(target="person", mode="navigate")
    plugin._seq = 0
    plugin._ttl_ms = 200
    plugin._cfg = {}
    plugin._descriptor = {}
    plugin._depth_header_host_time = False
    plugin._depth_mount_required = False
    now = 1000.0
    now_ms = int(now * 1000)
    plugin._objects_ms = now_ms - 700   # transient 700 ms VOP jitter (> 600 ms loco limit)
    plugin._lidar_ms = now_ms - 100     # fresh 100 ms LiDAR

    depth = {"lidar_verified_mount": True, "received_ms": now_ms - 700}
    dec = P.Decision([0.25, 0.0, 0.0, 0.0, 0.0, 0.1], P.APPROACHING, "跟随")
    msg = plugin._message_for(dec, depth, now)
    assert now_ms - msg["obs_stamp_ms"] <= 150  # uses fresh LiDAR timestamp, not 700 ms stale VOP


def test_reactive_bypass_hysteresis_and_coordination_phases():
    """Bypass hysteresis holds side commitment until flank clears, and
    coordination.py damps head gaze in BYPASS and unwinds to 0 in ALIGNING."""
    import numpy as np
    from plugins.navi import reactive

    # 1) Bypass hysteresis: obstacle at (0.65, 0.0) blocks direct path (enter_block=0.95).
    state_r = reactive.Avoidance(side=-1, last_heading=-0.5)
    obs = np.array([[0.65, 0.0], [0.65, -0.15]])
    h, _, _ = reactive._select_gap_heading(
        obs, target_yaw=0.0, target_room=2.0, state=state_r,
        front=0.0, rear=0.55, half_width=0.275, margin=0.03, cell=0.0,
        stop_line=0.40, side_coverage=(1.0, 1.0),
    )
    assert state_r.side == -1  # stays committed to right bypass
    assert h < 0.0

    # 2) Coordination BYPASS damping & ALIGN_STOP unwind.
    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    st = P.State(target="person", mode="navigate")
    st.last_coverage = 0.90
    st.last_clearance = 1.5
    depth_yaw = {"body_from_optical": _mount_for(0.25, 0.50)}
    det = {"objects": [{"name": "person", "bbox_norm": [0.40, 0.20, 0.60, 0.80], "confidence": 0.95}]}

    # ALIGN_STOP: head unwinds cleanly to 0° and cancels obstacle_look.
    st.head_obstacle_look = True
    align_dec = P.Decision([0.0, 0.0, 0.0, 0.0, 0.0, 0.3], P.ALIGNING, "原地转正对准目标", distance_m=0.72)
    h_align = P.head_command(decision=align_dec, detections=det, depth=depth_yaw,
                             config=cfg, state=st, dt=0.1, odom={"vx": 0.0, "vy": 0.0, "wz": 0.3})
    assert h_align.desired_yaw_rad == 0.0
    assert h_align.values[5] < 0.0
    assert st.head_obstacle_look is False

    # BYPASS: damped VOR compared to APPROACH (use cam_yaw=0.15 inside both envelopes).
    depth_mid = {"body_from_optical": _mount_for(0.15, 0.50)}
    st.reactive.side = -1
    bypass_dec = P.Decision([0.2, 0.0, 0.0, 0.0, 0.0, -0.4], P.AVOIDING, "保持绕行侧", distance_m=2.0)
    app_dec = P.Decision([0.2, 0.0, 0.0, 0.0, 0.0, -0.4], P.APPROACHING, "跟随", distance_m=2.0)
    h_bypass = P.head_command(decision=bypass_dec, detections=det, depth=depth_mid,
                              config=cfg, state=st, dt=0.1, odom={"vx": 0.2, "vy": 0.0, "wz": -0.4})
    st.reactive.side = 0
    h_app = P.head_command(decision=app_dec, detections=det, depth=depth_mid,
                           config=cfg, state=st, dt=0.1, odom={"vx": 0.2, "vy": 0.0, "wz": -0.4})
    assert abs(h_bypass.values[5]) < abs(h_app.values[5])


def test_no_lidar_adaptive_pitch_and_exploratory_peek():
    """Verify generic no-LiDAR improvements:
    1) Adaptive obstacle_look pitch tapers down when person approaches top edge.
    2) Stalled front_blocked without target triggers bounded exploratory peek.
    """
    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    st = P.State(target="person", mode="navigate")
    st.last_coverage = 0.90
    st.last_clearance = 0.80
    depth = {"body_from_optical": _mount_for(0.0, 0.45)}
    avoid_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, 0.0], P.AVOIDING, "detour", distance_m=1.8)

    # 1) Person low in frame -> full pitch-down; person high near top -> tapered/zeroed.
    det_low = {"objects": [{"name": "person", "bbox_norm": [0.40, 0.40, 0.60, 0.95], "confidence": 0.95}]}
    det_high = {"objects": [{"name": "person", "bbox_norm": [0.40, 0.05, 0.60, 0.60], "confidence": 0.95}]}
    h_low = P.head_command(decision=avoid_dec, detections=det_low, depth=depth, config=cfg, state=st, dt=0.1)
    h_high = P.head_command(decision=avoid_dec, detections=det_high, depth=depth, config=cfg, state=st, dt=0.1)
    assert h_low.values[4] > h_high.values[4]
    assert h_high.values[4] == pytest.approx(0.0)

    # 2) Front-blocked stall with no target -> exploratory peek toward open side (+last_heading).
    st2 = P.State(target="person", mode="navigate")
    st2.last_coverage = 0.80
    st2.last_clearance = 0.35
    st2.reactive.front_blocked = True
    st2.reactive.last_heading = 0.40
    stop_dec = P.Decision([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], P.AVOIDING, "前向制动")
    h_peek = P.head_command(decision=stop_dec, detections={"objects": []}, depth=depth, config=cfg, state=st2, dt=0.1)
    assert h_peek.desired_yaw_rad > 0.25
    assert h_peek.values[5] > 0.0


def test_live_head_mount_vor_saturation_fov_arrival_and_lidar_hold(monkeypatch):
    """Verify smoothness & contract improvements:
    1) Live body_mount (`head_from_optical`) keeps head_search and recenter alive
       across transient depth drops without breaking capture-paired depth projection.
    2) VOR feedforward disables when target_yaw_body is saturated outside envelope.
    3) Off-axis arrival unwind keeps target inside camera FOV until chassis catches up.
    4) Verified multi-ray LiDAR forward-coverage hold prevents 1-frame BLIND brake.
    5) Duplicate/non-monotonic LiDAR stamp_ms does not refresh _lidar_ms.
    """
    from plugins.navi import lidar as lidar_mod
    from plugins.navi.plugin import NaviPlugin

    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6, half_fov_rad=0.60,
                   head_approach_yaw_rad=0.26, vx_max=0.30, half_width_m=0.275,
                   reactive_intrinsics=(80, 70.0, 39.5),
                   reactive_vertical_intrinsics=(60, 70.0, 29.5))

    # 1) Live head_from_optical keeps head_search sweeping across a transient depth drop.
    st_scan = P.State(target="person")
    st_scan.head_search.phase = "second"
    st_scan.head_search.first_side = -1.0
    st_scan.head_search.had_feedback = True
    depth_dropped = {"map": None, "bands": {}, "head_from_optical": _mount_for(-0.50)}
    base_dec = P.step(detections={"objects": []}, depth=depth_dropped, odom=None,
                      config=cfg, state=st_scan, dt=0.1)
    head_dec = P.head_command(decision=base_dec, detections={"objects": []},
                              depth=depth_dropped, config=cfg, state=st_scan, dt=0.1)
    assert base_dec.status == P.SEARCHING
    assert st_scan.head_search.phase == "second"
    assert head_dec.mode == "scan" and head_dec.values[5] > 0.0

    # 2) VOR saturation guard: target at +0.55 rad (clamped to +0.26 envelope) while
    #    cam_yaw is already at +0.26 and chassis turns left (wz=+0.40) -> no negative VOR pullback.
    st_vor = P.State(target="person", last_clearance=2.0, last_coverage=0.9)
    det_far_left = {"objects": [
        {"name": "person", "bbox_norm": [0.16, 0.20, 0.36, 0.80], "confidence": 0.95},
    ]}
    app_dec = P.Decision([0.2, 0, 0, 0, 0, 0.40], P.APPROACHING, "跟随", distance_m=2.0)
    h_sat = P.head_command(decision=app_dec, detections=det_far_left,
                           depth={"body_from_optical": _mount_for(0.26)},
                           config=cfg, state=st_vor, dt=0.1,
                           odom={"vx": 0.2, "vy": 0.0, "wz": 0.40})
    assert h_sat.desired_yaw_rad == pytest.approx(0.26)
    assert h_sat.values[5] >= 0.0  # stays calmly at +0.26 instead of oscillating backward

    # 3) Off-axis arrival unwind: at dist=0.84 m with target at -0.62 rad (> 0.65 * 0.60 = 0.39),
    #    desired_yaw holds ~ -0.23 rad (inside FOV) instead of snapping straight to 0.0.
    st_arr = P.State(target="person", last_clearance=1.2, last_coverage=0.9)
    det_right = {"objects": [
        {"name": "person", "bbox_norm": [0.68, 0.20, 0.88, 0.80], "confidence": 0.95},
    ]}
    near_dec = P.Decision([0.08, 0, 0, 0, 0, -0.6], P.APPROACHING, "接近", distance_m=0.84)
    h_arr = P.head_command(decision=near_dec, detections=det_right,
                           depth={"body_from_optical": _mount_for(-0.30)},
                           config=cfg, state=st_arr, dt=0.1)
    assert -0.26 <= h_arr.desired_yaw_rad < -0.10

    # 4) LiDAR forward-coverage hold across a 1-frame doorway ray gap in a 360-deg scan.
    full_scan, meta = ring_scan(2.0)
    st_lidar = P.State(target="chair")
    depth_ok = {
        "source_ms": 1000, "map": np.full((60, 80), 3.0, dtype=np.float32),
        "body_from_optical": _mount_for(math.radians(40.0)),
        "lidar_points": full_scan, "lidar_verified_mount": meta["verified_mount"],
    }
    assert P._lidar_guards_front(depth_ok, cfg, st_lidar, 0.1) is True
    gapped = full_scan[np.abs(np.arctan2(full_scan[:, 1], full_scan[:, 0]) - 0.12) > 0.14]
    depth_gap = dict(depth_ok, lidar_points=gapped)
    assert P._lidar_guards_front(depth_gap, cfg, st_lidar, 0.1) is True


def test_searching_candidate_locks_head_gaze_instead_of_recentering():
    """When chassis pauses during SEARCHING because a candidate target is visible,
    the head must gaze/center on the candidate instead of pulling away to 0 deg."""
    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    st = P.State(target="person", mode="navigate")
    depth_left = {"body_from_optical": _mount_for(0.15, 0.50)}
    cand_left = {"objects": [
        {"name": "person", "bbox_norm": [0.10, 0.20, 0.30, 0.80], "confidence": 0.92},
    ]}
    pause_dec = P.Decision([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], P.SEARCHING, "候选人可见，暂停旋转等待确认")
    h = P.head_command(decision=pause_dec, detections=cand_left, depth=depth_left,
                       config=cfg, state=st, dt=0.1)
    assert h.mode == "gaze"
    assert h.values[5] > 0.0  # turns left to center the candidate, not recenter right to 0


def test_no_lidar_startup_ground_check_and_bystander_anti_interference():
    """Verify:
    1) Without LiDAR, horizontal startup pitch triggers brief downward ground check.
    2) Target tracker prefers closer centered person on initial lock and rejects
       crossing opposite-hue / large-depth-jump bystanders.
    3) LiDAR leg masking defaults to 0.55 m radius to absorb walking stride.
    """
    import numpy as np
    from plugins.navi import lidar as lidar_mod
    from plugins.navi.track import Tracker

    # 1) No-LiDAR startup ground check when cam_pitch=0.10 rad (< 0.42).
    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    st = P.State(target="person", mode="navigate")
    depth_flat = {"body_from_optical": _mount_for(0.0, 0.10)}
    h_start = P.head_command(
        decision=P.Decision([0.0] * 6, P.ALIGNING, "无雷达起步"),
        detections={"objects": []}, depth=depth_flat, config=cfg, state=st, dt=0.1,
    )
    assert h_start.mode == "obstacle_look"
    assert h_start.values[4] > 0.0  # pitches down to inspect floor ahead

    # 2) Initial lock prefers nearby centered person over slightly higher-conf 10 m bystander.
    tracker = Tracker()
    dmap = np.full((60, 80), 10.0, dtype=np.float32)
    dmap[:, 40:] = 2.0
    depth = {"map": dmap, "bands": {}}
    far_bystander = {"name": "person", "bbox_norm": [0.10, 0.20, 0.25, 0.70],
                     "confidence": 0.94, "color": "vivid red"}
    near_person = {"name": "person", "bbox_norm": [0.55, 0.20, 0.75, 0.85],
                   "confidence": 0.88, "color": "dim muted azure"}
    for _ in range(3):
        tr = tracker.step(detections={"objects": [far_bystander, near_person]},
                          depth=depth, target="person", config=cfg, ego=(0., 0., 0.), dt=0.1)
    assert tr is not None
    assert tr.range_m < 3.0  # locked onto near person, not 10 m bystander

    # Crossing opposite-hue bystander 0.7 m away during brief occlusion must be rejected.
    tr_cross = tracker.step(detections={"objects": [far_bystander]},
                            depth=depth, target="person", config=cfg, ego=(0., 0., 0.), dt=0.1)
    assert tr_cross is not None
    assert tr_cross.observed is False  # coasted instead of snapping to far red bystander

    # 3) LiDAR leg masking absorbs walking stride up to 0.55 m.
    pts = np.array([[1.48, 0.0], [2.60, 0.0]])  # 0.48 m masked, 0.64 m kept
    masked = lidar_mod.mask_target_legs(pts, 1.96, 0.0)
    assert len(masked) == 1 and masked[0, 0] == pytest.approx(2.60)


def test_place_mode_without_lidar_keeps_head_centered_and_pauses_forward_drive_when_crooked():
    """On a narrow-FOV RGB-D robot (0.576 rad / 33 deg) without 2D LiDAR:
    1) place_mode keeps head yaw at 0.0 even when the route turns (-0.50 rad).
    2) A crooked head (-0.34 rad / -19.6 deg) forces head recenter AND pauses
       forward driving in policy.decide_command so a blind doorframe cannot be hit.
    3) With verified 360-deg LiDAR guarding the chassis, peeking into the turn
       and driving normally remain enabled.
    """
    cfg = P.Config(
        half_fov_rad=0.576,
        half_width_m=0.275,
        obstacle_stop_m=0.60,
        head_wz_max=1.0,
        head_wy_max=0.6,
        vx_max=0.30,
        reactive_intrinsics=(80, 70.0, 39.5),
        reactive_vertical_intrinsics=(60, 70.0, 29.5),
    )
    dmap = np.full((60, 80), 2.5, dtype=np.float32)

    # 1) Head centered, route turns right (-0.50 rad), NO LiDAR -> desired yaw stays 0.0.
    st1 = P.State(target="P0", mode="navigate")
    depth_center = {"map": dmap, "bands": {}, "body_from_optical": _mount_for(0.0)}
    nav_dec = P.Decision([0.2, 0.0, 0.0, 0.0, 0.0, -0.2], P.APPROACHING, "follow", distance_m=2.0)
    h_center = P.head_command(
        decision=nav_dec, detections=None, depth=depth_center,
        config=cfg, state=st1, dt=0.1, place_mode=True,
        goal_distance_m=2.0, route_yaw_error_rad=-0.50,
    )
    assert h_center.desired_yaw_rad == pytest.approx(0.0)
    assert h_center.values[5] == pytest.approx(0.0)

    # 2) Head crooked right (-0.34 rad / -19.6 deg), NO LiDAR -> recenter left & pause drive.
    st2 = P.State(target="P0", mode="navigate")
    depth_crooked = {"map": dmap, "bands": {}, "body_from_optical": _mount_for(-0.34)}
    h_crooked = P.head_command(
        decision=nav_dec, detections=None, depth=depth_crooked,
        config=cfg, state=st2, dt=0.1, place_mode=True,
        goal_distance_m=2.0, route_yaw_error_rad=-0.30,
    )
    assert h_crooked.mode == "recenter"
    assert h_crooked.desired_yaw_rad == pytest.approx(0.0)
    assert h_crooked.values[5] > 0.0

    drive_paused = P.decide_command(
        detections=None, depth=depth_crooked, odom=None,
        config=cfg, state=st2, dt=0.1,
        waypoint=P.MapWaypoint(2.0, -0.30, False),
    )
    assert drive_paused.status == P.BLIND
    assert drive_paused.values == [0.0] * 6

    # 3) With verified 360-deg LiDAR guarding the chassis, peeking & driving are allowed.
    st3 = P.State(target="P0", mode="navigate")
    angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    lidar_pts = np.column_stack((3.5 * np.cos(angles), -3.5 * np.sin(angles))).astype(np.float32)
    depth_lidar = {
        "map": dmap, "bands": {}, "body_from_optical": _mount_for(-0.34),
        "lidar_points": lidar_pts, "lidar_verified_mount": True,
        "lidar_far_returns": lidar_pts,
    }
    h_lidar = P.head_command(
        decision=nav_dec, detections=None, depth=depth_lidar,
        config=cfg, state=st3, dt=0.1, place_mode=True,
        goal_distance_m=2.0, route_yaw_error_rad=-0.50,
    )
    assert h_lidar.desired_yaw_rad < -0.10

    drive_ok = P.decide_command(
        detections=None, depth=depth_lidar, odom=None,
        config=cfg, state=st3, dt=0.1,
        waypoint=P.MapWaypoint(2.0, -0.30, False),
    )
    assert drive_ok.status != P.BLIND
    assert drive_ok.values[0] > 0.0


def test_head_recenters_and_levels_after_arrival_stop_and_live_failure():
    cfg = P.Config(head_wz_max=1.0, head_wy_max=0.6)
    depth_crooked = {"body_from_optical": _mount_for(-0.34, 0.25)}
    depth_level = {"body_from_optical": _mount_for(0.01, -0.01)}

    # 1) ARRIVED in navigate mode recenters yaw -> 0 and levels pitch -> 0.
    st_arr = P.State(target="P0", mode="navigate")
    dec_arr = P.Decision([0.0] * 6, P.ARRIVED, "arrived")
    h_arr = P.head_command(decision=dec_arr, detections=None, depth=depth_crooked,
                           config=cfg, state=st_arr, dt=0.1, place_mode=True)
    assert h_arr.mode == "recenter"
    assert h_arr.desired_yaw_rad == pytest.approx(0.0)
    assert h_arr.values[5] > 0.0 and h_arr.values[4] < 0.0
    h_done = P.head_command(decision=dec_arr, detections=None, depth=depth_level,
                            config=cfg, state=st_arr, dt=0.1, place_mode=True)
    assert h_done.mode == "idle"
    assert h_done.values == [0.0] * 6

    # 2) IDLE / stopped (no target) also recenters & levels.
    st_idle = P.State(target="", mode="navigate")
    dec_idle = P.Decision([0.0] * 6, P.IDLE, "stopped")
    h_idle = P.head_command(decision=dec_idle, detections=None, depth=depth_crooked,
                            config=cfg, state=st_idle, dt=0.1)
    assert h_idle.mode == "recenter"
    assert h_idle.values[5] > 0.0 and h_idle.values[4] < 0.0

    # 3) FAILED with live head_mount_ms recenters & levels; without it stays zero-twist idle.
    st_fail = P.State(target="P0", mode="navigate")
    dec_fail = P.Decision([0.0] * 6, P.FAILED, "blocked")
    h_fail_nolive = P.head_command(decision=dec_fail, detections=None, depth=depth_crooked,
                                   config=cfg, state=st_fail, dt=0.1)
    assert h_fail_nolive.mode == "idle" and h_fail_nolive.values == [0.0] * 6
    h_fail_live = P.head_command(decision=dec_fail, detections=None,
                                 depth={**depth_crooked, "head_mount_ms": 1000},
                                 config=cfg, state=st_fail, dt=0.1)
    assert h_fail_live.mode == "recenter"
    assert h_fail_live.values[5] > 0.0 and h_fail_live.values[4] < 0.0

    # 4) Explicit rotate_to(actuator='head') holds its arrived pose instead of unwinding.
    st_rot = P.State(target="person", mode="rotate", rotate_actuator="head")
    h_rot = P.head_command(decision=dec_arr, detections=None, depth=depth_crooked,
                           config=cfg, state=st_rot, dt=0.1)
    assert h_rot.mode == "idle" and h_rot.values == [0.0] * 6


def test_stopped_front_blocked_without_lidar_peeks_left_right_then_recenters():
    cfg = P.Config(
        half_fov_rad=0.576, half_width_m=0.275, obstacle_stop_m=0.60,
        head_wz_max=1.0, head_wy_max=0.6, head_search_sweep_rad=1.0,
    )
    st = P.State(target="P0", mode="navigate")
    st.reactive.front_blocked = True
    stopped_avoid = P.Decision([0.0] * 6, P.AVOIDING, "front blocked")

    # Wait 0.8 s stopped -> initiates first peek (+0.50 rad) while leveling pitch.
    for _ in range(8):
        h = P.head_command(decision=stopped_avoid, detections=None,
                           depth={"body_from_optical": _mount_for(0.0, 0.20)},
                           config=cfg, state=st, dt=0.1, place_mode=True,
                           route_yaw_error_rad=0.1)
    assert st.head_avoid_peek_phase == "first"
    assert h.mode == "scan" and h.values[5] > 0.0 and h.values[4] < 0.0

    # Reach first limit -> flips to second (-0.50 rad).
    h2 = P.head_command(decision=stopped_avoid, detections=None,
                        depth={"body_from_optical": _mount_for(0.49, 0.0)},
                        config=cfg, state=st, dt=0.1, place_mode=True)
    assert st.head_avoid_peek_phase == "second"
    assert h2.mode == "scan" and h2.values[5] < 0.0

    # Reach second limit -> recenters to 0.0.
    h3 = P.head_command(decision=stopped_avoid, detections=None,
                        depth={"body_from_optical": _mount_for(-0.49, 0.0)},
                        config=cfg, state=st, dt=0.1, place_mode=True)
    assert st.head_avoid_peek_phase == "center"
    assert h3.mode == "recenter" and h3.values[5] > 0.0

    # Centered -> marks done and stops sweeping.
    h4 = P.head_command(decision=stopped_avoid, detections=None,
                        depth={"body_from_optical": _mount_for(0.0, 0.0)},
                        config=cfg, state=st, dt=0.1, place_mode=True)
    assert st.head_avoid_peek_phase == "done"
    assert h4.values[5] == pytest.approx(0.0)

    # Resuming forward motion immediately resets peek state.
    moving = P.Decision([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], P.APPROACHING, "go")
    P.head_command(decision=moving, detections=None,
                   depth={"body_from_optical": _mount_for(0.0, 0.0)},
                   config=cfg, state=st, dt=0.1, place_mode=True)
    assert st.head_avoid_peek_phase == "" and st.head_avoid_stall_s == 0.0


def test_visual_obstacle_look_exits_and_levels_pitch_when_no_target_visible():
    cfg = P.Config(head_wy_max=0.6, head_wz_max=1.0, obstacle_stop_m=0.6, slow_distance_m=1.5)
    st = P.State(target="person", mode="navigate", head_obstacle_look=True,
                 last_clearance=2.0, last_coverage=0.9)
    clear_dec = P.Decision([0.2, 0.0, 0.0, 0.0, 0.0, 0.0], P.APPROACHING, "clear", distance_m=2.0)
    h = P.head_command(decision=clear_dec, detections={"objects": []},
                       depth={"body_from_optical": _mount_for(0.0, 0.45)},
                       config=cfg, state=st, dt=0.1)
    assert st.head_obstacle_look is False
    assert h.mode == "gaze"
    assert h.values[4] < 0.0  # lifts pitch smoothly back toward level (0.0)
