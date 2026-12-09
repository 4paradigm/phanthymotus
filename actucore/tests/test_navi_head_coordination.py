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

from plugins.navi import plugin as navi_plugin  # noqa: E402
from plugins.navi import policy as P  # noqa: E402
from plugins.navi.track import Track  # noqa: E402
from test_navi_card import _FakeNode, _card  # noqa: E402
from test_navi_rotate_to import _head_servo_descriptor, _loco_servo_descriptor  # noqa: E402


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
    assert info["topic_out"][2]["format"] == "control/velocity"
    assert card._config.vx_max == pytest.approx(0.3)
    assert card._config.head_wy_max == pytest.approx(0.6)
    assert card._config.head_wz_max == pytest.approx(1.0)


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

    # Phase A: head scans left & right while chassis holds still.
    head_signs = []
    for _ in range(25):
        base_dec = P.step(detections={"objects": []}, depth=depth, odom=None,
                          config=cfg, state=state, dt=0.1)
        head_dec = P.head_command(decision=base_dec, detections={"objects": []},
                                  depth=depth, config=cfg, state=state, dt=0.1)
        if not state.head_scan_done:
            assert base_dec.status == P.SEARCHING
            assert base_dec.values == [0.0] * 6
            assert head_dec.mode == "scan"
            head_signs.append(1 if head_dec.values[5] > 0 else -1)
        else:
            break
    assert state.head_scan_done is True
    assert -1 in head_signs and 1 in head_signs

    # Phase B: after head scan completes, head recenters and chassis spins.
    depth_off = {"bands": {"left": 3.0, "center": 3.0, "right": 3.0},
                 "body_from_optical": _mount_for(yaw_left_rad=0.5)}
    base_dec = P.step(detections={"objects": []}, depth=depth_off, odom=None,
                      config=cfg, state=state, dt=0.1)
    head_dec = P.head_command(decision=base_dec, detections={"objects": []},
                              depth=depth_off, config=cfg, state=state, dt=0.1)
    assert base_dec.status == P.SEARCHING
    assert abs(base_dec.values[5]) > 0.0
    assert head_dec.mode == "recenter"
    assert head_dec.values[5] < 0.0  # recenter from +0.5 rad back toward 0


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

    # During AVOIDING: desired yaw clamps to -0.42 rad (~-24 deg), head turns right (wz < 0),
    # and actively pitches down (wy > 0) toward ~43 deg to inspect near-field obstacles.
    avoid_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, 0.3], P.AVOIDING, "detour")
    head_dec = P.head_command(decision=avoid_dec, detections=det, depth=depth,
                              config=cfg, state=state, dt=0.1)
    assert head_dec.mode == "obstacle_look"
    assert head_dec.desired_yaw_rad == pytest.approx(-0.42)
    assert head_dec.values[5] < 0.0
    assert head_dec.values[4] > 0.0  # actively pitches down for near-field obstacles

    # During open APPROACHING: desired yaw clamps tighter to -0.26 rad (~-15 deg)
    # and pitches toward the person's upper-25% aim point (wy < 0).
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
    state = P.State(target="person", last_clearance=0.9, last_coverage=0.8)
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
