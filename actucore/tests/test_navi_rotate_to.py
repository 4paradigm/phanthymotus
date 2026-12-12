"""Tests for navi's rotation-only follow action (`rotate_to`).

Covers both downstream contracts:
- `head_servo` (wy + wz, vx=vy=0, VOP-only without depth)
- `loco_servo` (vx + wz, wy=0, chassis yaw-only rotation)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ACTUCORE = Path(__file__).resolve().parents[1]
if str(ACTUCORE) not in sys.path:
    sys.path.insert(0, str(ACTUCORE))

from plugins.navi import camera as camera_mod  # noqa: E402
from plugins.navi import plugin as navi_plugin  # noqa: E402
from plugins.navi import policy as P  # noqa: E402
from plugins.navi import view as view_mod  # noqa: E402
from test_navi_card import _FakeNode, _card  # noqa: E402


def _head_servo_descriptor(max_wy=0.6, max_wz=1.0):
    return {
        "control_interface": "motus.control/1",
        "mode": "twist",
        "dof": 6,
        "joint_names": ["vx", "vy", "vz", "wx", "wy", "wz"],
        "frame": "head_link",
        "units": {"linear": "m/s", "angular": "rad/s", "time": "s"},
        "limits": {
            "lower": [0.0, 0.0, 0.0, 0.0, -max_wy, -max_wz],
            "upper": [0.0, 0.0, 0.0, 0.0, max_wy, max_wz],
            "min_magnitude": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "groups": [{"name": "head", "offset": 0, "count": 6,
                    "unit": "rad/s", "resource": "head"}],
        "rate": {"max_hz": 30, "expected_hz": 15, "watchdog_ms": 500,
                 "max_obs_age_ms": 600},
    }


def _loco_servo_descriptor(max_vx=0.3, max_wz=1.0, min_wz=0.15):
    return {
        "control_interface": "motus.control/1",
        "mode": "twist",
        "dof": 6,
        "joint_names": ["vx", "vy", "vz", "wx", "wy", "wz"],
        "frame": "base_link",
        "units": {"linear": "m/s", "angular": "rad/s", "time": "s"},
        "limits": {
            "lower": [-max_vx, 0.0, 0.0, 0.0, 0.0, -max_wz],
            "upper": [max_vx, 0.0, 0.0, 0.0, 0.0, max_wz],
            "min_magnitude": [0.0, 0.0, 0.0, 0.0, 0.0, min_wz],
            "min_magnitude_moving": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "groups": [{"name": "base", "offset": 0, "count": 6,
                    "unit": "m/s", "resource": "base"}],
        "rate": {"max_hz": 20, "expected_hz": 10, "watchdog_ms": 500,
                 "max_obs_age_ms": 600},
    }


def _start_card(monkeypatch, *, topics, descriptor):
    now = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)
    started = card.dispatch("navi", {
        "action": "start",
        "input_topics": topics,
        "control_interface": descriptor,
    })
    assert started["state"] == "running", started
    inputs = {topic: cb for _, topic, cb, _ in node.subscription_details}
    return card, inputs, now


def test_head_servo_starts_without_depth_and_refuses_navigate_to(monkeypatch):
    card, _, _ = _start_card(
        monkeypatch,
        topics=["/cam/objects"],
        descriptor=_head_servo_descriptor(),
    )
    info = card.dispatch("navi", {"action": "info"})
    assert info["config"]["vx_max"] == 0.0
    assert info["config"]["vy_max"] == 0.0
    assert info["config"]["wy_max"] == pytest.approx(0.6)
    assert info["config"]["wz_max"] == pytest.approx(1.0)

    nav = card.dispatch("navi", {"action": "navigate_to", "target": "person"})
    assert nav["state"] == "error"
    assert "rotate_to" in nav["message"]


def test_head_servo_rotate_to_tracks_pitch_and_yaw_continuously(monkeypatch):
    card, inputs, now = _start_card(
        monkeypatch,
        topics=["/cam/objects"],
        descriptor=_head_servo_descriptor(max_wy=0.6, max_wz=1.0),
    )
    res = card.dispatch("navi", {"action": "rotate_to", "target": "person"})
    assert res["state"] == "running"
    assert res["mode"] == "rotate"
    assert res["continuous"] is True
    assert res["axes"] == ["wy", "wz"]
    assert "action_id" not in res

    def send_and_step(pos, dt=0.1):
        now[0] += dt
        payload = {"timestamp": now[0], "objects": [
            {"name": "person", "position": pos, "confidence": 0.9},
        ]}
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps(payload)))
        return card.next_command()

    # Confirm over 3 frames (target to the right & below center -> wz < 0, wy > 0).
    for _ in range(3):
        msg = send_and_step([0.5, 0.4])
    assert msg is not None
    vx, vy, vz, wx, wy, wz = msg["values"]
    assert (vx, vy, vz, wx) == (0.0, 0.0, 0.0, 0.0)
    assert wy > 0.0
    assert wz < 0.0

    # Target moves to upper-left -> wz > 0, wy < 0.
    msg = send_and_step([-0.5, -0.4])
    assert msg["values"][4] < 0.0
    assert msg["values"][5] > 0.0

    # Target centered -> zero velocity, stays alive well past idle_timeout_s.
    for _ in range(150):
        msg = send_and_step([0.0, 0.0], dt=0.1)
    assert msg is not None
    assert msg["values"] == [0.0] * 6
    assert card._last_decision.status == P.ALIGNING

    # Target moves again -> resumes tracking immediately.
    msg = send_and_step([0.4, -0.3])
    assert msg["values"][4] < 0.0
    assert msg["values"][5] < 0.0


def test_head_servo_rotate_to_one_shot_completes_on_center(monkeypatch):
    card, inputs, now = _start_card(
        monkeypatch,
        topics=["/cam/objects"],
        descriptor=_head_servo_descriptor(),
    )
    res = card.dispatch("navi", {
        "action": "rotate_to", "target": "person", "continuous": False,
    })
    assert res["state"] == "running"
    assert res["continuous"] is False
    assert res["action_id"].startswith("navi_")

    for _ in range(3):
        now[0] += 0.1
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps({
            "timestamp": now[0],
            "objects": [{"name": "person", "position": [0.02, -0.02], "confidence": 0.95}],
        })))
        msg = card.next_command()
    assert msg is not None
    assert msg["values"] == [0.0] * 6
    assert card._last_decision.status == P.ARRIVED


def test_loco_servo_rotate_to_drives_only_wz_with_deadband(monkeypatch):
    card, inputs, now = _start_card(
        monkeypatch,
        topics=["/cam/objects", "/cam/visual_depth_summary"],
        descriptor=_loco_servo_descriptor(max_vx=0.3, max_wz=1.0, min_wz=0.15),
    )
    res = card.dispatch("navi", {"action": "rotate_to", "target": "person"})
    assert res["state"] == "running"
    assert res["axes"] == ["wz"]

    # Target is right and far below center: wy MUST stay 0.0, vx/vy MUST stay 0.0.
    for _ in range(3):
        now[0] += 0.1
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps({
            "timestamp": now[0],
            "objects": [{"name": "person", "position": [0.2, 0.8], "confidence": 0.9}],
        })))
        msg = card.next_command()
    assert msg is not None
    vx, vy, vz, wx, wy, wz = msg["values"]
    assert (vx, vy, vz, wx, wy) == (0.0, 0.0, 0.0, 0.0, 0.0)
    # 0.6 * 0.2 = 0.12 < min_wz (0.15) -> lifted to -0.15 so chassis turns reliably.
    assert wz == pytest.approx(-0.15)


def test_loco_servo_rotate_to_one_shot_searches_and_fails_after_full_turn(monkeypatch):
    card, inputs, now = _start_card(
        monkeypatch,
        topics=["/cam/objects", "/cam/visual_depth_summary"],
        descriptor=_loco_servo_descriptor(max_vx=0.3, max_wz=1.0, min_wz=0.15),
    )
    res = card.dispatch("navi", {
        "action": "rotate_to", "target": "chair", "continuous": False,
    })
    assert res["search"] is True
    assert res["action_id"].startswith("navi_")

    # Feed empty detections until full sweep completes.
    saw_search = False
    for _ in range(150):
        now[0] += 0.1
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps({
            "timestamp": now[0], "objects": [],
        })))
        msg = card.next_command()
        if card._last_decision.status == P.SEARCHING:
            saw_search = True
            assert msg["values"][:5] == [0.0, 0.0, 0.0, 0.0, 0.0]
            assert abs(msg["values"][5]) > 0.0
        if card._last_decision.status == P.FAILED:
            break
    assert saw_search
    assert card._last_decision.status == P.FAILED


def test_camera_half_vfov():
    decl = {
        "schema": "motus.camera/1",
        "width": 640, "height": 480,
        "K": [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
    }
    vfov, source = camera_mod.half_vfov(decl)
    assert source == "derived-from-K"
    assert vfov == pytest.approx(0.3805, abs=1e-3)


def test_view_render_with_pitch():
    pytest.importorskip("cv2")
    cfg = P.Config(wy_max=0.6, wz_max=1.0)
    decision = P.Decision([0.0, 0.0, 0.0, 0.0, 0.3, -0.4], P.ALIGNING, "rotate")
    frame = view_mod.render(
        depth_m=None, decision=decision, track=None, box=None,
        clearance=None, coverage=0.0, config=cfg,
    )
    assert frame.shape == (480, 640, 3)


def test_rotate_to_picks_nearest_target_with_depth_and_hysteresis():
    import numpy as np

    cfg = P.Config(wy_max=0.6, wz_max=1.0, rotate_switch_margin_m=0.35, rotate_switch_hits=3)
    state = P.State(target="person", mode="rotate", rotate_continuous=True)

    # Depth map: left half is 3.0 m (far person), right half is 1.5 m (near person).
    depth_map = np.full((100, 100), 3.0, dtype=np.float32)
    depth_map[:, 55:] = 1.5
    depth = {"map": depth_map}

    far_person = {"name": "person", "position": [-0.5, 0.0],
                  "bbox_norm": [0.10, 0.10, 0.40, 0.90], "confidence": 0.95}
    near_person = {"name": "person", "position": [0.5, 0.0],
                   "bbox_norm": [0.60, 0.10, 0.90, 0.90], "confidence": 0.80}

    # Acquisition picks near_person (1.5 m) despite far_person having higher confidence.
    for _ in range(3):
        dec = P.step(detections={"objects": [far_person, near_person]},
                     depth=depth, odom=None, config=cfg, state=state, dt=0.1)
    assert dec.distance_m == pytest.approx(1.5, abs=0.05)
    assert dec.bearing > 0.0  # right side (near_person)
    assert dec.values[5] < 0.0  # turn right

    # Now left person walks even closer (1.0 m, >0.35 m closer than 1.5 m):
    # holds lock for 2 frames, then switches on the 3rd consecutive frame.
    depth_map[:, :45] = 1.0
    for _ in range(2):
        dec = P.step(detections={"objects": [far_person, near_person]},
                     depth=depth, odom=None, config=cfg, state=state, dt=0.1)
        assert dec.bearing > 0.0  # still locked to right person
    dec = P.step(detections={"objects": [far_person, near_person]},
                 depth=depth, odom=None, config=cfg, state=state, dt=0.1)
    assert dec.bearing < 0.0  # switched to closer left person
    assert dec.distance_m == pytest.approx(1.0, abs=0.05)


def test_head_servo_ping_pong_scan_reverses_direction_when_target_missing():
    cfg = P.Config(wy_max=0.6, wz_max=1.0, head_search_rate=0.5, head_search_sweep_rad=0.5)
    state = P.State(target="person", mode="rotate", rotate_continuous=True, rotate_search=True)

    signs = []
    for _ in range(25):
        dec = P.step(detections={"objects": []}, depth=None, odom=None,
                     config=cfg, state=state, dt=0.1)
        assert dec.status == P.SEARCHING
        assert dec.values[:5] == [0.0, 0.0, 0.0, 0.0, 0.0]
        assert abs(dec.values[5]) == pytest.approx(0.5)
        signs.append(1 if dec.values[5] > 0 else -1)
    # Must sweep one way, then reverse to the opposite direction.
    assert -1 in signs and 1 in signs


def test_person_aim_point_uses_upper_quarter_of_bbox_while_objects_use_center():
    # Full-body person box y in [0.1, 0.9] -> center is 0.5 (pitch=0.0),
    # upper 25% is 0.1 + 0.25*0.8 = 0.3 -> pitch = 2*0.3 - 1 = -0.4 (aim up at face/chest).
    person = {"name": "person", "position": [0.0, 0.0],
              "bbox_norm": [0.3, 0.1, 0.7, 0.9], "confidence": 0.9}
    bx, by = P._rotate_aim_point(person)
    assert bx == pytest.approx(0.0)
    assert by == pytest.approx(-0.4)

    chair = {"name": "chair", "position": [0.0, 0.0],
             "bbox_norm": [0.3, 0.1, 0.7, 0.9], "confidence": 0.9}
    cx, cy = P._rotate_aim_point(chair)
    assert cx == pytest.approx(0.0)
    assert cy == pytest.approx(0.0)


def test_rotate_does_not_snap_to_distant_bystander_on_single_frame_flicker():
    import numpy as np

    cfg = P.Config(wy_max=0.6, wz_max=1.0, confirm_hits=2, max_coast_s=0.5,
                   rotate_assoc_gate=0.50)
    state = P.State(target="person", mode="rotate", rotate_continuous=True, rotate_search=True)

    # Depth map: left half ~3.6 m (bystander), right half ~0.62 m (locked near person).
    dmap = np.full((60, 80), 3.6, dtype=np.float32)
    dmap[:, 40:] = 0.62
    depth = {"map": dmap, "bands": {}}

    # Near person on the right-upper side; bystander far on the left-lower side.
    near_person = {"name": "person", "bbox_norm": [0.55, 0.10, 0.85, 0.70], "confidence": 0.9}
    bystander = {"name": "person", "bbox_norm": [0.02, 0.55, 0.22, 0.95], "confidence": 0.9}

    # Lock onto near_person.
    for _ in range(3):
        dec = P.step(detections={"objects": [near_person]}, depth=depth, odom=None,
                     config=cfg, state=state, dt=0.1)
    assert dec.bearing > 0.2
    assert dec.distance_m == pytest.approx(0.62, abs=0.05)

    # Near person flickers out for 2 frames while distant bystander remains across the frame.
    # Policy must coast (zero twist) instead of snapping to the distant bystander.
    for _ in range(2):
        dec = P.step(detections={"objects": [bystander]}, depth=depth, odom=None,
                     config=cfg, state=state, dt=0.1)
        assert dec.status == P.ALIGNING
        assert dec.values == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Near person reappears -> resumes tracking smoothly without ever snapping left.
    dec = P.step(detections={"objects": [near_person, bystander]}, depth=depth, odom=None,
                 config=cfg, state=state, dt=0.1)
    assert dec.bearing > 0.2

    # If near_person stays gone beyond max_coast_s, lock expires and bystander is acquired.
    for _ in range(7):
        dec = P.step(detections={"objects": [bystander]}, depth=depth, odom=None,
                     config=cfg, state=state, dt=0.1)
    assert dec.bearing is not None and dec.bearing < -0.5


def test_rotate_chassis_vetoes_pivot_when_close_obstacle_blocks_turn():
    cfg = P.Config(wy_max=0.0, wz_max=1.0, confirm_hits=1, obstacle_stop_m=0.6)
    state = P.State(target="person", mode="rotate", rotate_continuous=True, rotate_search=True)
    person_right = {"name": "person", "bbox_norm": [0.70, 0.20, 0.90, 0.80], "confidence": 0.95}

    # Close obstacle right in front (0.20 m < pivot_safety_floor(0.6)=0.45 m) -> veto chassis pivot.
    dec_blocked = P.step(detections={"objects": [person_right]},
                         depth={"bands": {"left": 2.0, "center": 0.20, "right": 2.0}},
                         odom=None, config=cfg, state=state, dt=0.1)
    assert dec_blocked.status == P.AVOIDING
    assert dec_blocked.values == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Clear depth -> chassis rotates smoothly right (wz < 0).
    dec_clear = P.step(detections={"objects": [person_right]},
                       depth={"bands": {"left": 2.0, "center": 2.0, "right": 2.0}},
                       odom=None, config=cfg, state=state, dt=0.1)
    assert dec_clear.status == P.ALIGNING
    assert dec_clear.values[5] < 0.0
