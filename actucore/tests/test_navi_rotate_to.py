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
