"""Tests for 2D LiDAR fusion in `navi` (`lidar.py`, `plugin.py`, `policy.py`)."""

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
from test_navi_card import _FakeNode, _card  # noqa: E402
from test_navi_head_coordination import _mount_for  # noqa: E402
from test_navi_rotate_to import _head_servo_descriptor, _loco_servo_descriptor  # noqa: E402


def test_parse_slamtec_scan_conventions_self_filter_and_binning():
    payload = {
        "stamp_ms": 1000,
        "frame_id": "base_link",
        "scan_interface": {
            "schema": "motus.scan/1",
            "mount_to_base": {"x": 0.0, "y": 0.0, "yaw": 0.0, "source": "slamtec_chassis"},
            "self_filter_box": {"front": 0.30, "rear": 0.30, "half_width": 0.28},
        },
        "laser_points": [
            {"angle": 0.0, "distance": 0.20, "valid": True},          # self-hit -> filtered
            {"angle": 0.0, "distance": 1.50, "valid": True},          # forward -> (1.5, 0.0)
            {"angle": -0.005, "distance": 2.50, "valid": True},       # same 2-deg bin, farther -> dropped
            {"angle": math.pi / 2, "distance": 1.20, "valid": True},  # left -> (0.0, -1.2)
            {"angle": -math.pi / 2, "distance": 1.00, "valid": True}, # right -> (0.0, +1.0)
            {"angle": 0.5, "distance": 1.00, "valid": False},         # invalid -> dropped
        ],
    }
    pts, meta = lidar_mod.parse_scan(payload)
    assert meta["verified_mount"] is True
    assert pts.shape == (3, 2)
    # Forward point kept nearest (1.5 m, not 2.5 m).
    fwd = pts[np.argmin(np.abs(pts[:, 1]))]
    assert fwd[0] == pytest.approx(1.5, abs=1e-3)
    assert fwd[1] == pytest.approx(0.0, abs=1e-3)
    # Left (+pi/2) -> negative right; Right (-pi/2) -> positive right.
    assert np.any(np.isclose(pts[:, 1], -1.2, atol=1e-2))
    assert np.any(np.isclose(pts[:, 1], 1.0, atol=1e-2))


def test_parse_standard_ros_laserscan_json_with_mount_offset():
    payload = {
        "angle_min": -math.pi / 2,
        "angle_increment": math.pi / 2,
        "ranges": [1.0, 2.0, None],
        "scan_interface": {
            "schema": "motus.scan/1",
            "mount_to_base": {"x": 0.10, "y": 0.0, "yaw": 0.0, "source": "measured"},
            "self_filter_box": {"front": 0.2, "rear": 0.2, "half_width": 0.2},
        },
    }
    pts, meta = lidar_mod.parse_scan(payload)
    assert meta["verified_mount"] is True
    assert pts.shape == (2, 2)
    # Index 1 is angle=0 -> forward = 2.0 + 0.10 = 2.10 m.
    fwd = pts[np.argmax(pts[:, 0])]
    assert fwd[0] == pytest.approx(2.10, abs=1e-3)
    assert fwd[1] == pytest.approx(0.0, abs=1e-3)


def test_mask_target_legs_keeps_side_obstacles():
    pts = np.array([[1.5, 0.0], [1.6, 0.1], [1.5, 1.0]], dtype=np.float64)
    out = lidar_mod.mask_target_legs(pts, target_forward=1.55, target_right=0.05, radius_m=0.35)
    assert out.shape == (1, 2)
    assert out[0, 1] == pytest.approx(1.0)


def test_navi_binds_optional_lidar_and_stops_for_near_lidar_obstacle(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: now[0])
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)

    started = card.dispatch("navi", {
        "action": "start",
        "input_topics": [
            "/nvidia_desktop/camera/head/objects",
            "/nvidia_desktop/camera/head/visual_depth_summary",
            "/nvidia_desktop/state/laser_scan",
        ],
        "control_interface": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
    })
    assert started["state"] == "running", started
    inputs = {topic: cb for _, topic, cb, _ in node.subscription_details}
    assert "/nvidia_desktop/state/laser_scan" in inputs

    assert card.dispatch("navi", {"action": "navigate_to", "target": "chair"})["state"] == "running"

    def tick(lidar_front_m):
        now[0] += 0.1
        inputs["/nvidia_desktop/camera/head/objects"](SimpleNamespace(data=json.dumps({
            "timestamp": now[0],
            "objects": [{"name": "chair", "position": [0.0, 0.0], "confidence": 0.95}],
        })))
        inputs["/nvidia_desktop/camera/head/visual_depth_summary"](SimpleNamespace(data=json.dumps({
            "nearest_by_region": {"left": 3.0, "center": 3.0, "right": 3.0},
        })))
        inputs["/nvidia_desktop/state/laser_scan"](SimpleNamespace(data=json.dumps({
            "stamp_ms": int(now[0] * 1000),
            "laser_points": [{"angle": 0.0, "distance": lidar_front_m, "valid": True}],
        })))
        return card.next_command()

    # Clear corridor -> robot walks forward.
    for _ in range(5):
        msg = tick(3.0)
    assert msg is not None and msg["values"][0] > 0.0

    # Sudden low obstacle at 0.45 m seen ONLY by LiDAR (depth summary still says 3.0 m) -> stops vx!
    msg = tick(0.45)
    assert msg is not None
    assert msg["values"][0] == 0.0
    info = card.dispatch("navi", {"action": "info"})
    assert info["lidar_points"] == 1
    assert info["lidar_age_ms"] == 0


def test_lidar_unlocks_wide_head_yaw_in_avoiding_and_forward_coverage():
    cfg = P.Config(head_wy_max=0.6, head_wz_max=1.0, half_fov_rad=0.75)
    m_55deg = _mount_for(yaw_left_rad=math.radians(55.0))

    # Without LiDAR: 55 deg yaw exceeds forward coverage (35 deg).
    assert P._camera_covers_forward(m_55deg, cfg, lidar_fresh=False) is False
    # With fresh 360-deg LiDAR: 55 deg yaw is allowed (< 66 deg).
    assert P._camera_covers_forward(m_55deg, cfg, lidar_fresh=True) is True

    # In AVOIDING with fresh LiDAR, head_command allows wide gaze beyond 24 deg.
    state = P.State(target="person")
    depth = {
        "body_from_optical": _mount_for(yaw_left_rad=math.radians(30.0)),
        "lidar_points": np.array([[2.0, 0.0]], dtype=np.float64),
    }
    det = {"objects": [{"name": "person", "position": [-0.8, 0.0],
                        "bbox_norm": [0.05, 0.2, 0.25, 0.8], "confidence": 0.9}]}
    avoid_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, -0.3], P.AVOIDING, "detour")
    head_dec = P.head_command(decision=avoid_dec, detections=det, depth=depth,
                              config=cfg, state=state, dt=0.1)
    assert head_dec.desired_yaw_rad > cfg.head_avoid_yaw_rad
    assert head_dec.values[5] > 0.0
