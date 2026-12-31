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
from test_navi_head_coordination import BASE_SCAN, _mount_for, polar_cloud, ring_scan  # noqa: E402
from test_navi_rotate_to import _head_servo_descriptor, _loco_servo_descriptor  # noqa: E402


def test_parse_pointcloud_self_filter_and_binning():
    angles = [0.0, 0.0, -0.005, math.pi / 2, -math.pi / 2]
    distances = [
        0.20,   # self-hit -> filtered
        1.50,   # forward -> (1.5, 0.0)
        2.50,   # same 2-deg bin, farther -> dropped
        1.20,   # left -> (0.0, -1.2)
        1.00,   # right -> (0.0, +1.0)
    ]
    iface = dict(BASE_SCAN, self_filter_box={"front": 0.30, "rear": 0.30, "half_width": 0.28})
    pts, meta = lidar_mod.parse_pointcloud(polar_cloud(angles, distances), scan_interface=iface)
    assert meta["verified_mount"] is True
    assert pts.shape == (3, 2)
    # Forward point kept nearest (1.5 m, not 2.5 m).
    fwd = pts[np.argmin(np.abs(pts[:, 1]))]
    assert fwd[0] == pytest.approx(1.5, abs=1e-3)
    assert fwd[1] == pytest.approx(0.0, abs=1e-3)
    # Left (+pi/2) -> negative right; Right (-pi/2) -> positive right.
    assert np.any(np.isclose(pts[:, 1], -1.2, atol=1e-2))
    assert np.any(np.isclose(pts[:, 1], 1.0, atol=1e-2))


def test_vendor_names_are_not_trusted_mount_sources():
    cloud = polar_cloud([0.0], [1.5])
    for source, verified in (("slamtec_chassis", False), ("chassis_sdk", True)):
        iface = dict(BASE_SCAN, mount_to_base=dict(BASE_SCAN["mount_to_base"], source=source))
        _, meta = lidar_mod.parse_pointcloud(cloud, scan_interface=iface)
        assert meta["verified_mount"] is verified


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
            "/nvidia_desktop/state/laser_scan/points",
        ],
        "scan_info": {"/nvidia_desktop/state/laser_scan/points": BASE_SCAN},
        "control_interface": _loco_servo_descriptor(max_vx=0.3, max_wz=1.0),
    })
    assert started["state"] == "running", started
    inputs = {topic: cb for _, topic, cb, _ in node.subscription_details}
    assert "/nvidia_desktop/state/laser_scan/points" in inputs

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
        inputs["/nvidia_desktop/state/laser_scan/points"](
            SimpleNamespace(data=polar_cloud([0.0], [lidar_front_m])))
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
    scan, meta = ring_scan(2.)
    depth = {
        "body_from_optical": _mount_for(yaw_left_rad=math.radians(30.0)),
        "lidar_points": scan, "lidar_verified_mount": meta["verified_mount"],
    }
    det = {"objects": [{"name": "person", "position": [-0.8, 0.0],
                        "bbox_norm": [0.05, 0.2, 0.25, 0.8], "confidence": 0.9}]}
    avoid_dec = P.Decision([0.1, 0.0, 0.0, 0.0, 0.0, -0.3], P.AVOIDING, "detour")
    head_dec = P.head_command(decision=avoid_dec, detections=det, depth=depth,
                              config=cfg, state=state, dt=0.1)
    assert head_dec.desired_yaw_rad > cfg.head_avoid_yaw_rad
    assert head_dec.values[5] > 0.0

# A valid RGB-D transform with optical x-right/y-down/z-forward. This models
# the Tianyi camera 7 cm ahead of the base centre.
def _body_depth(scan, *, yaw=0., verified=True):
    c, s = math.cos(yaw), math.sin(yaw)
    return {"map": np.full((60, 80), 3., dtype=np.float32),
            "body_from_optical": np.array([[s, 0., c, .070], [-c, 0., s, .007],
                                           [0., -1., 0., 1.3], [0., 0., 0., 1.]]),
            "lidar_points": scan, "lidar_verified_mount": verified}


def _approach(depth, *, head=False):
    cfg = P.Config(vx_max=.30, vy_max=0., half_width_m=.275,
                   head_wy_max=.6 if head else 0., head_wz_max=1. if head else 0.,
                   reactive_intrinsics=(80, 70., 39.5),
                   reactive_vertical_intrinsics=(60, 70., 29.5))
    state = P.State(target="chair")
    for tick in range(6):
        depth["source_ms"] = 1000000 + 100 * tick
        detections = {"timestamp": depth["source_ms"] / 1000.,
                      "objects": [{"name": "chair", "confidence": .95,
                                   "position": [.8 if head else 0., 0.]}]}
        decision = P.step(detections=detections, depth=depth, odom={"vx": 0., "vy": 0., "wz": 0.},
                          config=cfg, state=state, dt=.1)
    return state, decision


def test_lidar_braking_uses_distance_from_the_nose():
    # Tianyi's measured half-width is .275 m; without a declared half-length
    # the model uses the same nose offset. Its .60 m camera stop line is .395 m
    # in front of the nose. The single LiDAR return is .325 m from the nose.
    points = np.array([[.60, 0.]])
    state, decision = _approach(_body_depth(points))
    assert state.last_clearance == pytest.approx(.325)
    assert decision.values[0] == 0.
    assert points[0, 0] == .60  # The observation remains in base_link.


def test_initial_search_checks_a_lidar_only_rear_obstacle():
    cfg = P.Config()
    for distance, blocked in [(-.40, True), (-1.5, False)]:
        depth = {"map": None, "bands": {"left": 3., "center": 3., "right": 3.},
                 "lidar_points": np.array([[distance, .05]]),
                 "lidar_verified_mount": True}
        decision = P.step(detections={"objects": []}, depth=depth, odom=None,
                          config=cfg, state=P.State(target="chair"), dt=.1)
        if blocked:
            assert decision.status == P.BLIND
            assert decision.values is None or not any(decision.values)
        else:
            assert decision.status == P.SEARCHING
            assert abs(decision.values[5]) > 0.


def test_wide_gaze_requires_measured_forward_coverage():
    yaw = math.radians(55.)
    full, _ = ring_scan(2.)
    rear = full[full[:, 0] < 0.]
    outside_center = full[np.abs(np.arctan2(full[:, 1], full[:, 0])) > .35]
    for rays, verified in ((full[:1], True), (rear, True), (outside_center, True),
                           (full, False)):
        _, decision = _approach(_body_depth(rays, yaw=yaw, verified=verified), head=True)
        assert decision.status == P.BLIND
        assert not any(decision.values)
    _, decision = _approach(_body_depth(full, yaw=yaw), head=True)
    assert decision.values[0] > 0.


def test_valid_distant_scan_covers_forward_without_inventing_near_obstacles():
    # Returns beyond the scanner's range are the producer's to drop, so "no
    # return" is an empty cloud here.
    for distance, expected in [(8., True), (None, False)]:
        if distance is None:
            points, meta = lidar_mod.parse_pointcloud(polar_cloud([], []), scan_interface=BASE_SCAN)
        else:
            points, meta = ring_scan(distance)
        assert not len(points)
        depth = {"lidar_points": points, "lidar_verified_mount": meta["verified_mount"],
                 "lidar_far_returns": meta.get("far_returns")}
        assert lidar_mod.covers_forward(depth, half_width=.30, stop_m=.60) is expected


def test_base_rotation_waits_for_lidar_obstacle_without_counting_sweep():
    state = P.State(target="chair", mode="rotate", rotate_continuous=False,
                    rotate_search=True, rotate_actuator="base")
    cfg = P.Config()
    depth = {"bands": {"left": 3., "center": 3., "right": 3.},
             "lidar_points": np.array([[-.40, .05]]), "lidar_verified_mount": True}
    for _ in range(10):
        decision = P.step(detections={"objects": []}, depth=depth, odom={"wz": 0.},
                          config=cfg, state=state, dt=.1)
        assert decision.values is None or not any(decision.values)
    assert state.searched_rad == 0.
    depth["lidar_points"] = np.array([[-1.5, .05]])
    decision = P.step(detections={"objects": []}, depth=depth, odom={"wz": 0.},
                      config=cfg, state=state, dt=.1)
    assert decision.status == P.SEARCHING
    assert abs(decision.values[5]) > 0.


def test_head_servo_scan_independent_of_chassis_pivot_clearance():
    cfg = P.Config(vx_max=0., vy_max=0., wy_max=.6, wz_max=1.)
    state = P.State(target="chair", mode="rotate", rotate_search=True)
    depth = {"bands": {"left": .25, "center": .25, "right": .25},
             "lidar_points": np.array([[-.40, .05]]), "lidar_verified_mount": True}
    decision = P.step(detections={"objects": []}, depth=depth, odom=None,
                      config=cfg, state=state, dt=.1)
    assert abs(decision.values[5]) > 0.


def test_parse_pointcloud_motus_layout_filters_self_and_z():
    import struct

    # Motus sensor/pointcloud layout: <u32 step=16><u32 N><f32 x,y,z,intensity × N>
    raw_pts = [
        (0.10, 0.05, 0.0, 0.0),    # inside self-filter box -> dropped
        (2.00, 0.50, 0.0, 0.0),    # 2m forward, 0.5m left -> (2.0, -0.5)
        (1.50, -0.40, 0.0, 0.0),   # 1.5m forward, 0.4m right -> (1.5, +0.4)
        (2.50, 0.00, 2.0, 0.0),    # ceiling z=2.0m > z_max -> dropped
        (8.00, 0.00, 0.0, 0.0),    # distant return > 6m -> goes to far_returns
    ]
    buf = struct.pack("<II", 16, len(raw_pts)) + b"".join(struct.pack("<ffff", *p) for p in raw_pts)

    # Without an explicit producer scan_interface, verified_mount MUST fail closed (False).
    unverified_pts, unverified_meta = lidar_mod.parse_pointcloud(buf, bin_deg=0.0)
    assert unverified_meta["verified_mount"] is False
    assert len(unverified_pts) == 2

    # With an explicit verified motus.scan/1 declaration, verified_mount becomes True.
    verified_iface = {
        "schema": "motus.scan/1",
        "frame_id": "base_link",
        "mount_to_base": {"x": 0.0, "y": 0.0, "yaw": 0.0, "source": "measured"},
    }
    pts, meta = lidar_mod.parse_pointcloud(buf, scan_interface=verified_iface, bin_deg=0.0)
    assert meta["verified_mount"] is True
    assert len(pts) == 2
    assert len(meta["far_returns"]) == 1
    assert any(math.isclose(f, 2.0, abs_tol=1e-4) and math.isclose(r, -0.5, abs_tol=1e-4) for f, r in pts)
    assert any(math.isclose(f, 1.5, abs_tol=1e-4) and math.isclose(r, 0.4, abs_tol=1e-4) for f, r in pts)

    # Sensor-local frame_id ("laser") with mount_to_base transforms points into base_link.
    rotated_iface = {
        "schema": "motus.scan/1",
        "frame_id": "laser",
        "mount_to_base": {"x": 0.2, "y": 0.0, "yaw": math.pi, "source": "measured"},
    }
    buf_local = struct.pack("<II", 16, 1) + struct.pack("<ffff", -2.0, 0.0, 0.0, 0.0)
    pts_rot, meta_rot = lidar_mod.parse_pointcloud(buf_local, scan_interface=rotated_iface, bin_deg=0.0)
    assert meta_rot["verified_mount"] is True
    assert len(pts_rot) == 1
    assert math.isclose(pts_rot[0, 0], 2.2, abs_tol=1e-4)
    assert math.isclose(pts_rot[0, 1], 0.0, abs_tol=1e-4)

    # Also accepts 12-byte XYZ layout and rejects truncated/malformed buffers safely.
    buf12 = struct.pack("<II", 12, 1) + struct.pack("<fff", 1.8, -0.3, 0.0)
    pts12, meta12 = lidar_mod.parse_pointcloud(buf12, scan_interface=verified_iface, bin_deg=0.0)
    assert len(pts12) == 1 and meta12["verified_mount"] is True
    empty, empty_meta = lidar_mod.parse_pointcloud(b"\x10\x00\x00\x00\x05\x00\x00\x00")
    assert len(empty) == 0 and empty_meta["verified_mount"] is False


def test_unverified_pointcloud_does_not_relax_camera_forward_coverage():
    import struct

    ring = [(2.0 * math.cos(a), 2.0 * math.sin(a), 0.0, 0.0)
            for a in np.linspace(-math.pi, math.pi, 72, endpoint=False)]
    buf = struct.pack("<II", 16, len(ring)) + b"".join(struct.pack("<ffff", *p) for p in ring)
    pts, meta = lidar_mod.parse_pointcloud(buf)
    assert meta["verified_mount"] is False

    # Off-axis head (55 deg) must remain BLIND with an unverified pointcloud.
    yaw = math.radians(55.)
    _, decision = _approach(_body_depth(pts, yaw=yaw, verified=meta["verified_mount"]), head=True)
    assert decision.status == P.BLIND
    assert not any(decision.values)


def test_navi_plugin_binds_and_receives_sensor_pointcloud_lidar():
    import struct
    from types import SimpleNamespace
    from plugins.navi.plugin import NaviPlugin

    plugin = NaviPlugin({}, None)
    tool = plugin.get_tools()[0]
    assert tool["topic_in"][4]["format"] == "sensor/pointcloud"
    assert plugin._role_of("/nvidia_desktop/state/laser_scan/points") == "lidar"
    assert plugin._role_of("/kuavo/state/laser_scan/points") == "lidar"

    ring = [(2.0 * math.cos(a), 2.0 * math.sin(a), 0.0, 0.0)
            for a in np.linspace(-math.pi, math.pi, 36, endpoint=False)]
    buf = struct.pack("<II", 16, len(ring)) + b"".join(struct.pack("<ffff", *p) for p in ring)

    # Without scan_interface declaration -> stays unverified.
    plugin._on_lidar_pointcloud(SimpleNamespace(data=buf))
    assert plugin._lidar_points is not None and len(plugin._lidar_points) >= 30
    assert plugin._lidar_meta["verified_mount"] is False

    # With verified scan_interface -> becomes verified.
    plugin._lidar_scan_interface = {
        "schema": "motus.scan/1",
        "frame_id": "base_link",
        "mount_to_base": {"x": 0.0, "y": 0.0, "yaw": 0.0, "source": "chassis_sdk"},
    }
    plugin._on_lidar_pointcloud(SimpleNamespace(data=buf))
    assert plugin._lidar_meta["verified_mount"] is True
    assert plugin._lidar_ms > 0


def test_sparse_close_lidar_return_is_never_suppressed_after_clear_scan():
    import struct
    from types import SimpleNamespace
    from plugins.navi.plugin import NaviPlugin

    plugin = NaviPlugin({}, None)
    # 1) Clear full 360-deg scan (all returns at 8m -> 0 near obstacles, 36 far returns).
    clear_ring = [(8.0 * math.cos(a), 8.0 * math.sin(a), 0.0, 0.0)
                  for a in np.linspace(-math.pi, math.pi, 36, endpoint=False)]
    buf_clear = (struct.pack("<II", 16, len(clear_ring))
                 + b"".join(struct.pack("<ffff", *p) for p in clear_ring))
    plugin._on_lidar_pointcloud(SimpleNamespace(data=buf_clear))
    assert len(plugin._lidar_points) == 0
    assert len(plugin._lidar_meta["far_returns"]) >= 30

    # 2) Immediately followed by a sparse scan with a single close obstacle at 0.45 m ahead.
    buf_close = struct.pack("<II", 16, 1) + struct.pack("<ffff", 0.45, 0.0, 0.0, 0.0)
    plugin._on_lidar_pointcloud(SimpleNamespace(data=buf_close))
    assert len(plugin._lidar_points) == 1
    assert math.isclose(plugin._lidar_points[0, 0], 0.45, abs_tol=1e-4)
    assert math.isclose(plugin._lidar_points[0, 1], 0.0, abs_tol=1e-4)


def test_concurrent_lidar_arrival_during_tick_keeps_lidar_fresh_without_blind_fallback():
    """A newer LiDAR scan arriving on its callback thread while _place_decision
    is running advances self._lidar_ms past tick `now_ms`. _safety_observation_ms
    must use the snapshotted depth['lidar_ms'] so lidar_fresh never flips False
    and falls back to an older depth timestamp."""
    from plugins.navi.plugin import NaviPlugin

    plugin = NaviPlugin({}, None)
    now_ms = 1_700_000_010_000
    # Snapshot captured at observation() time: 40 ms old verified LiDAR, 580 ms old depth.
    depth = {
        "lidar_verified_mount": True,
        "lidar_ms": now_ms - 40,
        "paired_source_ms": now_ms - 580,
        "received_ms": now_ms - 580,
    }
    # Simulate a concurrent LiDAR callback arriving 25 ms AFTER tick `now_ms`.
    plugin._lidar_ms = now_ms + 25
    plugin._depth_header_host_time = True
    plugin._depth_mount_required = True

    safety_ms, lidar_fresh = plugin._safety_observation_ms(depth, now_ms, now_ms)
    assert lidar_fresh is True
    assert safety_ms == now_ms - 40
