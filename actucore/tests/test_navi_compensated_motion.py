"""Registered floor coverage at the real planning, timer and JSON publication boundaries."""
import json
import math
import zlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from plugins.navi import plugin, policy
from test_navi_dwa_publish import direct_tracking_card


def delayed_card(monkeypatch, *, center_mount=False, wide=True):
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    monkeypatch.setattr(card, "_observation_snapshot", plugin.NaviPlugin._observation_snapshot.__get__(card))
    card._config.max_obs_age_ms = 500
    card._config.max_depth_age_ms = None
    card._config.watchdog_ms = 300
    card._descriptor = {"rate": {"max_obs_age_ms": 500, "watchdog_ms": 300}}
    policy.adopt_limits(card._config, card._descriptor)
    card._state = policy.State(target="chair", motion_source="measured")
    card._ttl_ms = 200
    binding = {"objects": "/front/jpeg/objects", "depth_map": "/front/jpeg/visual_depth"}
    fx, fy, cy = (160., 100., 300.) if wide else (420., 420., 240.)
    camera = dict(schema="motus.camera/1", id="front", width=640, height=480,
                  K=[fx, 0, 320, 0, fy, cy, 0, 0, 1], half_fov_rad=math.atan(320 / fx),
                  distortion_model="pinhole", vendor=dict(frame_id="front_optical",
                  timestamp_semantics="source_capture_mapped", clock_reference=dict(
                  clock_id="host_realtime", timestamp_basis="host_realtime", domain_id="boot1")))
    card._binding = binding
    assert not card._adopt_camera({topic: dict(camera, topic=topic) for topic in binding.values()}, binding)
    geometry = replace(card._config.local_geometry, horizontal=card._config.depth_intrinsics,
                       vertical=card._depth_vertical)
    if center_mount:
        geometry = geometry.mounted(geometry.base_from_optical)
    card._config.local_geometry = geometry
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    floor = .35 * fy / np.maximum(np.arange(480)[:, None] - cy, 1.)
    return card, packets, clock, floor


def tick(card, clock, floor, stamp, capture=None, *, speed=.28, blocker=None, plan=True, pose=None, target=True, wall_m=7.5):
    clock[0] = stamp
    velocity = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body",
                    twist=[speed, 0., None, None, None, 0.])
    if pose is not None:
        velocity["pose"] = dict(stamp_ms=stamp, frame_id="map", child_frame_id="body",
                                position=[pose, 0., 0.], quaternion=[0., 0., 0., 1.])
    card._on_string("odom", SimpleNamespace(data=json.dumps(velocity)))
    if capture is None:
        return
    # A stationary front wall approaches the camera at the measured speed.
    source = np.broadcast_to(np.minimum(floor, wall_m - speed * capture / 1000), (480, 640))
    if blocker is not None:
        source = source.copy()
        source[250:365, 300:340] = np.minimum(source[250:365, 300:340], blocker)
    pixels = np.rint(source * 1000).astype("<u2")
    ns = capture * 10**6
    sec, nanosec = divmod(ns, 10**9)
    header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec), frame_id="front_optical")
    card._on_depth_map(SimpleNamespace(header=header, data=zlib.compress(pixels.tobytes())))
    objects = dict(timestamp=stamp / 1000, source_stamp_ns=ns, source_frame_id="front_optical",
                   objects=[dict(name=card._state.target, position=[0., -.6], confidence=.99)] if target else [])
    card._on_string("objects", SimpleNamespace(data=json.dumps(objects)))
    if plan:
        card._tick()
    card._dispatch_command()


@pytest.mark.parametrize("delays,center_mount", [([800] * 8, False), ([450, 480, 530, 590, 650, 710, 770, 800], True)])
def test_advancing_delayed_exposures_publish_checked_motion(monkeypatch, delays, center_mount):
    card, packets, clock, floor = delayed_card(monkeypatch, center_mount=center_mount)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp)
    for i, delay in enumerate(delays):
        now = 1800 + 100 * i
        start = len(packets)
        tick(card, clock, floor, now, now - delay)
        moving = [packet for packet in packets[start:] if any(packet["values"])]
        assert moving
        depth = card._observation_snapshot(with_capture_timing=True)[1]
        assert depth["compensation"].capture_ms == now - delay
        assert depth["compensation"].reference_ms == now
        for packet in moving:
            assert "state_evidence" not in packet
            assert packet["obs_stamp_ms"] == depth["frame_id"] == now
            assert 0 < packet["ttl_ms"] <= card._ttl_ms
            assert packet["stamp_ms"] + packet["ttl_ms"] <= now + card._config.max_obs_age_ms
    # Continual measured feedback alone cannot buy another camera window.
    last_receipt = now
    for now in range(2600, 3401, 100):
        tick(card, clock, floor, now)
        card._tick()
        card._dispatch_command()
    assert not any(any(p["values"]) and p["stamp_ms"] >= last_receipt + card._config.max_obs_age_ms for p in packets)
    assert all("state_evidence" not in p for p in packets if not any(p["values"]))


@pytest.mark.parametrize("delay_ms", [0, 200, 800, 1200])
@pytest.mark.parametrize("interval_ms", [100, 200, 800])
def test_capture_delay_and_input_interval_have_independent_command_budgets(monkeypatch, delay_ms, interval_ms):
    card, packets, clock, floor = delayed_card(monkeypatch)
    first_receipt = 2100
    receipts = set(range(first_receipt, first_receipt + 4 * interval_ms, interval_ms))
    last_receipt = max(receipts)
    for stamp in range(900, last_receipt + interval_ms, 100):
        before = len(packets)
        if stamp in receipts:
            tick(card, clock, floor, stamp, stamp - delay_ms)
        else:
            tick(card, clock, floor, stamp)
            if stamp >= first_receipt:
                card._tick()
                card._dispatch_command()
        emitted = packets[before:]
        if stamp >= first_receipt and interval_ms <= 200:
            assert any(any(packet["values"]) for packet in emitted), (delay_ms, interval_ms, stamp)
            assert all(any(packet["values"]) for packet in emitted)
        if stamp >= first_receipt:
            receipt = max(value for value in receipts if value <= stamp)
            if stamp >= receipt + card._config.max_obs_age_ms:
                assert not any(any(packet["values"]) for packet in emitted)
    moving = [packet for packet in packets if any(packet["values"])]
    assert moving
    for packet in moving:
        assert packet["obs_stamp_ms"] in receipts
        assert packet["stamp_ms"] + packet["ttl_ms"] <= packet["obs_stamp_ms"] + card._config.max_obs_age_ms
        assert "state_evidence" not in packet


def test_unseen_new_front_strip_cannot_authorize_motion(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 2301, 100):
        tick(card, clock, floor, stamp, stamp - 800 if stamp >= 1800 else None)
    assert not any(any(packet["values"]) for packet in packets)


def test_delayed_route_keeps_checked_side_and_renews_between_plans(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, center_mount=True)
    # Rear-mounted camera, with the odometry origin at the rear of the chassis.
    geometry = replace(card._config.local_geometry, front=.4, rear=0.)
    card._config.local_geometry = card._config.scan_geometry = geometry
    card._state.active_scan.attempted = True
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=.35)
    for now in range(1800, 2200, 100):
        capture = now - 800
        start = len(packets)
        tick(card, clock, floor, now, capture, speed=.35, blocker=1.45 - .35 * (capture - 1000) / 1000,
             plan=now % 200 == 0)
        [packet] = packets[start:]
        assert card._last_decision.dwa_acceptance.route_points
        assert packet["values"][0] > 0. and packet["values"][5] < 0.
        latest = card._observation_snapshot(with_capture_timing=True)[1]
        assert latest["capture_ms"] == capture
        plan_receipt = now - now % 200
        assert packet["obs_stamp_ms"] == plan_receipt
        assert packet["stamp_ms"] + packet["ttl_ms"] <= plan_receipt + card._ttl_ms


@pytest.mark.parametrize("error,admitted", [(.001, True), (5., False)])
def test_pose_disagreement_reaches_actual_braking_proof(monkeypatch, error, admitted):
    card, packets, clock, floor = delayed_card(monkeypatch, center_mount=True)
    for now in range(900, 1901, 50):
        position = (now - 900) * .00028 + (error if now >= 1500 else 0.)
        tick(card, clock, floor, now, now - 800 if now >= 1800 else None,
             pose=position if now in (900, 1500) else None)
    depth = card._observation_snapshot(with_capture_timing=True)[1]
    assert depth["compensation"].shift_error + 1e-12 >= error
    assert any(any(p["values"]) for p in packets) == admitted


@pytest.mark.parametrize("keep_planning", [False, True])
def test_delayed_route_coast_retains_last_target_capture(monkeypatch, keep_planning):
    card, packets, clock, floor = delayed_card(monkeypatch, center_mount=True)
    card._config.use_obstacle_history = False
    geometry = replace(card._config.local_geometry, front=.4, rear=0.)
    card._config.local_geometry = card._config.scan_geometry = geometry
    card._state.active_scan.attempted = True
    for now in range(900, 2700, 100):
        start = len(packets)
        tick(card, clock, floor, now, now - 800 if now >= 1800 else None, speed=.35,
             blocker=1.45 - .35 * (now - 1800) / 1000,
             target=now <= 2000, wall_m=9., plan=keep_planning or now <= 2100)
        moving = [p for p in packets[start:] if any(p["values"])]
        if now in (2000, 2100, 2200):
            assert moving
        if now == 2000:
            last_fix = card._state.tracker.track.measured_point
            original_end = last_fix.state_deadline_ms
            assert last_fix.capture_ms == 1200
            assert last_fix.observation_ms == 2000 and original_end == 2250
        if now > 2000:
            for packet in moving:
                assert packet["obs_stamp_ms"] == last_fix.observation_ms
                assert now < packet["stamp_ms"] + packet["ttl_ms"] <= original_end
