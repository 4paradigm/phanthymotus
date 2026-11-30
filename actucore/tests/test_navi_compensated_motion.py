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


def tick(card, clock, floor, stamp, capture=None, *, speed=.28, blocker=None, plan=True, pose=None, target=True,
         wall_m=7.5, feedback=True):
    clock[0] = stamp
    velocity = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body",
                    twist=[speed, 0., None, None, None, 0.])
    if pose is not None:
        velocity["pose"] = dict(stamp_ms=stamp, frame_id="map", child_frame_id="body",
                                position=[pose, 0., 0.], quaternion=[0., 0., 0., 1.])
    if feedback:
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


def test_delayed_normal_camera_keeps_receipt_motion_and_measured_registration(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 2301, 100):
        tick(card, clock, floor, stamp, stamp - 800 if stamp >= 1800 else None)
    assert packets and all(packet["values"][0] > 0. for packet in packets)
    depth = card._observation_snapshot(with_capture_timing=True)[1]
    assert depth["compensation"].capture_ms == 1500
    assert depth["compensation"].reference_ms == 2300


@pytest.mark.parametrize("delay_ms", [300, 301, 400])
def test_direct_start_keeps_the_receipt_window_across_capture_age_boundary(monkeypatch, delay_ms):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=0.)
    for stamp in range(1800, 2300, 100):
        before = len(packets)
        tick(card, clock, floor, stamp, stamp - delay_ms, speed=0.)
        emitted = packets[before:]
        assert emitted and all(packet["values"][0] > 0. for packet in emitted)
        for packet in emitted:
            assert packet["ttl_ms"] == 200
            assert packet["obs_stamp_ms"] == stamp
            assert packet["stamp_ms"] + packet["ttl_ms"] <= stamp + 500


def test_original_receipt_window_is_preserved_by_the_command_timer(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=0.)
    tick(card, clock, floor, 1800, 1400, speed=0.)
    assert packets[-1]["values"][0] > 0.
    for stamp in (1850, 1900, 1950, 2000):
        tick(card, clock, floor, stamp, speed=0.)
        card._dispatch_command()
    moving = [packet for packet in packets if any(packet["values"])]
    assert moving
    assert any(packet["stamp_ms"] == 1850 for packet in moving)
    assert all(packet["stamp_ms"] + packet["ttl_ms"] == 2000 for packet in moving)
    assert not any(packet["stamp_ms"] >= 2000 for packet in moving)


def test_delayed_capture_keeps_stopping_room_for_the_full_packet(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=0.)
    for stamp in range(1800, 2200, 100):
        tick(card, clock, floor, stamp, stamp - 400, speed=0., blocker=.12)
    assert packets
    for packet in packets:
        speed = packet["values"][0]
        # .12 m maps to the .10 m cell: its near face minus the .02 m
        # margin leaves .055 m. Include the 200 ms packet, watchdog and brake.
        assert speed * .55 + speed**2 / .9 <= .055


@pytest.mark.parametrize("wide", [False, True])
def test_capture_age_does_not_require_new_floor_evidence_for_startup(monkeypatch, wide):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=wide)
    for stamp in range(900, 2200, 100):
        tick(card, clock, floor, stamp, stamp - 800 if stamp >= 1800 else None, speed=0.)
    assert packets
    assert all(packet["values"][0] > 0. for packet in packets)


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


@pytest.mark.parametrize("speed", [0., .2])
@pytest.mark.parametrize("wide_base", [False, True])
def test_delayed_direct_motion_does_not_stop_when_short_feedback_gap_recovers(monkeypatch, speed, wide_base):
    card, packets, clock, floor = delayed_card(monkeypatch, center_mount=True)
    geometry = replace(card._config.local_geometry, front=.45, rear=.02)
    card._config.local_geometry = geometry
    if wide_base:
        card._descriptor = dict(
            control_interface="motus.control/1", mode="twist", dof=6,
            limits=dict(lower=[-.3, 0., 0., 0., 0., -1.], upper=[.3, 0., 0., 0., 0., 1.],
                        min_magnitude=[0.] * 6, max_delta_per_step=[.03, 1e-6, 1e-6, 1e-6, 1e-6, .2],
                        zero_immediate=True),
            rate=dict(max_hz=20, expected_hz=10., watchdog_ms=500, max_obs_age_ms=500, cancel_after_ms=1000),
            footprint=dict(half_width=.39, source="estimate"))
        policy.adopt_limits(card._config, card._descriptor)
        card._ttl_ms = 150
    for now in range(900, 4201, 100):
        before = len(packets)
        tick(card, clock, floor, now, now - 800 if now >= 1800 else None,
             speed=speed, feedback=now not in (3000, 3100))
        if now >= 1800 and now not in (3000, 3100):
            emitted = packets[before:]
            assert emitted and all(any(packet["values"]) for packet in emitted), (now, card._last_decision.reason)


@pytest.mark.parametrize("event", ["steady", "turn", "sideways", "map_reset", "source_epoch"])
@pytest.mark.parametrize("blocked", [False, True])
def test_feedback_gap_recovery_uses_new_receipts_and_keeps_obstacle_checks(monkeypatch, event, blocked):
    # Older assertions made any capture-history gap or clock/pose event an
    # unconditional stop, even in a clear new frame. Receipt compatibility
    # permits that frame's estimate; physical obstacles must still stop it.
    card, packets, clock, floor = delayed_card(monkeypatch, center_mount=True)
    card._config.local_geometry = replace(card._config.local_geometry, front=.45, rear=.02)
    for now in range(900, 3201, 100):
        clock[0] = now
        if now not in (3000, 3100):
            twist = [0., .8 if event == "sideways" and now == 3200 else 0., None, None, None,
                     1.2 if event == "turn" and now == 3200 else 0.]
            motion = dict(schema="motus.odom/1", stamp_ms=now, frame="body", twist=twist)
            if event == "source_epoch":
                motion["vendor"] = dict(clock_epoch="a" if now < 3200 else "b")
            if event == "map_reset":
                motion["pose"] = dict(stamp_ms=now, frame_id="map-a" if now < 3200 else "map-b",
                                      child_frame_id="body", position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])
            card._on_string("odom", SimpleNamespace(data=json.dumps(motion)))
        before = len(packets)
        tick(card, clock, floor, now, now - 800 if now >= 1800 else None, speed=0., feedback=False,
             blocker=.3 if blocked and now == 3200 else None)
        if now == 2900:
            assert any(any(packet["values"]) for packet in packets[before:])
    assert packets[before:]
    assert all(any(packet["values"]) != blocked for packet in packets[before:])
    if event in ("map_reset", "source_epoch"):
        snapshot = card._observation_snapshot(with_capture_timing=True)[1]
        assert snapshot.get("compensation") is None
        pair = snapshot.get("target_observation")
        assert pair is not None and pair.depth.get("compensation") is None
        assert pair.depth.get("obstacle_capture_pose") is None
        point = card._state.tracker.track.measured_point
        assert point is None or point.geometry_pose is None


def gap_observation(rows, *, history_kind="complete"):
    from plugins.navi import odom, timing

    timeline = odom.VelocityTimeline()
    for stamp, twist in rows:
        timeline = timeline.insert((stamp, stamp, twist), gap_ms=250)
    history = timing.PublishedCommandHistory(max_commands=1 if history_kind == "evicted" else 4096)
    if history_kind != "absent":
        history.record(rows[0][0], (0., 0., 0.), rows[-1][0] + 500)
    if history_kind == "evicted":
        history.record(rows[0][0] + 50, (0., 0., 0.), rows[-1][0] + 500)
    feedback = dict(velocity_timeline=timeline, velocity_history=timeline.rows)
    return feedback, history.snapshot()


def test_clipped_feedback_gap_keeps_the_full_endpoint_acceleration_bound():
    feedback, history = gap_observation([(1000, (0., 0., 0.)), (1400, (0., 0., 0.))])
    config = policy.Config(gap_speed_bounds=(1., 0., 1.))
    view = policy.bounded_velocity_view(1300, 1400, feedback, config,
                                       SimpleNamespace(camera_approx=False), published_commands=history)
    # Both zero-yaw measurements are 400 ms apart. With 1 rad/s² the
    # possible peak is .2 rad/s, also for the last 100 ms of that interval.
    assert view.turn_error == pytest.approx(.02)
    assert view.shift_error == pytest.approx(.014142135623730952)


@pytest.mark.parametrize("twist, minimum_distance, minimum_turn", [
    ((1.2, 0., 0.), .48, 0.), ((0., 1.2, 0.), .48, 0.), ((0., 0., 2.), 0., .8)])
def test_zero_command_does_not_erase_measured_motion_at_feedback_gap_edges(twist, minimum_distance, minimum_turn):
    feedback, history = gap_observation([(1000, twist), (1400, twist)])
    view = policy.bounded_velocity_view(1000, 1400, feedback, policy.Config(),
                                       SimpleNamespace(camera_approx=False), published_commands=history)
    assert view.shift_error >= minimum_distance
    assert view.turn_error >= minimum_turn


@pytest.mark.parametrize("history_kind", ["absent", "evicted"])
def test_feedback_gap_without_retained_command_coverage_keeps_chassis_limits(history_kind):
    feedback, history = gap_observation([(1000, (0., 0., 0.)), (1400, (0., 0., 0.))], history_kind=history_kind)
    view = policy.bounded_velocity_view(1000, 1400, feedback, policy.Config(gap_speed_bounds=(1., 0., 1.)),
                                       SimpleNamespace(camera_approx=False), published_commands=history)
    assert view.shift_error >= .4 and view.turn_error >= .4


@pytest.mark.parametrize("camera_offset", [0., .25])
def test_partial_registration_contains_gap_rotation_of_measured_prefix(camera_offset):
    rows = [(stamp, (1., 0., 0.)) for stamp in range(1000, 1501, 100)]
    rows.extend([(1900, (0., 0., 1.)), (2000, (0., 0., 1.))])
    feedback, history = gap_observation(rows)
    geometry = SimpleNamespace(camera_approx=bool(camera_offset), lens_front_offset=camera_offset)
    view = policy.bounded_velocity_view(1000, 2000, feedback, policy.Config(), geometry,
                                       published_commands=history)
    # .5 m measured translation, a 400 ms unmeasured interval, then a
    # measured .1 rad turn. The gap's endpoint acceleration bounds are
    # .45656854 m and .48 rad; they must rotate the earlier translation.
    distance, angle = .4565685424949238, .48
    prefix = np.array([-.5, 0.])
    def rotate(point, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * point[0] - s * point[1], s * point[0] + c * point[1]])
    for yaw in (-angle, angle):
        rotation_error = rotate(prefix, yaw) - prefix
        displacement = distance * rotation_error / np.linalg.norm(rotation_error)
        for point in ((0., 0.), (1., .3), (-.2, -.4)):
            source = np.asarray(point) + (camera_offset, 0.)
            actual = rotate(rotate(source + prefix, yaw) + displacement, .1) - (camera_offset, 0.)
            assert np.linalg.norm(actual - view.points(point)) <= view.error(math.hypot(*point)) + 1e-12
