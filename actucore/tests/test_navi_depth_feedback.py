"""Reactive safety when depth registration or measured velocity lags."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.navi import plugin, policy


MOUNT = np.array([[0., 0., 1., .23], [-1., 0., 0., 0.],
                  [0., -1., 0., .42], [0., 0., 0., 1.]])


@pytest.fixture
def drive(monkeypatch):
    config = policy.Config(obstacle_stop_m=.60, vx_max=.30,
                           half_width_m=.20, reactive_rear_m=.46, reactive_intrinsics=(640, 320., 319.5),
                           reactive_vertical_intrinsics=(480, 320., 239.5))
    state = policy.State(target="person")
    target = SimpleNamespace(observed=True, range_known=True, range_m=3., bearing_rad=0., since_obs_s=0.)
    monkeypatch.setattr(state.tracker, "step", lambda **kwargs: target)

    def step(image, source_ms=200, **observations):
        depth = {**dict(map=image, source_ms=source_ms, body_from_optical=MOUNT), **observations}
        return policy.step(detections={}, depth=depth, odom=None, config=config, state=state, dt=.1)
    return step


@pytest.mark.parametrize(("width", "height"), [(12, 48), (48, 12)])
def test_small_obstacle_stops_with_or_without_its_mount(drive, width, height):
    clear = np.full((480, 640), 1.5)
    image = clear.copy()
    image[240-height//2:240+height//2, 320-width//2:320+width//2] = .42
    assert drive(clear, 100).values[0] == pytest.approx(.30)
    unpaired = drive(image, paired_map=clear, paired_source_ms=100)
    assert unpaired.values == [0.] * 6
    assert "新深度" in unpaired.reason
    assert drive(image).values[0] == 0.


def test_unpaired_stop_survives_jitter_and_waits_for_a_clear_pair(drive):
    clear = np.full((480, 640), 1.5)

    def wall(range_m):
        frame = clear.copy()
        frame[:, 300:340] = range_m
        return frame

    for stamp, distance in [(200, .590), (220, .605), (240, .590), (260, .70)]:
        assert drive(wall(distance), stamp, paired_map=clear, paired_source_ms=100).values == [0.] * 6
    # A delayed pair captured before the last intrusion cannot clear it.
    assert drive(clear, 280, paired_map=clear, paired_source_ms=220).values == [0.] * 6
    # A registered clear image newer than the intrusion can resume, even
    # while a later image is still waiting for its own mount.
    assert drive(clear, 300, paired_map=wall(.70), paired_source_ms=260).values[0] > 0.


def test_obstruction_can_cancel_motion_when_no_pair_is_reusable(drive):
    clear = np.full((480, 640), 1.5)
    assert drive(clear, 100).values[0] > 0.
    close = clear.copy()
    close[216:264, 314:326] = .42
    result = drive(close, body_mount_required=True, body_from_optical=None)
    assert result.values == [0.] * 6
    assert "新深度" in result.reason


@pytest.mark.parametrize(("rate_hz", "age_ms", "fresh"), [
    (6, 300, True), (6, 301, False), (30, 101, False),
])
def test_reactive_velocity_respects_both_feedback_and_producer_budgets(monkeypatch, rate_hz, age_ms, fresh):
    monkeypatch.setattr(plugin.time, "time", lambda: 1000.)
    card = plugin.NaviPlugin({}, executor=None)
    card._adopt_odom_interface({"schema": "motus.odom/1", "rate_hz": rate_hz,
                                "timing": {"stamp_source": "robot", "max_measurement_delay_ms": 0}})
    sample = dict(schema="motus.odom/1", frame="body", stamp_ms=1000000 - age_ms,
                  twist=[.2, 0., 0., 0., 0., .1])
    card._on_string("odom", SimpleNamespace(data=json.dumps(sample)))
    card._state.commanded = (.1, 0., -.2)
    ego, measured = policy._ego_twist(card.observation()[2], card._state)
    assert measured is fresh
    assert ego == ((.2, 0., .1) if fresh else (.1, 0., -.2))

@pytest.mark.parametrize(("paired_range", "latest_range", "arrived"), [
    (.82, 1.50, True), (1.50, .82, False), (.82, .82, True),
])
def test_unpaired_target_range_can_only_veto_motion(paired_range, latest_range, arrived):
    config = policy.Config(half_width_m=.20, reactive_rear_m=.46,
                           reactive_intrinsics=(80, 40., 39.5), reactive_vertical_intrinsics=(60, 40., 29.5))
    state = policy.State(target="person")
    target = dict(name="person", confidence=.99, position=[0, 0], bbox_norm=[.45, .45, .55, .55])

    def image(distance):
        depth = np.full((60, 80), 2.5)
        depth[26:34, 34:46] = distance
        return depth

    depth = dict(map=image(latest_range), paired_map=image(paired_range), body_from_optical=MOUNT,
                 paired_source_ms=100, source_ms=200)
    for stamp in range(3):
        result = policy.step(detections=dict(objects=[target], timestamp=stamp),
                             depth=depth, odom=None, state=state, config=config, dt=.03)
    assert state.tracker.track.range_m == pytest.approx(paired_range)
    assert result.values == [0.] * 6
    assert (result.status == policy.ARRIVED) is arrived


def register_dynamic_camera(card):
    declaration = dict(schema="motus.camera_mount/1", mode="dynamic", length_unit="m",
                       parent_frame="base_footprint", child_frame="optical", transform_direction="body_from_camera",
                       topic="/mount", epoch="epoch", version="v1")
    vendor = dict(frame_id="optical", clock_id="camera", body_mount=declaration,
                  timestamp_semantics="source_capture_mapped",
                  clock_reference=dict(clock_id="host_realtime", domain_id="host", timestamp_basis="host_realtime"))
    camera = dict(schema="motus.camera/1", vendor=vendor, width=640, height=480,
                  K=[320., 0., 319.5, 0., 320., 239.5, 0., 0., 1.])
    card._adopt_camera({"/depth": camera}, {"depth_map": "/depth"})
    return declaration


def test_delayed_mount_reopens_wire_only_from_recent_registered_depth(monkeypatch):
    clock = [1000000]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0] / 1000.)
    card = plugin.NaviPlugin(dict(obstacle_stop_m=.60, half_width_m=.20, reactive_rear_m=.46), None)
    declaration = register_dynamic_camera(card)
    card._state.target = "person"
    clear = np.full((480, 640), 1.5)
    blocked = clear.copy()
    blocked[216:264, 314:326] = .42

    def tick(offset, image, mount_offset=None):
        clock[0] = 1000000 + offset
        card._on_string("odom", SimpleNamespace(data=json.dumps(
            dict(schema="motus.odom/1", frame="body", twist=[0.] * 6))))
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=offset, objects=[
            dict(name="person", confidence=.99, position=[0, 0], bbox_norm=[.45, .2, .55, .3])]))))
        card._set_depth_map(image, source_ms=clock[0], source_ns=clock[0] * 10**6)
        if mount_offset is not None:
            payload = dict(declaration, stamp_source="measurement", clock_id="camera", status="available",
                           stamp_ns=(1000000 + mount_offset) * 10**6, matrix=MOUNT.tolist())
            card._on_string("body_mount", SimpleNamespace(data=json.dumps(payload)))
        return card.next_command()

    tick(0, clear, 0)
    tick(30, clear)
    moving = tick(60, clear)
    assert moving["values"][0] > 0.
    assert moving["obs_stamp_ms"] == 1000000
    assert tick(90, blocked)["values"] == [0.] * 6
    assert tick(120, clear)["values"] == [0.] * 6
    resumed = tick(150, clear, 120)
    assert resumed["values"][0] > 0.
    assert resumed["obs_stamp_ms"] == 1000120
    assert resumed["ttl_ms"] == moving["ttl_ms"]
    assert tick(700, clear) is None


def test_registered_target_inside_standoff_still_allows_safe_alignment():
    config = policy.Config(half_width_m=.20, reactive_rear_m=.46,
                           reactive_intrinsics=(80, 40., 39.5), reactive_vertical_intrinsics=(60, 40., 29.5))
    state = policy.State(target="person")
    target = dict(name="person", confidence=.99, position=[.6, 0], bbox_norm=[.76, .45, .84, .55])
    near = np.full((60, 80), 2.5)
    near[26:34, 60:68] = .82
    for stamp in range(3):
        depth = dict(map=near.copy(), paired_map=near, body_from_optical=MOUNT,
                     paired_source_ms=100, source_ms=110 + stamp)
        result = policy.step(detections=dict(objects=[target], timestamp=stamp),
                             depth=depth, odom=None, state=state, config=config, dt=.03)
    assert result.values[0] == 0.
    assert result.values[5] < 0.


@pytest.fixture
def offset_target():
    config = policy.Config(half_width_m=.20, reactive_rear_m=.46,
                           reactive_intrinsics=(80, 40., 39.5), reactive_vertical_intrinsics=(60, 40., 29.5))
    state = policy.State(target="person")
    target = dict(name="person", confidence=.99, position=[.6, 0], bbox_norm=[.76, .45, .84, .55])

    def image(target_m=.82, front_m=None):
        frame = np.full((60, 80), 2.5)
        frame[26:34, 60:68] = target_m
        if front_m is not None:
            frame[22:40, 37:43] = front_m
        return frame

    def step(stamp, frame, *, pair=None, seen=True, dt=.03, mounted=True):
        depth = dict(map=frame, body_from_optical=MOUNT if mounted else None, body_mount_required=True, source_ms=stamp)
        if pair is not None:
            depth.update(paired_source_ms=pair[0], paired_map=pair[1])
        return policy.step(detections=dict(objects=[target] if seen else [], timestamp=stamp),
                           depth=depth, odom={"vx": 0., "vy": 0., "wz": 0.},
                           state=state, config=config, dt=dt)

    return state, image, step


def test_new_target_standoff_cannot_override_an_unregistered_front_obstruction(offset_target):
    _, image, step = offset_target
    near = image()
    for stamp in (80, 90, 100):
        step(stamp, near)
    assert step(200, image(front_m=.42), pair=(100, near)).values == [0.] * 6
    assert step(210, near, pair=(100, near)).values == [0.] * 6
    # Even a direct mount must be at least as recent as the front veto.
    assert step(190, near).values == [0.] * 6
    result = step(220, near, pair=(210, near))
    assert result.values[0] == 0. and result.values[5] < 0.


@pytest.mark.parametrize("detour", [False, True])
def test_missing_target_range_keeps_stop_before_search_or_detour(offset_target, detour):
    state, image, step = offset_target
    far, near = image(1.50), image()
    for stamp in (80, 90, 100):
        step(stamp, far)
    assert step(200, near, pair=(100, far)).values == [0.] * 6
    if detour:
        state.reactive.target_heading = -.3
        state.reactive.edge = (.75, .20)
        state.reactive.side = 1
        state.reactive.remaining = 1.2
    result = step(230, far, seen=False, dt=2.)
    assert result.values == [0.] * 6
    assert "目标" in result.reason
    assert result.status == policy.AVOIDING


def test_first_dynamic_mount_preserves_the_front_restart_margin(offset_target):
    _, image, step = offset_target
    assert step(100, image(1.5, .590), mounted=False).values == [0.] * 6
    # No confirmed track on this first mounted tick. It exits before steering.
    step(110, image(1.5, .615))
    for stamp in (120, 130, 140, 150, 160, 170):
        result = step(stamp, image(1.5, .615))
        if result.publishes:
            assert result.values[0] == 0.
    assert result.publishes
    assert step(180, image(1.5)).values[0] > 0.


@pytest.mark.parametrize("front", [False, True])
def test_older_unpaired_return_cannot_move_veto_time_backwards(offset_target, front):
    _, image, step = offset_target
    clear = image(1.5)
    intrusion = image(1.5, .42) if front else image(.82)
    for stamp in (80, 90, 100):
        step(stamp, clear)
    for stamp in (200, 180):
        assert step(stamp, intrusion, pair=(100, clear)).values == [0.] * 6
    assert step(210, clear, pair=(190, clear)).values == [0.] * 6
    assert step(240, clear, pair=(220, clear)).values[0] > 0.


@pytest.mark.parametrize(("rgb_frame", "rgb_lag_ms", "on_person"), [
    ("front_A", 0, True), ("other_B", 0, False), ("front_A", 1200, False), ("", 0, False),
    (None, 0, True),  # Older VOP only reports host publication time.
])
def test_person_mask_checks_camera_and_time_without_host_capture_clock(monkeypatch, rgb_frame, rgb_lag_ms, on_person):
    import zlib

    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    card._state.target = "person"
    obj = dict(name="person", position=[0., 0.], bbox_norm=[.35, .1, .65, .9], confidence=.95)
    frame = np.full((480, 640), 4000, "<u2")
    frame[48:432, 224:416] = 1720
    data = zlib.compress(frame.tobytes())
    masks = []
    original = policy.depth_mod.obstacle_samples

    def record_mask(*args, **kwargs):
        masks.append(kwargs.get("goal_surface") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(policy.depth_mod, "obstacle_samples", record_mask)
    for i in range(card._config.confirm_hits + 1):
        clock[0] += .1
        header = SimpleNamespace(frame_id="front_A", stamp=SimpleNamespace(sec=10, nanosec=100_000_000 * i))
        card._on_depth_map(SimpleNamespace(data=data, header=header))
        payload = dict(timestamp=clock[0], objects=[obj])
        if rgb_frame is not None:
            payload.update(capture_frame_id=rgb_frame, capture_stamp_ns=(10_000 + i * 100 - rgb_lag_ms) * 10**6)
        card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
        card.next_command()
    assert card._state.tracker.track.observed
    assert card.observation()[1]["source_ms"] is None  # Device time cannot register odometry.
    assert masks[-1] is on_person


def test_explicitly_unregistered_depth_stops_before_tracking_and_can_resume():
    config = policy.Config(reactive_unregistered_depth=True)
    state = policy.State(target="person", commanded=(.2, 0., -.1))
    obj = dict(name="person", position=[0., 0.], bbox_norm=[.4, .25, .6, .65], confidence=.99)
    depth = {"map": np.full((60, 80), 3.)}

    def step(stamp):
        return policy.step(detections=dict(timestamp=stamp, objects=[obj]), depth=depth,
                           odom=None, state=state, config=config, dt=.1)

    stop = step(1)
    assert stop.status == policy.BLIND and stop.values == [0.] * 6
    assert "配准" in stop.reason
    for stamp in range(2, 6):
        assert step(stamp).values is None
    assert state.tracker.track is None
    config.reactive_unregistered_depth = False
    for stamp in range(6, 12):
        moving = step(stamp)
    assert moving.values[0] > 0.


def test_calibrated_moving_camera_without_capture_mount_cannot_drive(monkeypatch):
    from test_navi_card import _FakeNode

    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    port = "/rig/depth/visual_depth"
    topic = "/rig/color/objects"
    camera = dict(schema="motus.camera/1", topic=port, id="rig/color", width=80, height=60,
                  K=[62., 0., 40., 0., 62., 30., 0., 0., 1.],
                  vendor=dict(registration_to_color="registered", body_mount_required=True))
    assert card.dispatch("navi", dict(action="start", input_topics=[topic, port],
                                      camera_info={port: camera}))["state"] == "running"
    assert card.dispatch("navi", dict(action="navigate_to", target="person"))["state"] == "running"
    obj = dict(name="person", confidence=.95, position=[.2, 0.], bbox_norm=[.5, .15, .7, .85])
    for tick in range(35):
        clock[0] += .1
        card._set_depth_map(np.full((60, 80), 3.))
        card._on_string("objects", SimpleNamespace(data=json.dumps(
            dict(timestamp=clock[0], objects=[obj] if tick < 8 else []))))
        packet = card.next_command()
        assert packet is None or not any(packet["values"])
    assert card._config.reactive_intrinsics == (80, 62., 40.)
    assert card.observation()[1]["body_mount_required"]
    assert "配对外参" in card._last_decision.reason


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("mount_first,delay_ms,blocked,ready", [
    (False, 30, False, False), (True, 0, False, False),
    (False, 550, False, False), (False, 30, True, False), (False, 30, False, True),
])
def test_fresh_pair_resumes_waiting_timer_before_next_period(monkeypatch, mount_first, delay_ms,
                                                           blocked, ready, previous):
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    pub = []
    resets = []
    card = plugin.NaviPlugin({}, None)
    card._running = True
    card._publisher = SimpleNamespace(publish=lambda msg: pub.append(json.loads(msg.data)))
    card._timer = SimpleNamespace(reset=lambda: resets.append(clock[0]), is_ready=lambda: ready)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(String=SimpleNamespace))
    mount = register_dynamic_camera(card)
    assert card._depth_mount_required is True
    assert card._navigate_to(dict(target="person", stop_distance_m=.60))["state"] == "running"

    def send(role, data):
        card._on_string(role, SimpleNamespace(data=json.dumps(data)))

    clear = np.full((480, 640), 2.)
    send("objects", dict(timestamp=clock[0], objects=[]))
    send("odom", dict(schema="motus.odom/1", frame="body", twist=[0.]*6))
    card._set_depth_map(clear, source_ms=1000000, source_ns=1000000000000)
    clock[0] += .1
    card._tick()
    assert card._last_decision.reason.endswith("等待深度的配对外参")
    assert not pub
    stamp = 1000140000000
    packet = dict(mount, stamp_source="measurement", clock_id="camera", status="available",
                  stamp_ns=stamp, matrix=MOUNT.tolist())
    if previous:
        packet.update(status="unavailable", stamp_ns=stamp + 10000000,
                      previous_measurement=dict(stamp_ns=stamp, matrix=packet.pop("matrix")))
    clock[0] = stamp / 1e9
    if mount_first:
        send("body_mount", packet)
    card._set_depth_map(clear, source_ms=stamp//10**6, source_ns=stamp)
    if blocked:
        clock[0] += .010
        closer = clear.copy()
        closer[216:264, 314:326] = .42
        card._set_depth_map(closer, source_ms=1000150, source_ns=1000150000000)
    if not mount_first:
        clock[0] += delay_ms / 1000.
        send("body_mount", packet)
    if previous:
        assert packet["stamp_ns"] not in card._depth_mounts
        assert card._paired_depth[0] == stamp
    if ready:
        assert not pub and not resets
        card._tick()  # A due timer handler can already be queued in the executor.
        assert len(pub) == 1 and any(pub[0]["values"])
        return
    if delay_ms > 500:
        assert not pub and not resets
        return
    assert len(pub) == len(resets) == 1
    if blocked:
        assert pub[0]["values"] == [0.] * 6
        return
    assert abs(pub[0]["values"][5]) > 0.
    assert pub[0]["obs_stamp_ms"] <= stamp//10**6
    send("body_mount", packet)
    assert len(pub) == 1


@pytest.mark.parametrize(("envelope", "measurement", "saved"), [
    ({}, {}, True),
    ({"epoch": "other"}, {}, False),
    ({"clock_id": "other"}, {}, False),
    ({"child_frame": "other"}, {}, False),
    ({"stamp_source": "receipt"}, {}, False),
    ({"stamp_ns": True}, {}, False),
    ({}, {"stamp_ns": 1000000001}, False),
    ({}, {"matrix": []}, False),
    ({}, {"epoch": "other"}, False),
    ({}, {"clock_id": "other"}, False),
    ({}, {"parent_frame": "other"}, False),
])
def test_previous_mount_respects_camera_identity_and_depth_registration(monkeypatch, envelope, measurement, saved):
    monkeypatch.setattr(plugin.time, "time", lambda: 1.)
    card = plugin.NaviPlugin({}, None)
    declaration = register_dynamic_camera(card)
    clear = np.full((60, 80), 2.)
    earlier, current = 900000000, 1000000000
    card._set_depth_map(clear, source_ms=900, source_ns=earlier, received_ms=900)
    card._set_depth_map(clear, source_ms=1000, source_ns=current, received_ms=1000)
    sample = dict(declaration, status="unavailable", stamp_source="measurement", clock_id="camera",
                  stamp_ns=current, previous_measurement={**dict(stamp_ns=earlier, matrix=MOUNT.tolist()), **measurement})
    card._on_string("body_mount", SimpleNamespace(data=json.dumps({**sample, **envelope})))
    assert set(card._depth_mounts) == ({earlier} if saved else set())
    # Reusing an older frame for the newer raw depth also requires measured motion.
    assert card.observation()[1]["body_from_optical"] is None


def test_historical_mount_keeps_its_own_accuracy_and_cannot_displace_recent_frames(monkeypatch):
    monkeypatch.setattr(plugin.time, "time", lambda: 1.)
    card = plugin.NaviPlugin({}, None)
    declaration = register_dynamic_camera(card)
    card._depth_vendor["body_mount"]["accuracy_validated"] = True
    common = dict(declaration, clock_id="camera", stamp_source="measurement", accuracy_validated=True)
    clear = np.full((60, 80), 2.)
    frames = [value * 10**6 for value in range(850, 901, 7)]

    def send(sample):
        card._on_string("body_mount", SimpleNamespace(data=json.dumps(sample)))

    for stamp in frames:
        card._set_depth_map(clear, source_ns=stamp, source_ms=stamp//10**6)
        send(dict(common, stamp_ns=stamp, status="available", matrix=MOUNT.tolist()))
    previous = dict(common, stamp_ns=1000000000, status="unavailable",
                    previous_measurement=dict(stamp_ns=frames[-1], matrix=np.eye(4).tolist()))
    assert plugin.camera_mod.capture_mount(card._depth_vendor, previous)[2] is False
    send(previous)
    assert np.array_equal(card._depth_mounts[frames[-1]], MOUNT)
    for older_ms in range(700, 740):
        previous["previous_measurement"]["stamp_ns"] = older_ms * 10**6
        send(previous)
    assert set(card._depth_mounts) == set(frames)
    assert set(card._depth_frames) == set(frames)
    for pending_ms in range(910, 950):
        previous["previous_measurement"]["stamp_ns"] = pending_ms * 10**6
        send(previous)
    assert set(frames) <= set(card._depth_mounts)
    assert len(card._depth_mounts) <= 32


def test_off_axis_close_person_aligns_before_declaring_arrival():
    """A confirmed person within stop_distance_m but off-axis must align first rather
    than returning ARRIVED prematurely on the fast path."""
    config = policy.Config(
        half_width_m=.20, reactive_rear_m=.46,
        stop_distance_m=1.0, arrive_align_tol=.15,
        reactive_intrinsics=(80, 40., 39.5), reactive_vertical_intrinsics=(60, 40., 29.5),
    )
    state = policy.State(target="person")
    off_axis = dict(name="person", confidence=.99, position=[.6, 0.], bbox_norm=[.76, .40, .84, .60])
    near = np.full((60, 80), 2.5)
    near[24:36, 60:68] = .75
    result = None
    for stamp in range(config.confirm_hits + 1):
        depth = dict(map=near.copy(), paired_map=near, body_from_optical=MOUNT,
                     paired_source_ms=100 + stamp * 100, source_ms=100 + stamp * 100)
        result = policy.step(detections=dict(objects=[off_axis], timestamp=.1 + stamp * .1),
                             depth=depth, odom={"vx": 0., "vy": 0., "wz": 0.},
                             state=state, config=config, dt=.1)
    assert result is not None
    assert not state.arrived
    assert result.status != policy.ARRIVED
    assert result.values is not None and result.values[0] == 0. and result.values[5] < 0.


def test_optional_body_mount_unavailable_falls_back_to_2d_camera_mode(monkeypatch):
    """When a camera advertises an optional body_mount topic without setting
    body_mount_required=True, unavailable TF falls back cleanly to 2D camera mode."""
    from test_navi_card import _FakeNode
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    port = "/rig/camera/head/depth"
    topic = "/rig/camera/head/objects"
    camera = dict(
        schema="motus.camera/1", topic=port, id="/rig/camera/rgbd/rectified",
        width=80, height=60, K=[62., 0., 40., 0., 62., 30., 0., 0., 1.],
        vendor=dict(
            registration="registered_rectified",
            body_mount=dict(
                schema="motus.camera_mount/1", topic="/rig/camera/rgbd/body_mount",
                parent_frame="base_footprint", child_frame="optical", mode="dynamic",
                transform_direction="body_from_camera", status="unavailable",
            ),
        ),
    )
    assert card.dispatch("navi", dict(action="start", input_topics=[topic, port],
                                      camera_info={port: camera}))["state"] == "running"
    assert card.dispatch("navi", dict(action="navigate_to", target="person"))["state"] == "running"
    obj = dict(name="person", confidence=.95, position=[0., 0.], bbox_norm=[.42, .15, .58, .85])
    packet = None
    for _ in range(5):
        clock[0] += .1
        card._set_depth_map(np.full((60, 80), 2.5))
        card._on_string("objects", SimpleNamespace(data=json.dumps(
            dict(timestamp=clock[0], objects=[obj]))))
        packet = card.next_command()
    assert not card.observation()[1]["body_mount_required"]
    assert packet is not None and packet["values"][0] > 0.


def test_depth_map_decodes_lazily_on_observation(monkeypatch):
    import zlib
    clock = [1000.0]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, None)
    decode_calls = []
    real_decode = plugin.depth_mod.decode

    def spy_decode(payload):
        decode_calls.append(len(payload))
        return real_decode(payload)

    monkeypatch.setattr(plugin.depth_mod, "decode", spy_decode)
    frame = np.full((480, 640), 2500, "<u2")
    raw = zlib.compress(frame.tobytes())
    for _ in range(5):
        card._on_depth_map(SimpleNamespace(data=raw, header=None))
    # High-rate depth callbacks must not decompress until observation() consumes the latest frame.
    assert decode_calls == []
    _, depth, _ = card.observation()
    assert len(decode_calls) == 1
    assert depth is not None and depth["map"].shape == (480, 640)
    # Repeated observation() on the same frame reuses the cached decode.
    _, depth2, _ = card.observation()
    assert len(decode_calls) == 1
    assert depth2 is not None

    # Corrupt compressed depth reports an error and yields depth=None.
    card._on_depth_map(SimpleNamespace(data=b"not-zlib", header=None))
    _, bad_depth, _ = card.observation()
    assert bad_depth is None
    assert "深度图解码失败" in card._last_error


def test_static_body_mount_skips_redundant_json_parsing(monkeypatch):
    card = plugin.NaviPlugin({}, None)
    card._static_depth_mount = np.eye(4)
    parse_calls = []
    real_loads = plugin.json.loads

    def spy_loads(text):
        parse_calls.append(text)
        return real_loads(text)

    monkeypatch.setattr(plugin.json, "loads", spy_loads)
    card._on_string("body_mount", SimpleNamespace(data='{"mode":"static"}'))
    assert parse_calls == []



