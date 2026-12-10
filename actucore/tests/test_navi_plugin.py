import json
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.navi import plugin, policy  # noqa: E402


def wire_card(monkeypatch, moving_floor):
    card = plugin.NaviPlugin({"confirm_hits": 1, "vx_max": .07}, executor=None)
    card._state.target = "person"
    card._descriptor = {"limits": {
        "min_magnitude": [0., 0., 0., 0., 0., .50],
        "min_magnitude_moving": [moving_floor, 0., 0., 0., 0., .04],
    }}
    policy.adopt_limits(card._config, card._descriptor)
    return card


def observe_person(card, now, offset):
    card._objects_ms = int(now * 1000)
    card._objects = {"timestamp": now, "objects": [
        {"name": "person", "confidence": .95, "position": [offset, 0.]},
    ]}
    card._set_depth_map(np.full((60, 80), 3.))


@pytest.mark.parametrize("moving_floor", [.10, .16])
@pytest.mark.parametrize(("offset", "static_yaw"), [(.312, -.50), (.10, 0.)])
def test_unexecutable_forward_uses_static_yaw_and_wire_feedback(monkeypatch, moving_floor, offset, static_yaw):
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = wire_card(monkeypatch, moving_floor)
    observe_person(card, clock[0], offset)
    card.next_command()
    clock[0] += .1
    observe_person(card, clock[0], offset)
    packet = card.next_command()
    assert packet["values"] == [0., 0., 0., 0., 0., static_yaw]
    assert card._last_decision.values == packet["values"]
    assert card._info()["last"]["values"] == packet["values"]
    assert policy._ego_twist({"vy": .03}, card._state) == ((0., .03, static_yaw), False)
    assert card._last_decision.status == policy.AVOIDING
    assert "前进速度" in card._last_decision.reason
    if not static_yaw:
        assert "原地转向未达执行阈值" in card._info()["last"]["reason"]

    clock[0] += 1.
    assert card.next_command() is None
    assert card._last_decision.values is None
    assert card._state.commanded == (0., 0., 0.)


def test_ten_seconds_of_blocked_wire_commands_expires_navigation(monkeypatch):
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = wire_card(monkeypatch, .10)
    packets = []
    for tick in range(121):
        clock[0] = 1000. + tick / 10.
        observe_person(card, clock[0], 0.)
        packet = card.next_command()
        if packet is not None:
            packets.append(packet)
    assert card._last_decision.status == policy.FAILED
    assert 98 <= len(packets) <= 100
    assert all(packet["values"] == [0.] * 6 for packet in packets)
    assert card._state.idle_for_s == pytest.approx(10., abs=.1)
    assert card._state.commanded == (0., 0., 0.)
    assert "前进速度" in card._state.failed_reason


@pytest.mark.parametrize(("offset", "static_yaw"), [(.312, -.50), (.10, 0.)])
def test_front_restart_veto_uses_static_steering_error(monkeypatch, offset, static_yaw):
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = wire_card(monkeypatch, 0.)
    observe_person(card, clock[0], offset)
    card.next_command()
    clock[0] += .1
    observe_person(card, clock[0], offset)
    card._state.reactive.front_blocked = True
    monkeypatch.setattr(policy, "_clearance", lambda *args: (.515, 1.))
    assert card.next_command()["values"] == [0., 0., 0., 0., 0., static_yaw]


@pytest.mark.parametrize("forward_floor", [0., .05])
@pytest.mark.parametrize(("offset", "yaw_cause"), [
    (.312, "原地转向净空不足"), (.10, "原地转向未达执行阈值"), (0., ""),
])
def test_stopped_packet_reports_only_the_decisive_turn_gate(monkeypatch, forward_floor, offset, yaw_cause):
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = wire_card(monkeypatch, .10)
    card._config.half_width_m = .20
    card._config.reactive_rear_m = .46
    card._config.floor_vx = forward_floor
    # Symmetric near-rear obstacles limit advance and block a pivot without
    # producing any steering request of their own.
    points = np.array([[-.40, -.24], [-.40, .24], [4., 0.]])
    monkeypatch.setattr(policy.depth_mod, "obstacle_samples", lambda *args, **kwargs: (points, None))
    for tick in range(2):
        clock[0] = 1000. + .1 * tick
        observe_person(card, clock[0], offset)
        packet = card.next_command()
    assert packet["values"] == [0.] * 6
    reason = card._info()["last"]["reason"]
    assert "前进速度低于底盘下限" in reason
    for cause in ("原地转向净空不足", "原地转向未达执行阈值"):
        assert (cause in reason) == (cause == yaw_cause)


@pytest.mark.parametrize(("search_rate", "cause"), [(.7, "原地转向净空不足"), (.1, "原地转向未达执行阈值")])
def test_missing_target_reports_why_a_requested_pivot_is_silent(monkeypatch, search_rate, cause):
    card = wire_card(monkeypatch, 0.)
    card._config.search_rate = search_rate
    card._config.reactive_intrinsics = (80, 40., 39.5)
    card._config.reactive_vertical_intrinsics = (60, 40., 29.5)
    card._state.last_seen_side = -1.
    card._state.reactive.last_target_yaw = .30
    mount = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                      [0., -1., 0., .42], [0., 0., 0., 1.]])
    monkeypatch.setattr(card, "observation", lambda: (
        {}, {"map": np.full((60, 80), .20), "body_from_optical": mount}, None))
    assert card.next_command() is None
    assert cause in card._info()["last"]["reason"]


@pytest.fixture
def publisher_tick(monkeypatch):
    class Publisher:
        failed = False
        packets = []

        def publish(self, payload):
            if self.failed:
                raise RuntimeError("ROS publisher refused this packet")
            self.packets.append(json.loads(payload.data))

    messages = ModuleType("std_msgs.msg")
    messages.String = type("String", (), {})
    monkeypatch.setitem(sys.modules, "std_msgs.msg", messages)
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = wire_card(monkeypatch, 0.)
    card._running = True
    card._ttl_ms = 200
    card._publisher = publisher = Publisher()

    def tick(ms, distance=3., offset=.312, failed=False):
        clock[0] = 1000. + ms / 1000.
        observe_person(card, clock[0], offset)
        card._set_depth_map(np.full((60, 80), distance))
        publisher.failed = failed
        card._tick()

    return card, publisher, tick


def test_failed_publications_use_only_the_unexpired_successful_packet(publisher_tick, monkeypatch):
    card, publisher, tick = publisher_tick
    tick(0)
    tick(100)
    successful = publisher.packets[-1]
    sent = tuple(successful["values"][i] for i in (0, 1, 5))
    tick(200, offset=-.312, failed=True)
    assert card._state.commanded == sent
    assert card._last_decision.values is None
    ego_samples = []
    track = card._state.tracker.step

    def record(**inputs):
        ego_samples.append(inputs["ego"])
        return track(**inputs)

    monkeypatch.setattr(card._state.tracker, "step", record)
    tick(310, offset=-.312, failed=True)
    assert card._state.commanded == (0., 0., 0.)
    # Only the first 100 ms of the 110 ms interval were covered by the TTL.
    assert ego_samples[-1] == pytest.approx(tuple(v * 100 / 110 for v in sent))
    assert card._published == 1
    tick(400, offset=.312)
    assert card._published == 2
    assert publisher.packets[-1]["seq"] == successful["seq"] + 3
    assert card._state.commanded == tuple(publisher.packets[-1]["values"][i] for i in (0, 1, 5))


def test_publisher_failure_reaches_idle_timeout_without_driver_motion(publisher_tick):
    card, publisher, tick = publisher_tick
    for index in range(121):
        tick(index * 100, failed=True)
    assert not publisher.packets
    assert card._state.commanded == (0., 0., 0.)
    assert card._last_decision.status == policy.FAILED
    assert "ROS publisher refused" in card._last_decision.reason


def test_arrival_requires_successfully_publishing_the_terminal_stop(publisher_tick):
    card, publisher, tick = publisher_tick
    tick(0, distance=.82, offset=0.)
    tick(100, distance=.82, offset=0., failed=True)
    assert not card._state.arrived
    assert card._last_decision.status != policy.ARRIVED
    assert not publisher.packets
    # The outstanding zero takes precedence even if the next detection is far.
    tick(200, distance=3., offset=.5)
    assert card._state.arrived
    assert card._last_decision.status == policy.ARRIVED
    assert publisher.packets[-1]["values"] == [0.] * 6
    tick(300)
    assert len(publisher.packets) == 1


def test_failed_depth_stop_is_delivered_before_clear_path_can_resume(publisher_tick, monkeypatch):
    card, publisher, tick = publisher_tick
    tick(0)
    tick(100)
    assert publisher.packets[-1]["values"][0] > 0.
    with monkeypatch.context() as mp:
        mp.setattr(card, "observation", lambda: (None, {"map": np.zeros((60, 80))}, None))
        tick(200, failed=True)
    tick(300)
    assert publisher.packets[-1]["values"] == [0.] * 6
    tick(400)
    assert publisher.packets[-1]["values"][0] > 0.


def test_new_navigation_does_not_retry_the_previous_actions_arrival(publisher_tick):
    card, publisher, tick = publisher_tick
    tick(0, distance=.82, offset=0.)
    tick(100, distance=.82, offset=0., failed=True)
    card._navigate_to({"target": "person"})
    tick(200)
    tick(300)
    assert len(publisher.packets) == 1
    assert publisher.packets[-1]["values"][0] > 0.
    assert not card._state.arrived


@pytest.mark.parametrize(("provided", "floor"), [({}, .60), ({"obstacle_stop_m": .50}, .50)])
def test_default_stop_distance_matches_the_operating_profile(monkeypatch, provided, floor):
    card = plugin.NaviPlugin(dict(provided, confirm_hits=1), None)
    assert card._info()["config"]["obstacle_stop_m"] == floor
    card._state.target = "person"
    card._config.reactive_intrinsics = (80, 40., 39.5)
    card._config.reactive_vertical_intrinsics = (60, 40., 29.5)
    clear = np.full((60, 80), 3.)
    latest = clear.copy()
    latest[:, 30:50] = .55
    mount = np.array([[0., 0., 1., .23], [-1., 0., 0., 0.],
                      [0., -1., 0., .42], [0., 0., 0., 1.]])
    objects = {"objects": [{"name": "person", "confidence": .99, "position": [.8, 0.]}]}
    depth = dict(map=latest, paired_map=clear, body_from_optical=mount, source_ms=200, paired_source_ms=100)
    monkeypatch.setattr(card, "observation", lambda: (objects, depth, None))
    for tick in range(2):
        objects["timestamp"] = tick
        packet = card.next_command()
    assert (packet["values"][0] > 0.) == (floor == .50)


def test_observation_accepts_ego_registered_lidar_depth_between_500ms_and_800ms():
    """With fresh odom ego-motion registration, LiDAR depth up to 800ms old stays valid
    instead of dropping into blind pauses; without fresh odom, >500ms is still rejected.
    """
    card = plugin.NaviPlugin({}, None)
    card._config.reactive_experiment = True
    card._config.max_obs_age_ms = 500
    card._config.max_depth_age_ms = None
    now_ms = int(time.time() * 1000)
    card._set_depth_map(np.full((60, 80), 1.5, dtype=np.float32),
                        received_ms=now_ms - 650, source_ms=now_ms - 650)
    _, depth_no_odom, _ = card.observation()
    assert depth_no_odom is None

    for dt_ms in range(700, -1, -50):
        card._motion_samples.append((now_ms - dt_ms, (0.2, 0.0, 0.0)))
    card._odom = {"vx": 0.2, "vy": 0.0, "wz": 0.0}
    card._odom_ms = now_ms - 20
    _, depth_with_odom, _ = card.observation()
    assert depth_with_odom is not None and depth_with_odom.get("planar_delta") is not None

    # Depth older than 750 ms (e.g. 820 ms, past Tianyi's 800 ms gate) must be rejected
    card2 = plugin.NaviPlugin({}, None)
    card2._config.reactive_experiment = True
    card2._config.max_obs_age_ms = 500
    card2._config.max_depth_age_ms = None
    for dt_ms in range(900, -1, -50):
        card2._motion_samples.append((now_ms - dt_ms, (0.2, 0.0, 0.0)))
    card2._odom = {"vx": 0.2, "vy": 0.0, "wz": 0.0}
    card2._odom_ms = now_ms - 20
    card2._set_depth_map(np.full((60, 80), 1.5, dtype=np.float32),
                         received_ms=now_ms - 820, source_ms=now_ms - 820)
    _, depth_too_old, _ = card2.observation()
    assert depth_too_old is None


def test_command_obs_stamp_uses_host_source_ms_and_reports_unvalidated_mount():
    """Command obs_stamp_ms must reflect the depth capture source_ms rather than
    receipt time, and an unvalidated body_mount must surface in degraded notes.
    """
    card = plugin.NaviPlugin({}, None)
    card._running = True
    card._config.reactive_experiment = True
    card._depth_header_host_time = True
    now = time.time()
    now_ms = int(now * 1000)
    source_ms = now_ms - 600
    depth = {"source_ms": source_ms, "received_ms": now_ms}
    decision = policy.Decision([0.2, 0., 0., 0., 0., 0.], policy.APPROACHING, "test")
    card._objects_ms = now_ms
    msg = card._message_for(decision, depth, now)
    assert msg["obs_stamp_ms"] == source_ms

    card._depth_mount_validated = False
    assert any("accuracy_validated=false" in note for note in card._degradations())


def test_publish_failure_logging_is_throttled_and_logs_recovery(monkeypatch, caplog):
    import logging
    import sys
    import types
    import numpy as np
    from plugins.navi import plugin, policy

    fake_std = types.ModuleType("std_msgs")
    fake_msg = types.ModuleType("std_msgs.msg")

    class _Str:
        data = ""

    fake_msg.String = _Str
    fake_std.msg = fake_msg
    monkeypatch.setitem(sys.modules, "std_msgs", fake_std)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", fake_msg)

    clock = [1000.0]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    card._config.reactive_experiment = True
    card._state.target = "person"
    monkeypatch.setattr(
        policy, "decide_command",
        lambda **_: policy.Decision([0.2, 0., 0., 0., 0., 0.], policy.APPROACHING, "go"),
    )
    monkeypatch.setattr(card, "observation", lambda: ({}, {"map": np.full((60, 80), 3.)}, None))

    fail = [True]

    class _Pub:
        def publish(self, _msg):
            if fail[0]:
                raise RuntimeError("dds disconnected")

    pub = _Pub()
    with caplog.at_level(logging.INFO, logger=plugin.__name__):
        for _ in range(105):
            clock[0] += 0.1
            card._state.idle_for_s = 0.0
            card._next_command(publisher=pub)
        fail[0] = False
        clock[0] += 0.1
        card._state.idle_for_s = 0.0
        card._next_command(publisher=pub)

    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "navi publish failed" in r.getMessage()]
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and "navi publish recovered" in r.getMessage()]
    assert len(warns) == 2  # 1st and 100th failures only
    assert "count=1" in warns[0] and "count=100" in warns[1]
    assert len(infos) == 1 and "105" in infos[0]


@pytest.mark.parametrize(
    ("footprint", "expected_rear"),
    [
        ({"half_width": 0.30, "half_length": 0.15, "source": "vendor-spec"}, 0.60),
        ({"half_width": 0.25, "half_length": 0.31, "source": "estimate"}, 0.62),
        ({"half_width": 0.25, "source": "estimate"}, None),
    ],
)
def test_plugin_start_preserves_width_floor_when_adopting_half_length(footprint, expected_rear):
    """NaviPlugin.start() must not overwrite policy's width floor with a shorter 2*half_length."""
    card = plugin.NaviPlugin({}, executor=None)
    card._open_publisher = lambda: None
    card._bind_inputs = lambda *args, **kwargs: (
        {"objects": "/robot/objects", "depth_map": "/robot/depth", "depth_summary": "",
         "odom": "", "image": "", "unknown": [], "body_mount": ""},
        None,
    )
    descriptor = {
        "control_interface": "motus.control/1",
        "mode": "twist",
        "dof": 6,
        "joint_names": ["vx", "vy", "vz", "wx", "wy", "wz"],
        "units": {"linear": "m/s", "angular": "rad/s", "time": "s"},
        "limits": {"lower": [-1.0] * 6, "upper": [1.0] * 6},
        "rate": {"max_hz": 20, "expected_hz": 10, "watchdog_ms": 300},
        "footprint": footprint,
        "force_torque": None,
    }
    try:
        res = card.dispatch("navi", {
            "action": "start",
            "input_topics": ["/robot/objects", "/robot/depth"],
            "control_interface": descriptor,
        })
        assert res["state"] == "running"
        assert card._config.half_width_m == pytest.approx(footprint["half_width"])
        if expected_rear is None:
            assert card._config.reactive_rear_m is None
        else:
            assert card._config.reactive_rear_m == pytest.approx(expected_rear)
    finally:
        card.dispatch("navi", {"action": "stop"})
