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
    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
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
    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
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
