import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import reactive  # noqa: E402


@pytest.mark.parametrize("side", [-1, 1])
def test_turns_away_from_near_side(side):
    obstacles = np.array([[0.85, side * 0.36]])
    vx, wz = reactive.command(obstacles, 0., 2., reactive.Avoidance(),
                              front=.25, rear=.25, half_width=.25, margin=.05,
                              speed=.4, yaw_limit=.6, braking=.5, hold=.45,
                              forward_floor=.08, yaw_floor=.04, yaw_gain=1.,
                              measured=(0., 0., 0.), dt=.1)
    assert vx > 0.
    assert wz * side > 0.


def test_centered_opening_keeps_forward_and_resists_target_offset():
    obstacles = np.array([[.8, -.4], [.8, .4]])
    vx, wz = reactive.command(obstacles, .35, 2., reactive.Avoidance(),
                              front=.25, rear=.25, half_width=.25, margin=.05,
                              speed=.4, yaw_limit=.6, braking=.5, hold=.45,
                              forward_floor=.08, yaw_floor=.04, yaw_gain=1.,
                              measured=(0., 0., 0.), dt=.1)
    assert vx > 0.
    assert abs(wz) < .10


def test_front_obstacle_inside_stop_line_allows_only_turning():
    obstacles = np.array([[.45, 0.]])
    vx, wz = reactive.command(obstacles, 0., 1., reactive.Avoidance(),
                              front=.25, rear=.25, half_width=.25, margin=.05,
                              speed=.4, yaw_limit=.6, braking=.5, hold=.45,
                              forward_floor=.08, yaw_floor=.04, yaw_gain=1.,
                              measured=(.3, 0., 0.), dt=.1, forward_stop=.50)
    assert vx == 0.
    assert wz != 0.


def test_brake_cap_reserves_latency_and_never_lifts_below_floor():
    vx, _ = reactive.command(np.empty((0, 2)), 0., .07, reactive.Avoidance(),
                             front=.25, rear=.25, half_width=.25, margin=.05,
                             speed=.4, yaw_limit=.6, braking=.5, hold=.8,
                             forward_floor=.10, yaw_floor=.04, yaw_gain=1.,
                             measured=(0., 0., 0.), dt=.1)
    assert vx == 0.
    assert math.isclose(reactive.braking_speed(.3, .5, .4), .38309518948453)


def test_closed_opening_reserves_the_forward_stop_line():
    obstacles = np.array([[.65, -.27], [.65, .27]])
    vx, wz = reactive.command(obstacles, 0., 2., reactive.Avoidance(),
                              front=.25, rear=.25, half_width=.25, margin=.05,
                              speed=.4, yaw_limit=.6, braking=.5, hold=.45,
                              forward_floor=.08, yaw_floor=.04, yaw_gain=1.,
                              measured=(0., 0., 0.), dt=.1,
                              forward_stop=.70)
    assert (vx, wz) == (0., 0.)


def test_opening_holds_centering_when_jambs_leave_the_frame():
    state = reactive.Avoidance(opening=(.15, 0., .85))
    vx, wz = reactive.command(np.empty((0, 2)), .38, 2., state,
                              front=.25, rear=.25, half_width=.25, margin=.05,
                              speed=.4, yaw_limit=.6, braking=.5, hold=.45,
                              forward_floor=.08, yaw_floor=.04, yaw_gain=1.,
                              measured=(.2, 0., 0.), dt=.1)
    assert vx > 0. and wz == 0.
    assert state.opening is not None


def test_main_reactive_policy_publishes_only_forward_and_yaw(monkeypatch):
    from types import SimpleNamespace
    from plugins.navi import policy

    target = SimpleNamespace(
        range_known=True, observed=True, range_m=3., bearing_rad=.13, since_obs_s=0.,
    )
    state = policy.State(target="person")
    monkeypatch.setattr(state.tracker, "step", lambda **_: target)
    config = policy.Config(reactive_experiment=True, use_lateral=True)
    decision = policy.step(
        detections={}, depth={"map": np.full((60, 80), 3.)}, odom=None,
        config=config, state=state, dt=.1,
    )
    assert decision.values[0] > 0.
    assert decision.values[1:5] == [0.] * 4
    assert decision.values[5] < 0.


def test_main_card_uses_reactive_mode_and_depth_receipt_on_wire(monkeypatch):
    from plugins.navi import plugin

    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({"use_lateral": True}, executor=None)
    card._state.target = "person"
    depth = np.full((60, 80), 3.)
    for _ in range(card._config.confirm_hits + 1):
        card._set_depth_map(depth)
        depth_ms = int(clock[0] * 1000)
        clock[0] += .05
        card._objects_ms = int(clock[0] * 1000)
        card._objects = {"objects": [
            {"name": "person", "confidence": .95, "position": [.20, 0.]},
        ]}
        message = card.next_command()
        clock[0] += .05
    assert message["values"][0] > 0.
    assert message["values"][1:5] == [0.] * 4
    assert message["values"][5] < 0.
    assert message["obs_stamp_ms"] == depth_ms


@pytest.mark.parametrize(("setting", "enabled"), [(None, True), ("0", False), ("1", True)])
def test_card_reactive_rollout_default_and_override(monkeypatch, setting, enabled):
    from plugins.navi import plugin

    if setting is None:
        monkeypatch.delenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", raising=False)
    else:
        monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", setting)
    card = plugin.NaviPlugin({}, executor=None)
    assert card._config.reactive_experiment is enabled


def test_main_reactive_keeps_forward_stop_line_when_target_is_close(monkeypatch):
    from types import SimpleNamespace
    from plugins.navi import policy

    target = SimpleNamespace(
        range_known=True, observed=True, range_m=.60, bearing_rad=0., since_obs_s=0.,
    )
    state = policy.State(target="person")
    monkeypatch.setattr(state.tracker, "step", lambda **_: target)
    config = policy.Config(reactive_experiment=True, stop_distance_m=.40, obstacle_stop_m=.60)
    decision = policy.step(
        detections={}, depth={"map": np.full((60, 80), .60)}, odom=None,
        config=config, state=state, dt=.1,
    )
    assert decision.values[0] == 0.


def test_calibrated_columns_use_principal_point_and_pixel_centres():
    from plugins.navi import depth

    image = np.full((8, 4), np.nan)
    image[3:6, 3] = 2.
    assert depth.obstacle_columns(image, .7, (8, 4., 6.5)) == pytest.approx(np.array([[2., 0.]]))


def test_delayed_depth_registration_compensates_forward_and_yaw():
    from plugins.navi import odom, reactive

    samples = [(1000, (.4, 0., 0.)), (1100, (0., 0., math.pi / 2))]
    correction = odom.planar_delta(samples, 1000, 1200, 100)
    assert correction == pytest.approx((.04, 0., math.pi / 20))
    registered = reactive.register_depth(np.array([[1.04, 0.]]), correction)
    assert registered == pytest.approx(np.array([[math.cos(math.pi / 20), math.sin(math.pi / 20)]]))
    assert odom.planar_delta(samples, 999, 1200, 100) is None
    assert odom.planar_delta(samples, 1000, 1201, 100) is None


def test_bound_depth_header_registers_once_and_cannot_refresh_on_repeat(monkeypatch):
    import json
    from types import SimpleNamespace as NS
    from plugins.navi import plugin

    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    monkeypatch.setattr(plugin.depth_mod, "decode", lambda _: np.full((60, 80), 1.))
    card = plugin.NaviPlugin({}, executor=None)
    declaration = {"schema": "motus.camera/1", "width": 80, "K": [40., 0., 42., 0., 40., 30., 0., 0., 1.],
                   "vendor": {"timestamp_source": "driver_receive"}}
    assert not card._adopt_camera({"/depth": declaration}, {"depth_map": "/depth"})
    assert card._config.reactive_intrinsics == (80, 40., 42.)

    sample = NS(data=json.dumps({"schema": "motus.odom/1", "frame": "body",
                                "twist": [.4, None, None, None, None, 0.]}))
    card._on_string("odom", sample)
    clock[0] = 1000.25
    card._on_string("odom", sample)
    message = NS(data=b"depth", header=NS(stamp=NS(sec=1000, nanosec=0)))
    card._on_depth_map(message)
    _, depth, _ = card.observation()
    assert depth["received_ms"] == 1000250
    assert depth["source_ms"] == 1000000
    assert depth["planar_delta"] == pytest.approx((.1, 0., 0.))

    clock[0] = 1000.75
    card._on_depth_map(message)
    assert card.observation()[1]["received_ms"] == 1000250
    clock[0] = 1000.76
    assert card.observation()[1] is None


def test_registered_obstacle_can_stop_before_unregistered_range_reaches_stop_line(monkeypatch):
    from types import SimpleNamespace
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, obstacle_stop_m=.6)
    target = SimpleNamespace(range_known=True, observed=True, range_m=3., bearing_rad=0., since_obs_s=0.)
    depth = np.full((60, 80), 4.)
    depth[:, 30:50] = .75
    for translation, expect_motion in ((None, True), ((.20, 0., 0.), False)):
        state = policy.State(target="person")
        monkeypatch.setattr(state.tracker, "step", lambda **_: target)
        decision = policy.step(detections={}, depth={"map": depth, "planar_delta": translation},
                               odom=None, config=config, state=state, dt=.1)
        assert (decision.values[0] > 0.) == expect_motion


def test_depth_gap_does_not_replace_or_renew_a_moving_packet(monkeypatch):
    from types import SimpleNamespace as NS
    from plugins.navi import plugin, policy

    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    card._state.target = "person"
    target = NS(range_known=True, range_m=3., bearing_rad=0., observed=True, since_obs_s=0.)
    monkeypatch.setattr(card._state.tracker, "step", lambda **_: target)
    card._objects = {}
    card._objects_ms = int(clock[0] * 1000)
    card._set_depth_map(np.full((60, 80), 3.))
    moving = card.next_command()
    assert moving["values"][0] > 0.

    clock[0] += .6
    assert card.next_command() is None
    assert card._last_decision.status == policy.BLIND
    assert card._seq == moving["seq"]

    card._objects_ms = int(clock[0] * 1000)
    obstacle = np.full((60, 80), 3.)
    obstacle[:, 30:50] = .5
    card._set_depth_map(obstacle)
    stop = card.next_command()
    assert stop["values"][0] == 0.
    assert stop["seq"] == moving["seq"] + 1


def test_depth_transport_and_receipt_age_have_separate_deadlines(monkeypatch):
    from plugins.navi import plugin

    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    image = np.full((60, 80), 3.)
    card._set_depth_map(image, source_ms=999000)
    clock[0] = 1000.3
    assert card.observation()[1]["source_ms"] == 999000

    card._set_depth_map(image, source_ms=999050)
    assert card.observation()[1] is None


def test_forward_stop_holds_through_clearance_jitter(monkeypatch):
    from types import SimpleNamespace
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, obstacle_stop_m=.5)
    target = SimpleNamespace(range_known=True, observed=True, range_m=3., bearing_rad=0., since_obs_s=0.)
    state = policy.State(target="person")
    monkeypatch.setattr(state.tracker, "step", lambda **_: target)
    for clearance, should_move in ((.49, False), (.515, False), (.54, True)):
        depth = np.full((60, 80), 4.)
        depth[:, 30:50] = clearance
        decision = policy.step(detections={}, depth={"map": depth},
                               odom=None, config=config, state=state, dt=.1)
        assert (decision.values[0] > 0.) == should_move
