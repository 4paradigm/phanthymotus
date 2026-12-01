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
