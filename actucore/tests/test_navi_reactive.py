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


@pytest.mark.parametrize(("gap", "can_pass"), [(.85, True), (.55, False)])
def test_door_width_uses_passage_clearance_instead_of_general_obstacle_buffer(gap, can_pass):
    obstacles = np.array([[.4, -gap / 2.], [.4, gap / 2.]])
    vx, wz = reactive.command(obstacles, .4, 2., reactive.Avoidance(),
                              front=0., rear=.6, half_width=.3, margin=.15,
                              speed=.4, yaw_limit=.6, braking=.5, hold=.45,
                              forward_floor=.08, yaw_floor=.04, yaw_gain=1.,
                              measured=(0., 0., 0.), dt=.1, forward_stop=.5)
    assert (vx > 0.) == can_pass
    assert wz == 0.


def test_mounted_depth_points_are_projected_in_body_axes():
    from plugins.navi import depth

    image = np.full((8, 4), np.nan)
    image[4, 3] = 2.
    mount = np.array([[0., 0., 1., .1], [-1., 0., 0., .2],
                      [0., -1., 0., 1.], [0., 0., 0., 1.]])
    points = depth.obstacle_columns(image, .7, (4, 4., 3.), body=(mount, (8, 4., 4.)))
    assert points == pytest.approx(np.array([[2.1, -.2]]))


@pytest.mark.parametrize("sign", [-1, 1])
def test_parallel_walls_keep_standoff_even_when_target_pulls_toward_nearer_wall(sign):
    f = np.array([.25, .42, .62, .82, 1.02])
    obstacles = np.column_stack((np.r_[f, f], sign * np.r_[np.full(5, .38), np.full(5, -.59)]))
    vx, wz = reactive.command(obstacles, -sign * .24, 2., reactive.Avoidance(),
                              front=0., rear=.6, half_width=.3, margin=.03,
                              speed=.35, yaw_limit=.6, braking=.45, hold=.55,
                              forward_floor=.03, yaw_floor=.01, yaw_gain=1.,
                              measured=(0., 0., 0.), dt=.1, forward_stop=.5)
    assert vx > 0.
    assert wz * sign > 0.


def test_dynamic_depth_waits_for_a_pair_and_reuses_it_for_newer_unpaired_frame(monkeypatch):
    import json
    from types import SimpleNamespace as NS
    from plugins.navi import plugin

    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
    clock = [1000.]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0])
    card = plugin.NaviPlugin({}, executor=None)
    declared = dict(schema="motus.camera_mount/1", mode="dynamic", length_unit="m",
                    parent_frame="base_link", child_frame="optical", transform_direction="body_from_camera",
                    topic="/mount", epoch="epoch", version="v1")
    vendor = dict(frame_id="optical", clock_id="camera", body_mount=declared,
                  timestamp_semantics="source_capture_mapped",
                  clock_reference=dict(clock_id="host_realtime", domain_id="host", timestamp_basis="host_realtime"))
    camera = dict(schema="motus.camera/1", vendor=vendor, width=80, height=60,
                  K=[40., 0., 40., 0., 40., 30., 0., 0., 1.])
    assert not card._adopt_camera({"/depth": camera}, {"depth_map": "/depth"})
    card._state.target = "person"
    monkeypatch.setattr(card._state.tracker, "step", lambda **_: NS(
        range_known=True, observed=True, range_m=3., bearing_rad=0., since_obs_s=0.,
    ))
    odom = NS(data=json.dumps(dict(schema="motus.odom/1", frame="body", twist=[.1, 0, 0, 0, 0, 0])))
    card._on_string("odom", odom)
    old = np.full((60, 80), 1.)
    new = np.full((60, 80), 2.)
    card._set_depth_map(old, source_ms=1000000, source_ns=1000000000000)
    assert card.next_command() is None
    assert card._seq == 0
    clock[0] += .1
    card._on_string("odom", odom)
    card._set_depth_map(new, source_ms=1000100, source_ns=1000100000000)
    mount = dict(declared, status="available", stamp_source="measurement", clock_id="camera",
                 stamp_ns=1000000000000, matrix=[[0,0,1,.1],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]])
    wrong_frame = dict(mount, stamp_ns=1000050000000)
    card._on_string("body_mount", NS(data=json.dumps(wrong_frame)))
    assert card.next_command() is None
    assert card._seq == 0
    card._on_string("body_mount", NS(data=json.dumps(mount)))
    _, depth, _ = card.observation()
    assert depth["map"] is new and depth["paired_map"] is old
    assert depth["paired_received_ms"] == 1000000
    assert depth["planar_delta"] == pytest.approx((.01, 0., 0.))
    message = card.next_command()
    assert message["values"][0] > 0.
    assert message["seq"] == 1


@pytest.mark.parametrize(("obstacle", "expected_yaw"), [(False, True), (True, False)])
def test_target_reacquisition_never_drives_forward(monkeypatch, obstacle, expected_yaw):
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           reactive_vertical_intrinsics=(60, 40., 29.5))
    state = policy.State(target="person")
    state.reactive.body_projection = True
    state.reactive.last_target_yaw = .2
    state.last_seen_side = -1.
    monkeypatch.setattr(state.tracker, "step", lambda **_: None)
    image = np.full((60, 80), 3.)
    if obstacle:
        image[:, 30:50] = .3
    mount = np.array([[0., 0., 1., .1], [-1., 0., 0., 0.],
                      [0., -1., 0., 1.], [0., 0., 0., 1.]])
    decision = policy.step(detections=None, depth={"map": image, "body_from_optical": mount},
                           odom=None, config=config, state=state, dt=.1)
    assert (decision.status == policy.SEARCHING) == expected_yaw
    if expected_yaw:
        assert decision.values[:5] == [0.] * 5
        assert decision.values[5] > 0.
    else:
        assert decision.values is None


def test_unpaired_frame_does_not_switch_the_active_body_reference(monkeypatch):
    from plugins.navi import policy

    state = policy.State(target="person")
    state.reactive.body_projection = True
    monkeypatch.setattr(state.tracker, "step", lambda **_: None)
    decision = policy.step(detections={}, depth={"map": np.full((60, 80), 3.)},
                           odom=None, config=policy.Config(reactive_experiment=True),
                           state=state, dt=.1)
    assert decision.values is None
    assert state.reactive.body_projection


def command_at_box(obstacles, bearing, state, measured=(0., 0., 0.)):
    return reactive.command(np.asarray(obstacles, dtype=float).reshape(-1, 2), bearing, 2., state,
                            front=0., rear=.46, half_width=.20, margin=.02, speed=.30,
                            yaw_limit=1., braking=.45, hold=1.25, forward_floor=0.,
                            yaw_floor=.04, yaw_gain=1., measured=measured, dt=.1,
                            forward_stop=.60)


@pytest.mark.parametrize("side", [-1, 1])
def test_box_selection_uses_passable_width_and_keeps_the_side(side):
    state = reactive.Avoidance()
    points = [[.95, side * r] for r in (-.32, -.25, -.18, -.11, -.05, 0., .06, .37, .43)]
    vx, wz = command_at_box(points, -side * .20, state)
    assert state.side == side
    assert vx > 0. and wz * side > 0.
    command_at_box([], -side * .75, state)
    assert state.side == side


def test_near_side_limits_forward_with_clear_central_strip():
    clear, _ = command_at_box([[1.10, 0.]], 0., reactive.Avoidance())
    limited, _ = command_at_box([[1.10, 0.], [.18, .25]], 0., reactive.Avoidance())
    assert 0. < limited < clear


def test_blocked_front_is_rechecked_without_revoking_safe_detour_turn(monkeypatch):
    from types import SimpleNamespace
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 40.),
                           half_width_m=.20, reactive_rear_m=.46)
    state = policy.State(target="person")
    state.reactive = reactive.Avoidance(side=-1, edge=(.45, .60), remaining=1.0, target_room=2.)
    target = SimpleNamespace(range_known=True, observed=True, range_m=3.,
                             bearing_rad=0., since_obs_s=0.)
    monkeypatch.setattr(state.tracker, "step", lambda **_: target)

    def columns(*_args, supported_surface=False, **_kwargs):
        # The foreground return lacks vertical support but still vetoes travel.
        return np.empty((0, 2)) if supported_surface else np.array([[.36, -.21]])

    monkeypatch.setattr(policy.depth_mod, "obstacle_columns", columns)
    result = policy.step(detections={}, depth={"map": np.full((60, 80), 4.),
                                               "planar_delta": (.01, 0., 0.)},
                         odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)
    assert result.values[0] == 0.
    assert result.values[5] < 0.


def test_lost_original_target_gets_a_return_turn_after_rear_clears(monkeypatch):
    from types import SimpleNamespace
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, half_width_m=.20, reactive_rear_m=.46)
    state = policy.State(target="person")
    target = [SimpleNamespace(range_known=True, observed=True, range_m=3.,
                              bearing_rad=-.36, since_obs_s=0., hue="green")]
    monkeypatch.setattr(state.tracker, "step", lambda **_: target[0])
    frame = np.full((60, 80), 4.)
    frame[:, 34:46] = .88
    odom = {"vx": 0., "vy": 0., "wz": 0.}
    policy.step(detections={}, depth={"map": frame}, odom=odom, config=config, state=state, dt=.1)
    assert state.reactive.edge is not None
    state.reactive.edge = (-1., .1)
    target[0] = None
    decision = policy.step(detections={}, depth={"map": np.full_like(frame, 4.)},
                           odom=odom, config=config, state=state, dt=.1)
    assert decision.values[0] == 0.
    assert decision.values[5] > 0.


def test_door_is_ignored_if_goal_can_be_reached_without_crossing():
    state = reactive.Avoidance()
    command_at_box([[.8, -.5], [.8, .32]], -.62, state)
    assert state.opening is None


def test_vertical_support_preserves_a_table_leg_and_discards_floor_columns():
    from plugins.navi import depth

    height, width = 60, 80
    down = (np.arange(height) - 30.) / 55.
    ground = np.divide(.42, down, out=np.full(height, 6.), where=down > 0.)
    image = np.repeat(ground[:, None], width, axis=1)
    image[24:, 61:65] = .65
    columns = depth.obstacle_columns(image, .7, supported_surface=True)
    assert np.allclose(columns[columns[:, 0] < 1., 0], [.65] * 4)


def test_detour_rechecks_fresh_box_edges_after_a_measured_side_closes():
    state = reactive.Avoidance()
    box = [[.85, side] for side in (-.12, -.06, 0., .06, .12)]
    command_at_box(box, .20, state)
    assert state.side == 1
    blocked = box + [[.83, -.45], [.85, -.40]]
    vx, wz = command_at_box(blocked, -.20, state, measured=(.12, 0., 0.))
    assert vx == 0.
    assert state.side == 1
    vx, wz = command_at_box(blocked, -.20, state)
    assert state.side == -1
    assert wz < 0.
    assert state.target_heading == pytest.approx(.20)


def test_lost_detour_track_is_rebuilt_near_saved_bearing():
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, half_fov_rad=.75)
    state = policy.State(target="person")
    state.reactive.target_heading = .05
    state.reactive.target_hue = "green"
    frame = np.full((60, 80), 2.8)
    objects = [
        {"name": "person", "confidence": .99, "position": [.9, 0.], "color": "red"},
        {"name": "person", "confidence": .90, "position": [-.1, 0.], "color": "yellow"},
    ]
    odom = {"vx": 0., "vy": 0., "wz": 0.}
    for tick in range(config.confirm_hits):
        result = policy.step(detections={"objects": objects, "timestamp": tick + 1},
                             depth={"map": frame}, odom=odom, config=config, state=state, dt=.1)
    assert state.tracker.track.hue == "yellow"
    assert state.reactive.target_heading is None
    assert result.values[0] > 0.


def test_detour_keeps_turn_direction_when_front_brake_clears_before_box():
    state = reactive.Avoidance(side=-1, axis=.35, edge=(.76, .55), edge_offset=.30,
                               remaining=1.1, target_heading=.35)
    vx, yaw = command_at_box([[1.15, .30]], 0., state)
    assert vx > 0.
    assert yaw <= 0.


def test_detour_cannot_turn_into_a_remembered_near_contact():
    state = reactive.Avoidance(side=-1, axis=0., edge=(.76, .55), edge_offset=.30,
                               near_front=(.02, .04), remaining=1.1, target_heading=.35)
    assert command_at_box([[1.15, .30]], 0., state) == (0., 0.)


def test_detour_turn_uses_observed_contact_not_the_inferred_box_edge():
    state = reactive.Avoidance(side=-1, edge=(.07, -.05), edge_offset=.30,
                               near_front=(.27, -.18), remaining=.9, target_heading=-.40)
    vx, yaw = command_at_box([[.27, .18]], 0., state)
    assert vx == 0.
    assert yaw < 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_observed_obstacle_steers_early_without_locking_a_detour(side):
    state = reactive.Avoidance()
    vx, yaw = command_at_box([[1.60, side * .24]], 0., state)
    assert vx > 0.
    assert yaw * side > 0.
    assert state.side == 0
    assert state.edge is None


def test_distant_obstacle_repulsion_weakens_and_stops_beyond_target():
    def steer(distance):
        return reactive.command(np.array([[distance, .24]]), 0., 3., reactive.Avoidance(),
                                front=0., rear=.46, half_width=.20, margin=.02, speed=.30,
                                yaw_limit=1., braking=.45, hold=1.25, forward_floor=0.,
                                yaw_floor=.04, yaw_gain=1., measured=(0., 0., 0.), dt=.1,
                                forward_stop=.60)[1]

    assert steer(1.60) > steer(2.25) > 0.
    assert steer(3.10) == 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_detour_can_lock_early_with_a_measured_passable_side(side):
    state = reactive.Avoidance()
    points = [[1.80, side * r] for r in (-.79, -.16, -.08, 0., .08, .16, .44)]
    vx, yaw = command_at_box(points, -.1 * side, state)
    assert vx > 0. and yaw * side > 0.
    assert state.side == side
    assert state.edge is not None
    assert state.edge[0] == pytest.approx(1.8)


def test_distant_box_with_unknown_side_clearance_does_not_lock():
    state = reactive.Avoidance()
    box = [[1.8, r] for r in (-.16, -.08, 0., .08, .16)]
    vx, _ = command_at_box(box, 0., state)
    assert vx > 0.
    assert state.side == 0
    assert state.edge is None
