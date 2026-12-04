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
    card._set_depth_map(new, source_ms=1000100, source_ns=1000100000000, frame_id="next_optical")
    mount = dict(declared, status="available", stamp_source="measurement", clock_id="camera",
                 stamp_ns=1000000000000, matrix=[[0,0,1,.1],[-1,0,0,0],[0,-1,0,1],[0,0,0,1]])
    wrong_frame = dict(mount, stamp_ns=1000050000000)
    card._on_string("body_mount", NS(data=json.dumps(wrong_frame)))
    assert card.next_command() is None
    assert card._seq == 0
    card._on_string("body_mount", NS(data=json.dumps(mount)))
    _, depth, _ = card.observation()
    assert depth["map"] is new and depth["paired_map"] is old
    assert depth["frame_id"] == "next_optical" and depth["paired_frame_id"] == "optical"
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


def command_at_box(obstacles, bearing, state, measured=(0., 0., 0.), **overrides):
    settings = dict(front=0., rear=.46, half_width=.20, margin=.02, speed=.30,
                    yaw_limit=1., braking=.45, hold=1.25, forward_floor=0.,
                    yaw_floor=.04, yaw_gain=1., measured=measured, dt=.1,
                    forward_stop=.60)
    return reactive.command(np.asarray(obstacles, dtype=float).reshape(-1, 2),
                            bearing, 2., state, **(settings | overrides))


@pytest.mark.parametrize("side", [-1, 1])
def test_box_selection_uses_passable_width_and_keeps_the_side(side):
    state = reactive.Avoidance()
    points = [[.95, side * r] for r in (-.32, -.25, -.18, -.11, -.05, 0., .06, .37, .43)]
    vx, wz = command_at_box(points, -side * .20, state)
    assert state.side == side
    assert vx > 0. and wz * side > 0.
    command_at_box([], -side * .75, state)
    assert state.side == side


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("recess", [.68, None])
def test_following_past_side_opening_keeps_clear_target_course(side, recess):
    # A continuous wall opposite a recessed or missing side. Both target
    # courses fit with clearance throughout the observed stretch of corridor.
    along = [.82, .90, .98, 1.06, 1.14]
    points = [(f, -side * .46) for f in along]
    if recess is not None:
        points += [(f, side * recess) for f in along]
    for bearing in (0., side * .08):
        state = reactive.Avoidance()
        expected = command_at_box([], bearing, reactive.Avoidance())
        assert command_at_box(points, bearing, state) == pytest.approx(expected)
        assert state.opening is None and state.edge is None


@pytest.mark.parametrize("side", [-1, 1])
def test_target_turns_into_side_opening_without_being_resisted_by_opposite_wall(side):
    wall = [(f, -side * .46) for f in (.82, .90, .98, 1.06, 1.14)]
    bearing = -side * .34
    expected = command_at_box([], bearing, reactive.Avoidance())
    assert command_at_box(wall, bearing, reactive.Avoidance()) == pytest.approx(expected)


@pytest.mark.parametrize("wall_distance", [.27, .24])
def test_near_wall_correction_does_not_jump_when_opposite_wall_ends(wall_distance):
    along = [.82, .90, .98, 1.06, 1.14]
    left = [(f, -wall_distance) for f in along]
    right = [(f, .46) for f in along]
    vx, wz = command_at_box(left + right, 0., reactive.Avoidance())
    assert vx > 0. and -.10 < wz <= 0.
    single_vx, single_wz = command_at_box(left, 0., reactive.Avoidance())
    assert single_vx > 0. and single_wz == pytest.approx(wz)


def test_returns_outside_clearance_do_not_steer_toward_a_post_at_the_opening():
    # The post runs just 2 cm outside the padded left shoulder. A return
    # on the right has 16 cm of spare width and must not cancel that avoidance.
    vx, wz = command_at_box([(1.95, -.24), (.92, .38)], 0., reactive.Avoidance())
    assert vx > 0. and wz < 0.


def test_side_opening_does_not_reverse_a_turn_for_a_target_still_inside_the_forward_strip():
    # The previous wall correction is still being executed. A small visible
    # bearing inside the body-width strip can be followed by driving straight.
    points = [(f, -.46) for f in (.82, .90, .98, 1.06, 1.14)]
    moving = (.30, 0., -.24)
    vx, wz = command_at_box(points, .07, reactive.Avoidance(), measured=moving)
    assert vx > 0. and wz == 0.
    # Once the target genuinely moves outside that strip, turn immediately.
    _, wz = command_at_box(points, -.34, reactive.Avoidance(), measured=(.30, 0., .24))
    assert wz < 0.


def test_visible_ends_of_parallel_walls_do_not_latch_a_door_across_the_corridor():
    # The left wall ends at the side door. The nearest returns on both sides
    # line up in depth, but neither wall has a transverse jamb face here.
    points = [(.44, -.46), (.49, -.46), (.56, -.46), (.60, -.46),
              (.48, .46), (.55, .46), (.69, .46), (.80, .46), (1.02, .46)]
    state = reactive.Avoidance()
    command_at_box(points, 0., state)
    assert state.opening is None
    vx, wz = command_at_box(points, .30, state)
    assert vx > 0. and wz > 0.


def test_narrow_entrance_with_a_side_wall_keeps_the_closed_gate_brake():
    # Two 0.21 m clearances cannot admit the 0.44 m padded footprint.
    points = [(.60, -.21), (.64, -.21), (.60, .21), (.84, .21), (1., .21)]
    state = reactive.Avoidance()
    assert command_at_box(points, .20, state) == (0., 0.)
    assert command_at_box([], .20, state) == (0., 0.)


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
        return (np.empty((0, 2)) if supported_surface else np.array([[.36, -.21]])), None

    monkeypatch.setattr(policy.depth_mod, "obstacle_samples", columns)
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
    # A previously measured free cross-section is now behind the rear.
    state.reactive.flank_clear_depth = .20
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
    assert (vx, wz) == (0., 0.)
    assert state.side == 1
    assert command_at_box(blocked, -.20, state, measured=(0., 0., .5)) == (0., 0.)
    assert state.side == 1
    vx, wz = command_at_box(blocked, -.20, state)
    assert state.side == -1
    assert wz < 0.
    assert state.target_heading == pytest.approx(.20)


@pytest.mark.parametrize("side", [-1, 1])
def test_locked_gap_reopens_only_with_measured_room_at_the_same_face(side):
    face = [[.85, side * r] for r in (-.12, -.06, 0., .06, .12)]
    state = reactive.Avoidance(side=side, edge=(.85, side * .12), edge_offset=.30,
                               remaining=1.2, target_heading=side * .2)

    def frame(gap, f=.85):
        return [[f, r] for _, r in face] + [[f, side * .40], [f, -side * (.12 + gap)]]

    for points in (frame(.438), frame(.442), frame(.438), face, frame(.50, 1.15)):
        assert command_at_box(points, 0., state) == (0., 0.)
        assert state.side == side
    vx, _ = command_at_box(frame(.49), 0., state)
    assert vx > 0. and state.side == side

    assert command_at_box(frame(.438), 0., state) == (0., 0.)
    # The outer blocker has moved. Far returns now cover its old line of
    # sight and the extra width required for restarting.
    background = [[2., -side * lateral * 2. / .85] for lateral in np.linspace(.15, .62, 12)]
    obstruction = [[.55, -side * .24]]
    assert command_at_box(face + background + obstruction, 0., state) == (0., 0.)
    assert command_at_box(face + background, 0., state)[0] > 0.

    assert command_at_box(frame(.438), 0., state) == (0., 0.)
    assert command_at_box(background, 0., state)[0] > 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_moving_approach_does_not_countersteer_before_crossing_target(side):
    vx, yaw = command_at_box([[4., 0.]], side * .14, reactive.Avoidance(),
                             measured=(.20, 0., side * .65), yaw_floor=.30)
    assert vx > 0. and yaw == 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_small_geometric_error_does_not_reverse_a_rotating_stopped_chassis(side):
    state = reactive.Avoidance(side=side, axis=-side * .01, edge=(-.55, -side * .75),
                               edge_offset=.32, obstacle_depth=.50, target_heading=.2,
                               near_front=(.49, 0.))
    assert command_at_box([[1.10, 0.]], 0., state, measured=(0., 0., side * .345),
                          yaw_floor=.5, standstill_floor=.5) == (0., 0.)


@pytest.mark.parametrize("side", [-1, 1])
def test_stationary_turn_continues_while_the_geometric_error_needs_correction(side):
    state = reactive.Avoidance(side=-side, axis=side * .215, edge=(-.55, side * .75),
                               edge_offset=.32, obstacle_depth=.50, target_heading=.2,
                               near_front=(.49, 0.))
    assert command_at_box([[1.10, 0.]], 0., state, measured=(0., 0., side * .09),
                          yaw_floor=.5, standstill_floor=.8) == (0., side * .8)


@pytest.mark.parametrize("side", [-1, 1])
def test_detour_aligns_between_box_and_observed_outer_obstacle(side):
    state = reactive.Avoidance(side=side, axis=-side * .42, edge=(.33, -side * .51),
                               edge_offset=.32, early_edge=True, target_heading=.15,
                               near_front=(.60, side * .16))
    outer = [[.60, -side * .16], [.61, -side * .19], [.63, -side * .22]]
    vx, yaw = command_at_box(outer, 0., state, yaw_floor=.50, standstill_floor=.50)
    assert vx == 0. and yaw * side < 0.
    assert state.side == side


@pytest.mark.parametrize("side", [-1, 1])
def test_known_front_face_keeps_its_pass_side_when_rotating_across_center(side):
    state = reactive.Avoidance(side=-side, axis=side * .48, edge=(-.20, side * .97),
                               target_heading=.08, edge_offset=.32, obstacle_depth=.80,
                               front_face=(.47, side * .01), front_pass_side=side,
                               near_front=(.47, side * .01))
    vx, yaw = command_at_box([[1.10, 0.]], 0., state, yaw_floor=.30, standstill_floor=.30)
    assert vx == 0. and yaw * side > 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_receding_foreground_blends_back_to_flank_heading(side):
    state = reactive.Avoidance(side=-side, axis=-1.18 * side, edge=(1.08, -.60 * side),
                               target_heading=.2 * side, edge_offset=.32,
                               front_face=(.64, -.07 * side), front_pass_side=side)
    measured = (-.55, 0., 0.)
    turns = []
    for _ in range(5):
        vx, yaw = command_at_box([[1.16, .05 * side]], 0., state, measured=measured,
                                 yaw_floor=.5, standstill_floor=.5)
        assert vx > 0. and state.side == -side
        turns.append(yaw * side)
        reactive.advance_detour(state, measured, .1, .46)
    assert turns[0] > 0. and turns[-1] < 0. and 0. in turns
    assert turns == sorted(turns, reverse=True)


@pytest.mark.parametrize("saved_hue", ["", "neutral"])
def test_detour_without_distinctive_hue_needs_one_candidate_at_saved_bearing(saved_hue):
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, half_fov_rad=.75)
    state = policy.State(target="person")
    state.reactive.target_heading = 0.
    state.reactive.target_hue = saved_hue
    center = {"name": "person", "confidence": .90, "position": [0., 0.], "color": "neutral"}
    other = dict(center, confidence=.99, color="yellow")
    for i in range(2 * config.confirm_hits):
        other["position"] = [.08 if i < config.confirm_hits else .9, 0.]
        decision = policy.step(detections={"objects": [other, center], "timestamp": i},
                               depth={"map": np.full((60, 80), 2.8)}, odom=None,
                               config=config, state=state, dt=.1)
        if i < config.confirm_hits:
            assert decision.values[0] == 0.
    assert state.tracker.track.observed
    assert decision.values[0] > 0.


def test_detour_keeps_turn_direction_when_front_brake_clears_before_box():
    state = reactive.Avoidance(side=-1, axis=.35, edge=(.76, .55), edge_offset=.30,
                               remaining=1.1, target_heading=.35)
    vx, yaw = command_at_box([[1.15, .30]], 0., state)
    assert vx > 0.
    assert yaw <= 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_front_brake_does_not_reverse_steering_along_the_locked_flank(side):
    state = reactive.Avoidance(side=side, axis=-side * .30, edge=(-.22, -side * .50),
                               edge_offset=.32, obstacle_depth=.5, target_heading=.2)
    points = [[1.10, 0.]]
    vx, yaw = command_at_box(points, 0., state)
    assert vx > 0. and yaw * side < 0.

    state.near_front = .49, 0.
    stopped, brake_yaw = command_at_box(points, 0., state)
    assert stopped == 0. and brake_yaw == pytest.approx(yaw)
    state.near_front = None
    resumed, resumed_yaw = command_at_box(points, 0., state)
    assert resumed > 0. and resumed_yaw == pytest.approx(brake_yaw)
    assert state.side == side and state.remaining > 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_detour_does_not_steer_back_before_the_chassis_reaches_the_locked_side(side):
    axis = -side * .94
    along, across = -.65, side * .25
    c, s = math.cos(axis), math.sin(axis)
    state = reactive.Avoidance(side=side, axis=axis, edge=(c * along - s * across, s * along + c * across),
                               edge_offset=.32, obstacle_depth=.5, target_heading=.2)
    points = [[1.10, 0.]]
    assert command_at_box(points, 0., state)[1] * side >= 0.
    state.near_front = .49, 0.
    vx, yaw = command_at_box(points, 0., state)
    assert vx == 0. and yaw * side > 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_nose_clearance_does_not_end_steering_out_before_the_chassis_is_wide_enough(side):
    axis = -side * .30
    along, across = .35, -side * .285
    c, s = math.cos(axis), math.sin(axis)
    state = reactive.Avoidance(side=side, axis=axis, edge=(c * along - s * across, s * along + c * across),
                               edge_offset=.32, target_heading=.2)
    vx, yaw = command_at_box([[1.10, 0.]], 0., state)
    assert vx > 0. and yaw * side > 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_near_side_slows_for_the_full_lateral_margin_before_the_stop_line(side):
    state = reactive.Avoidance()
    vx, _ = command_at_box([[1.10, 0.], [.52, side * .25]], 0., state)
    assert state.side_limited
    assert 0. < vx <= .30 * (.25 - .22) / .10


def test_detour_cannot_turn_into_a_remembered_near_contact():
    state = reactive.Avoidance(side=-1, axis=0., edge=(.76, .55), edge_offset=.30,
                               near_front=(.02, .04), remaining=1.1, target_heading=.35)
    assert command_at_box([[1.15, .30]], 0., state) == (0., 0.)


def set_box_edge(state, axis, along, across):
    c, s = math.cos(axis), math.sin(axis)
    state.axis = axis
    state.edge = (c * along - s * across, s * along + c * across)


@pytest.mark.parametrize("side", [-1, 1])
def test_small_side_clearance_changes_do_not_reverse_a_braked_detour(side):
    state = reactive.Avoidance(side=side, edge_offset=.32, obstacle_depth=.50,
                               target_heading=.2, near_front=(.49, 0.))
    axis = -side * .55
    turns = []
    for distance in (.219, .221, .219, .29):
        set_box_edge(state, axis, -.25, math.sin(axis) * .23 - side * distance)
        vx, yaw = command_at_box([[1.10, 0.]], 0., state, yaw_floor=.5, standstill_floor=.5)
        assert vx == 0. and state.side == side
        turns.append(yaw)
    assert all(yaw * side >= 0. for yaw in turns[:3])
    assert turns[-1] * side < 0.  # Align within the selected gap once there is room.


@pytest.mark.parametrize("side", [-1, 1])
def test_braking_does_not_amplify_near_zero_flank_corrections(side):
    state = reactive.Avoidance(side=side, edge_offset=.32, obstacle_depth=.40,
                               target_heading=.2, near_front=(.49, 0.))
    for desired in (-.001, .001):
        axis = side * (desired - math.atan2(.07, .25))
        set_box_edge(state, axis, -.10, math.sin(axis) * .23 - side * .25)
        assert command_at_box([[1.10, 0.]], 0., state, yaw_floor=.5, standstill_floor=.5) == (0., 0.)


def test_far_edge_jitter_does_not_jump_to_the_chassis_centre_reference():
    state = reactive.Avoidance(side=1, edge_offset=.32, obstacle_depth=.40,
                               target_heading=.2, early_edge=True)
    for along in (.01, -.01, .01):
        set_box_edge(state, -.30, along, -.25)
        vx, yaw = command_at_box([[1.10, 0.]], 0., state, rear=.30, yaw_floor=.5)
        assert vx > 0. and yaw == 0.


def test_distant_locked_approach_does_not_turn_out_again_while_the_front_strip_is_clear():
    state = reactive.Avoidance(side=1, edge_offset=.32, obstacle_depth=.40,
                               target_heading=.2, early_edge=True)
    set_box_edge(state, -.40, .55, -.39)
    vx, yaw = command_at_box([[1.10, 0.]], 0., state, front_clearance=.605, yaw_floor=.5)
    assert vx > 0. and yaw == 0.


def test_supported_front_blocker_can_guide_an_outward_turn_when_raw_strip_is_clear():
    state = reactive.Avoidance(side=-1, edge_offset=.32, obstacle_depth=.40,
                               target_heading=.2, early_edge=True)
    set_box_edge(state, .52, .74, .158)
    vx, yaw = command_at_box([[.52, 0.]], 0., state, front_clearance=1.269,
                             yaw_floor=.5, standstill_floor=.5)
    assert vx == 0. and yaw == -.5


@pytest.mark.parametrize("side_clear", [False, True])
def test_side_speed_floor_uses_original_turn_clearance(side_clear):
    points = [[.18, .23], [-.40, .33 if side_clear else .24]]
    vx, yaw = command_at_box(points, -.25, reactive.Avoidance(), forward_floor=.05,
                             standstill_floor=.5, yaw_gain=.4)
    assert vx == 0.
    assert yaw == (.50 if side_clear else 0.)


@pytest.mark.parametrize("side_clear", [False, True])
def test_wire_vx_deadband_cannot_create_an_unchecked_standstill_turn(monkeypatch, side_clear):
    from types import SimpleNamespace as NS
    from plugins.navi import plugin, policy

    monkeypatch.setenv("MOTUS_NAVI_REACTIVE_EXPERIMENT", "1")
    card = plugin.NaviPlugin({}, executor=None)
    card._config.half_width_m = .20
    card._config.reactive_rear_m = .46
    card._config.vx_max = .30
    card._descriptor = {"limits": {"min_magnitude_moving": [.10, 0., 0., 0., 0., 0.]}}
    card._state.target = "person"
    target = NS(range_known=True, observed=True, range_m=3., bearing_rad=.25, since_obs_s=0.)
    monkeypatch.setattr(card._state.tracker, "step", lambda **_: target)
    monkeypatch.setattr(policy.depth_mod, "obstacle_samples", lambda *a, **k:
                        (np.array([[.18, .23], [-.40, .33 if side_clear else .24]]), None))
    monkeypatch.setattr(card, "observation", lambda: ({}, {"map": np.full((60, 80), 4.)}, None))
    message = card.next_command()
    assert card._last_decision.values == message["values"]
    assert message["values"][0] == 0.
    assert (message["values"][5] > 0.) == side_clear


@pytest.mark.parametrize("side_clear", [False, True])
def test_front_restart_veto_rechecks_the_turn_after_clearing_vx(monkeypatch, side_clear):
    from types import SimpleNamespace as NS
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, half_width_m=.20, reactive_rear_m=.46)
    state = policy.State(target="person")
    state.reactive.front_blocked = True
    target = NS(range_known=True, observed=True, range_m=3., bearing_rad=-.25, since_obs_s=0.)
    monkeypatch.setattr(state.tracker, "step", lambda **_: target)
    monkeypatch.setattr(policy, "_clearance", lambda *a: (.615, 1.))
    monkeypatch.setattr(policy.depth_mod, "obstacle_samples", lambda *a, **k:
                        (np.array([[.615, 0.], [-.40, .33 if side_clear else .24]]), None))
    result = policy.step(detections={}, depth={"map": np.full((60, 80), 4.)},
                         odom=None, config=config, state=state, dt=.1)
    assert state.reactive.front_blocked
    assert result.values[0] == 0.
    assert (abs(result.values[5]) > 0.) == side_clear


def test_search_cannot_turn_past_a_newer_unpaired_front_veto(monkeypatch):
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, half_width_m=.20, reactive_rear_m=.46,
                           reactive_intrinsics=(80, 40., 39.5), reactive_vertical_intrinsics=(60, 40., 29.5))
    state = policy.State(target="person", last_seen_side=-1.)
    state.reactive = reactive.Avoidance(body_projection=True, last_target_yaw=.30)
    monkeypatch.setattr(state.tracker, "step", lambda **_: None)
    mount = np.array([[0., 0., 1., .23], [-1., 0., 0., 0.],
                      [0., -1., 0., .42], [0., 0., 0., 1.]])
    clear = np.full((60, 80), 4.)
    depth = {"map": clear, "paired_map": clear, "body_from_optical": mount}
    decision = policy.step(detections={}, depth=depth, odom=None, config=config, state=state, dt=.1)
    assert decision.values[5] > 0.
    decision = policy.step(detections={}, depth=dict(depth, map=np.full_like(clear, .45)),
                           odom=None, config=config, state=state, dt=.1)
    assert decision.values == [0.] * 6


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


@pytest.mark.parametrize(("foreground", "detour"), [(1.34, False), (.94, True)])
def test_person_surface_and_separate_foreground_in_same_box(foreground, detour):
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, stop_distance_m=.60,
                           reactive_rear_m=.60, half_width_m=.30,
                           reactive_intrinsics=(80, 62., 40.),
                           reactive_vertical_intrinsics=(60, 62., 30.))
    state = policy.State(target="person")
    mount = np.array([[0., 0., 1., .04], [-1., 0., 0., 0.], [0., -1., 0., 1.], [0., 0., 0., 1.]])
    obj = {"name": "person", "position": [0., 0.], "bbox_norm": [.35, .1, .65, .9],
           "confidence": .95, "color": "green"}
    frame = np.full((60, 80), 4.)
    frame[6:54, 28:52] = 1.72
    frame[24:33, 47:52] = foreground
    for stamp in range(config.confirm_hits + 2):
        decision = policy.step(detections={"objects": [obj], "timestamp": stamp},
                               depth={"map": frame, "body_from_optical": mount},
                               odom=None, config=config, state=state, dt=.1)
    assert (state.reactive.edge is not None) == detour
    if not detour:
        assert decision.values[0] > 0.
        assert abs(decision.values[5]) < .06
    # The same box moving inside the stop line still vetoes forward on the first tick.
    frame[24:33, 47:52] = .59
    decision = policy.step(detections={"objects": [obj], "timestamp": stamp + 1},
                           depth={"map": frame, "body_from_optical": mount},
                           odom=None, config=config, state=state, dt=.1)
    assert decision.values[0] == 0.


def test_associated_person_surface_can_extend_past_box_but_separate_post_is_retained():
    from plugins.navi import depth

    image = np.full((60, 80), 4.)
    image[25:40, 30:56] = 1.35
    image[25:40, 57:60] = 1.35  # A distinct object, past a break in depth.
    box = (30 / 80, .2, 50 / 80, .8)
    points, on_person = depth.obstacle_samples(image, .6, goal_surface=(box, 1.12, 1.77))
    assert np.all(on_person[30:56])
    assert not on_person[57:60].any()
    np.testing.assert_array_equal(points, depth.obstacle_columns(image, .6))

    image[25:40, :] = 1.35     # A wall wider than the person.
    _, on_person = depth.obstacle_samples(image, .6, goal_surface=(box, 1.12, 1.77))
    assert not on_person.any()


@pytest.mark.parametrize("outer_blocker", [False, True])
def test_stopped_robot_can_take_a_different_clear_side_without_the_restart_margin(outer_blocker):
    state = reactive.Avoidance(side=1, edge=(.85, .12), edge_offset=.30, remaining=1.2, target_heading=.2)
    face = [[.85, r] for r in (-.12, -.06, 0., .06, .12)]
    # Required width is .44 m. Only the side previously measured blocked
    # needs extra width to avoid repeatedly reopening on the same noisy edge.
    points = face + [[.85, -.12 - .42], [.85, .12 + .45]]
    if outer_blocker:
        points.append([.68, .12 + .38])
    assert command_at_box(points, 0., state, measured=(.12, 0., 0.)) == (0., 0.)
    assert state.side == 1
    _, wz = command_at_box(points, 0., state)
    assert state.side == (1 if outer_blocker else -1)
    assert (wz < 0.) == (not outer_blocker)


def test_post_mostly_outside_person_box_keeps_its_steering_surface():
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, stop_distance_m=.60,
                           reactive_rear_m=.60, half_width_m=.30,
                           reactive_intrinsics=(80, 62., 40.),
                           reactive_vertical_intrinsics=(60, 62., 30.))
    mount = np.array([[0., 0., 1., .04], [-1., 0., 0., 0.], [0., -1., 0., 1.], [0., 0., 0., 1.]])
    obj = dict(name="person", position=[-.3, 0.], bbox_norm=[.2, .1, .5, .9],
               confidence=.95, color="green")
    image = np.full((60, 80), 4.)
    image[6:54, 16:40] = 1.72
    image[24:48, 38:53] = 1.18  # Separate post with just its edge overlapping the box.
    state = policy.State(target="person")
    for stamp in range(config.confirm_hits + 3):
        decision = policy.step(detections={"objects": [obj], "timestamp": stamp},
                               depth={"map": image, "body_from_optical": mount},
                               odom=None, config=config, state=state, dt=.1)
    assert state.reactive.edge is not None
    assert decision.values[5] > 0.  # Pass the right-hand post on its left.


def test_oblique_door_exit_steers_down_passage_instead_of_back_at_jamb():
    state = reactive.Avoidance(opening=(-.46, .26, .8), opening_yaw=-.26)
    vx, wz = command_at_box([[1.8, -1.]], -.35, state, standstill_floor=.3)
    assert vx > 0. and wz < 0.


def test_oblique_door_clears_when_rear_crosses_plane():
    state = reactive.Avoidance(opening=(-.42, .85, .80), opening_yaw=-.6, remaining=.2)
    vx, wz = command_at_box([[2., -1.]], -.4, state)
    assert state.opening is None
    assert vx > 0. and wz < 0.


@pytest.mark.parametrize(("optical_z", "depth_lag_ms", "arrival"),
                         [(.35, 0, True), (.55, 0, False), (.35, 1500, False)])
def test_person_within_body_radius_during_detour(optical_z, depth_lag_ms, arrival):
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, stop_distance_m=.60,
                           half_width_m=.20, reactive_rear_m=.46,
                           reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")
    image = np.full((60, 80), 3.)
    image[6:54, 50:74] = optical_z
    obj = dict(name="person", position=[.55, 0.], bbox_norm=[.625, .1, .925, .9],
               confidence=.96, color="green")
    for i in range(config.confirm_hits):
        state.reactive.target_heading = -.45
        state.reactive.edge = (.75, -.3)
        stamp = 10. + .1 * i
        decision = policy.step(detections={"timestamp": stamp, "objects": [obj]},
                               depth={"map": image, "source_ms": round(stamp * 1000) - depth_lag_ms},
                               odom=None, config=config, state=state, dt=.1)
    assert (decision.status == policy.ARRIVED) == arrival
    if arrival:
        assert decision.values == [0.] * 6


@pytest.mark.parametrize(("flank_gap", "person_x", "can_look"),
                         [(.36, .4, True), (.21, .4, False), (.36, 1.5, False)])
def test_spent_target_travel_looks_from_clear_side_without_cutting_across_box(flank_gap, person_x, can_look):
    from plugins.navi import policy

    cfg = policy.Config(reactive_experiment=True, reactive_rear_m=.46, half_width_m=.2,
                        reactive_intrinsics=(80, 62., 40.), floor_wz=.30)
    state = policy.State(target="person")
    state.reactive = reactive.Avoidance(side=1, edge=(-.65, -flank_gap), axis=0.,
                                       target_heading=-.6, last_target_yaw=-.6, target_room=0.,
                                       remaining=.8, obstacle_depth=1.0, edge_offset=.30)
    state.tracker.last_measured_point = np.array([person_x, -.42])
    d = policy.step(detections={"objects": [], "timestamp": 1.}, depth={"map": np.full((60, 80), 3.)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=.1)
    assert state.reactive.edge is not None
    if can_look:
        assert d.status == policy.SEARCHING and d.values[0] == 0. and d.values[5] <= -.30
    else:
        assert d.status != policy.SEARCHING


@pytest.mark.parametrize("side", [-1, 1])
def test_turning_towards_lost_target_preserves_progress_along_flank(side):
    rear = .46
    state = reactive.Avoidance(side=side, edge=(-.55, -side * .50),
                               axis=0., target_heading=-side * .6, obstacle_depth=1.)
    person = np.array([.40, -side * .42])
    assert reactive.can_look_from_flank(state, person, rear, .20, .02)
    yaw = -side * .55
    reactive.advance_detour(state, (0., 0., yaw), 1., rear)
    c, s = math.cos(yaw), math.sin(yaw)
    person = (c * person[0] + s * person[1], c * person[1] - s * person[0])
    assert reactive.can_look_from_flank(state, person, rear, .20, .02)


def test_exit_keeps_close_wall_ahead_out_of_jamb_exemption():
    state = reactive.Avoidance(opening=(-.03, .50, .80), opening_yaw=-.02)
    vx, _ = command_at_box([[.12, 0.], [1.8, -.9]], -.35, state)
    assert vx == 0.


def test_exit_keeps_tail_straight_when_near_jamb_is_inside_pivot_radius():
    state = reactive.Avoidance(opening=(-.26, .26, .8), opening_yaw=-.26)
    vx, wz = command_at_box([[1.8, -1.]], -.35, state, standstill_floor=.3)
    assert vx > 0. and wz == 0.


def test_initial_search_turns_until_candidate_then_waits_for_confirmation():
    from plugins.navi import policy

    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")
    depth = {"map": np.full((60, 80), 3.)}
    person = dict(name="person", position=[0., 0.], confidence=.95,
                  bbox_norm=[.4, .15, .6, .85], color="green")

    def tick(stamp, objects):
        return policy.step(detections={"timestamp": stamp, "objects": objects}, depth=depth,
                           odom=None, config=config, state=state, dt=.1)

    search = tick(1, [])
    assert search.status == policy.SEARCHING and search.values[:5] == [0.] * 5
    assert config.floor_wz <= abs(search.values[5]) <= config.wz_max
    assert state.searched_rad == 0.  # First command has not moved the base yet.
    assert tick(2, [person]).values == [0.] * 6
    for i in range(1, config.confirm_hits):
        approach = tick(2 + i, [person])
    assert approach.values[0] > 0.


def test_initial_search_needs_healthy_inputs_and_brakes_on_near_table():
    from plugins.navi import policy

    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")
    clear = {"map": np.full((60, 80), 4.), "source_ms": 1000}
    near = {"map": np.full((60, 80), .45), "source_ms": 1100}

    def tick(objects, depth):
        return policy.step(detections=objects, depth=depth, odom=None, config=cfg, state=state, dt=.1)

    for objects, depth in [(None, clear), ({}, clear), ({"objects": []}, None),
                           ({"objects": []}, {"map": np.zeros((60, 80))})]:
        assert tick(objects, depth).values is None
    assert tick({"objects": []}, clear).values[5] != 0.
    assert tick({"objects": []}, near).values == [0.] * 6
    assert tick({"objects": []}, near).values is None
    assert tick({"objects": []}, clear).values is None
    assert tick({"objects": []}, dict(clear, source_ms=1200)).values[5] != 0.


@pytest.mark.parametrize("feedback", [None, {"wz": 0.}])
def test_initial_search_honours_sweep_and_timeout(feedback):
    from plugins.navi import policy

    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.),
                        search_sweep_rad=.2, search_timeout_s=1.)
    state = policy.State(target="person")
    for _ in range(20):
        decision = policy.step(detections={"objects": []}, depth={"map": np.full((60, 80), 4.)},
                               odom=feedback, config=cfg, state=state, dt=.1)
        if decision.status == policy.FAILED:
            break
    assert decision.status == policy.FAILED
    assert ("swept" in decision.reason) == (feedback is None)
    if feedback is None:
        assert state.searched_rad >= cfg.search_sweep_rad
    else:
        assert state.searched_rad == 0.


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(("range_m", "flank_gap"), [(.55, .46), (3., .46), (3., .15)])
def test_lost_target_beyond_spent_and_crossed_flank_searches_in_place(side, range_m, flank_gap):
    from plugins.navi import policy

    cfg = policy.Config(reactive_experiment=True, reactive_rear_m=.46, half_width_m=.2,
                        obstacle_stop_m=.60, reactive_intrinsics=(80, 62., 40.))
    state = policy.State(target="person")
    state.commanded = (.2, 0., 0.)
    state.reactive = reactive.Avoidance(side=side, edge=(-2.8, side * flank_gap), axis=0.,
                                       target_heading=-side * .50, last_target_yaw=-side * .50,
                                       target_room=1.3, remaining=0., obstacle_depth=.44, edge_offset=.32)
    state.tracker.last_measured_point = np.array([2., -side * 1.])
    result = policy.step(detections={"objects": [], "timestamp": 1.},
                         depth={"map": np.full((60, 80), range_m), "source_ms": 1000},
                         odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=.1)
    assert state.reactive.edge is not None
    if range_m <= cfg.obstacle_stop_m or flank_gap == .15:
        assert result.values == [0.] * 6
    else:
        assert result.status == policy.SEARCHING
        assert result.values[0] == 0. and result.values[5] * side < 0.


def test_detour_sides_does_not_treat_blind_wall_void_as_open_gap():
    """Solid left wall with zero returns beyond it must not be chosen as an unbounded
    passable gap over the open corridor on the right.
    """
    wall = np.array([[0.78, -0.24], [0.78, -0.22], [0.78, -0.195], [1.05, -0.114]])
    corridor = np.column_stack((np.linspace(1.5, 4.0, 20), np.linspace(0.0, 2.0, 20)))
    points = np.vstack((wall, corridor))
    choices = reactive.detour_sides(points[:, 0], points[:, 1], 0.78, 0.46, view_tangent=0.96)
    left_choice = next(c for c in choices if c[0] == 1)
    assert left_choice[2] == 0.0, f"Blind void behind solid left wall reported gap={left_choice[2]}"


def test_corridor_forward_steering_suppresses_small_sign_reversal_chatter():
    """While driving forward in an open corridor (no detour edge or doorway opening),
    small depth-frame repulsion jitter (< 0.14 rad) must not repeatedly flip steering sign.
    """
    state = reactive.Avoidance()
    pts_left = np.array([[1.6, 0.55], [1.6, -0.65]])
    vx1, wz1 = reactive.command(
        pts_left, 0.12, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.50, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx1 > 0. and wz1 > 0.

    pts_jitter = np.array([[1.6, 0.65], [1.6, -0.35]])
    vx2, wz2 = reactive.command(
        pts_jitter, 0.12, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.50, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx2 > 0. and wz2 == 0.

    vx3, wz3 = reactive.command(
        pts_jitter, -0.25, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.55, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.50, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx3 > 0. and wz3 < 0.


def test_recheck_detour_gap_switches_to_open_opposite_side_when_blocked_edge_vanishes():
    """When a latched blocked_edge no longer matches same_edge and gap_visible_beyond
    fails on the original side, a stationary chassis switches to the opposite side if
    it has a measured >= 2*width opening, while staying stopped if both sides are blocked.
    """
    state = reactive.Avoidance(side=-1, edge=(0.75, 0.30), blocked_edge=(0.75, -0.13),
                               axis=0.0, target_heading=0.0, edge_offset=0.32)
    right_blocker = np.column_stack((np.full(10, 0.75), np.linspace(-0.05, 0.45, 10)))
    left_wall = np.column_stack((np.full(5, 0.75), np.linspace(-0.70, -0.60, 5)))
    points = np.vstack((right_blocker, left_wall))
    ok = reactive.recheck_detour_gap(
        points[:, 0], points[:, 1], points, (0.0, 0.0), state,
        body_length=0.46, width=0.22, margin=0.02, view_tangent=0.96,
        aligned=True, velocity=(0.0, 0.0, 0.0),
    )
    assert ok is True
    assert state.side == 1
    assert state.blocked_edge is None

    narrow_state = reactive.Avoidance(side=-1, edge=(0.75, 0.30), blocked_edge=(0.75, -0.13),
                                      axis=0.0, target_heading=0.0, edge_offset=0.32)
    narrow_left_wall = np.column_stack((np.full(5, 0.75), np.linspace(-0.45, -0.35, 5)))
    narrow_points = np.vstack((right_blocker, narrow_left_wall))
    ok_narrow = reactive.recheck_detour_gap(
        narrow_points[:, 0], narrow_points[:, 1], narrow_points, (0.0, 0.0), narrow_state,
        body_length=0.46, width=0.22, margin=0.02, view_tangent=0.96,
        aligned=True, velocity=(0.0, 0.0, 0.0),
    )
    assert ok_narrow is False
    assert narrow_state.side == -1
    assert narrow_state.blocked_edge is not None


def test_post_detour_unlock_brakes_forward_momentum_before_pivoting():
    """When detour edge clears while chassis still has forward speed (0.32 m/s),
    brake straight (vx=0, wz=0) before pivoting at standstill_wz.
    """
    state = reactive.Avoidance(side=0, edge=None, target_heading=0.8)
    pts = np.array([[2.0, 0.8], [2.0, -0.8]])
    vx1, wz1 = reactive.command(
        pts, 0.8, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.3, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.8,
        measured=(0.32, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx1 == 0.0 and wz1 == 0.0

    vx2, wz2 = reactive.command(
        pts, 0.8, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.3, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.8,
        measured=(0.05, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx2 == 0.0 and wz2 > 0.25


def test_obstacle_depth_does_not_swallow_disconnected_furniture_behind_box():
    """A disconnected table leg > 0.15 m behind a short cardboard box along the same
    flank line must not inflate state.obstacle_depth.
    """
    state = reactive.Avoidance(side=-1, edge=(0.50, 0.30), axis=0.0, edge_offset=0.32,
                               obstacle_depth=0.25, target_heading=0.0)
    pts = np.array([[0.50, -0.30], [0.62, -0.30], [0.75, -0.30],
                    [1.10, -0.30], [1.20, -0.30]])
    reactive.command(
        pts, 0.0, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert state.obstacle_depth <= 0.30


def test_corridor_repulsion_ignores_single_noisy_depth_column():
    """Single-column depth glint on one side of a clear corridor must not swing steering."""
    state = reactive.Avoidance()
    pts = np.array([[1.6, 0.65], [1.7, 0.65], [1.8, 0.65],
                    [1.6, -0.65], [1.7, -0.65], [1.5, -0.28]])
    vx, wz = reactive.command(
        pts, 0.0, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.50, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.8, measured=(0.45, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx > 0. and wz == 0.0


def test_short_box_measures_flank_clear_depth_during_approach():
    """Allow clear_flank_section to measure the true depth of a short box while
    approaching (flank_clearance > 0) before the back edge exits camera FOV.
    """
    mount = np.array([[0., 0., 1., 0.215], [-1., 0., 0., 0.], [0., -1., 0., 0.35], [0., 0., 0., 1.]])
    intr = (80, 62., 40.)
    vintr = (60, 62., 30.)
    dm = np.full((60, 80), 4.0)
    state = reactive.Avoidance(side=-1, edge=(1.0, 0.12), axis=0.0, edge_offset=0.32,
                               obstacle_depth=0.30, target_heading=0.0)
    pts = np.array([[1.0, -0.12], [1.2, -0.12], [1.35, -0.12]])
    reactive.command(
        pts, 0.0, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.75, measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
        flank_view=(dm, mount, intr, vintr, None),
    )
    assert state.flank_clear_depth is not None and state.flank_clear_depth <= 0.50


def test_post_detour_turn_back_is_responsive():
    """Once detour edge clears and chassis has braked, post-detour turn-back uses
    boosted proportional gain (1.5x yaw_gain) within yaw_limit.
    """
    state = reactive.Avoidance(side=0, edge=None, target_heading=0.50)
    pts = np.array([[2.0, 0.8], [2.0, -0.8]])
    vx, wz = reactive.command(
        pts, 0.50, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.3, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.75,
        measured=(0.02, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx == 0.0
    assert wz >= 0.55


def test_detour_applies_repulsion_from_outer_side_obstacle():
    """While detouring left (side=+1) around a box on the right, a close obstacle on
    the outer left side must reduce outward left yaw so the robot threads the channel
    instead of swinging blindly into the outer obstacle.
    """
    s_open = reactive.Avoidance(side=1, edge=(0.8, -0.10), axis=0.0, edge_offset=0.32,
                                obstacle_depth=0.20, target_heading=0.0)
    s_outer = reactive.Avoidance(side=1, edge=(0.8, -0.10), axis=0.0, edge_offset=0.32,
                                 obstacle_depth=0.20, target_heading=0.0)
    inner_box = np.array([[0.8, 0.10], [0.9, 0.10], [1.0, 0.10]])
    outer_obs = np.array([[0.9, -0.35], [1.0, -0.35], [1.1, -0.35]])
    _, wz_open = reactive.command(
        inner_box, 0.0, 2.5, s_open, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.75, measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    _, wz_outer = reactive.command(
        np.vstack((inner_box, outer_obs)), 0.0, 2.5, s_outer, front=0., rear=0.46,
        half_width=0.20, margin=0.02, speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35,
        forward_floor=0.05, yaw_floor=0.05, yaw_gain=0.75, measured=(0.20, 0., 0.),
        dt=0.1, forward_stop=0.60,
    )
    assert wz_open > 0.20
    assert wz_outer < wz_open - 0.10


def test_outer_side_repulsion_preserves_inward_alignment_and_pushes_away_when_inner_clear():
    """During a left detour (side=+1) past the front corner with safe inner clearance,
    an outer-side obstacle on the left must never zero out an existing right turn
    and must actively push steering right (away from the outer obstacle).
    """
    # Past the corner (along < 0), angled left (axis = -0.35), inner flank well clear (across = -0.40)
    state = reactive.Avoidance(side=1, edge=(-0.25, -0.40), axis=-0.35, edge_offset=0.32,
                               obstacle_depth=0.40, target_heading=-0.50)
    inner_box = np.array([[-0.20, 0.40], [0.0, 0.40], [0.15, 0.40]])
    outer_obs = np.array([[0.60, -0.32], [0.80, -0.32], [1.00, -0.32]])
    vx, wz = reactive.command(
        np.vstack((inner_box, outer_obs)), 0.0, 2.5, state, front=0., rear=0.46,
        half_width=0.20, margin=0.02, speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35,
        forward_floor=0.05, yaw_floor=0.05, yaw_gain=0.75, measured=(0.20, 0., 0.),
        dt=0.1, forward_stop=0.60,
    )
    assert vx > 0.
    assert wz < -0.15  # must keep turning RIGHT away from the left outer obstacle


def test_detour_prefers_passable_target_aligned_side_over_wider_perpendicular_opening():
    """When both sides of a chair are passable (>= 2*width), do not discard the
    target-aligned side solely because the opposite side opens into a wider room.
    """
    state = reactive.Avoidance()
    # Chair centered slightly to the right (r in [-0.08, +0.36]):
    # left gap = 0.72 m (>= 2*0.22 = 0.44 m), small left turn;
    # right gap = 1.60 m (wide room opening), large right turn away from target_yaw=+0.25.
    chair = np.column_stack((np.full(10, 0.90), np.linspace(-0.08, 0.36, 10)))
    left_wall = np.array([[0.90, -0.80], [1.00, -0.80]])
    right_room_wall = np.array([[0.90, 1.96], [1.00, 1.96]])
    pts = np.vstack((chair, left_wall, right_room_wall))
    reactive.command(
        pts, 0.25, 3.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.75, measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert state.side == 1  # chose passable left side aligned with target, not wide right room


def test_detour_unlocks_when_target_lost_and_heading_diverges_perpendicular():
    """If the target is lost and the robot has turned perpendicular to the saved
    target heading (e.g. entering a side room), unlock the detour edge and pivot back.
    """
    state = reactive.Avoidance(side=-1, edge=(0.20, 0.45), axis=0.0, edge_offset=0.40,
                               obstacle_depth=0.50, target_heading=1.50)
    pts = np.array([[2.5, -1.2], [2.5, 1.2]])
    vx, wz = reactive.command(
        pts, 0.0, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.75, measured=(0.02, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=False,
    )
    assert state.edge is None
    assert vx == 0.0 and wz > 0.25


def test_detour_unlocks_when_flank_is_far_behind_without_flank_clear_depth():
    """Even with flank_view enabled and flank_clear_depth unmeasured (e.g. room wall
    behind the chair), once the lost target's obstacle flank is a full body_length
    behind the tail, unlock the detour instead of walking indefinitely.
    """
    mount = np.array([[0., 0., 1., 0.215], [-1., 0., 0., 0.], [0., -1., 0., 0.35], [0., 0., 0., 1.]])
    intr = (80, 62., 40.)
    vintr = (60, 62., 30.)
    dm = np.full((60, 80), 0.90)
    state = reactive.Avoidance(side=-1, edge=(-1.40, 0.45), axis=0.0, edge_offset=0.40,
                               obstacle_depth=0.30, target_heading=0.60, flank_clear_depth=None)
    pts = np.array([[2.5, -1.2], [2.5, 1.2]])
    vx, wz = reactive.command(
        pts, 0.0, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.75, measured=(0.02, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=False,
        flank_view=(dm, mount, intr, vintr, None),
    )
    assert state.edge is None
    assert vx == 0.0 and wz > 0.25


def test_detour_unlocks_when_flank_far_behind_and_target_is_visible():
    """Even while the target IS visible, if flank_view could not measure
    flank_clear_depth and the locked obstacle flank is a full body_length behind
    the tail, unlock state.edge so steering returns to target_yaw instead of
    walking along the stale flank toward a wall.
    """
    mount = np.array([[0., 0., 1., 0.215], [-1., 0., 0., 0.], [0., -1., 0., 0.35], [0., 0., 0., 1.]])
    intr = (80, 62., 40.)
    vintr = (60, 62., 30.)
    dm = np.full((60, 80), 0.90)
    state = reactive.Avoidance(side=-1, edge=(-1.40, 0.45), axis=0.0, edge_offset=0.40,
                               obstacle_depth=0.30, target_heading=0.50, flank_clear_depth=None)
    pts = np.array([[2.5, -1.2], [2.5, 1.2]])
    reactive.command(
        pts, 0.50, 2.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.05,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=0.75, measured=(0.20, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
        flank_view=(dm, mount, intr, vintr, None),
    )
    assert state.edge is None


def test_detour_sides_rejects_glass_wall_void_even_without_view_tangent():
    """In body-projected mode (view_tangent=None, e.g. Tianyi 2.0), a NaN depth void
    on a transparent glass wall on the left must still be rejected as gap=0 when real
    background returns exist in the open corridor on the right.
    """
    glass_seam = np.array([[0.30, -0.15], [0.30, -0.10], [0.30, -0.05], [0.30, 0.0], [0.30, 0.05]])
    right_corridor = np.column_stack((np.linspace(1.5, 4.0, 20), np.linspace(0.25, 1.5, 20)))
    points = np.vstack((glass_seam, right_corridor))
    choices = reactive.detour_sides(points[:, 0], points[:, 1], 0.30, 0.60, view_tangent=None)
    left_choice = next(c for c in choices if c[0] == 1)
    right_choice = next(c for c in choices if c[0] == -1)
    assert left_choice[2] == 0.0
    assert right_choice[2] > 1.0


def test_full_width_enforces_stop_line_for_off_center_feet_inside_corridor():
    """Any obstacle or user foot inside the full ±width corridor (e.g. r=0.18 m
    on Shanmao half_width=0.20 m, width=0.22 m) must enforce the full 0.60 m stop line
    so the chassis never steps onto the user's feet after bypassing an obstacle.
    """
    vx, _ = reactive.command(
        np.array([[0.48, 0.18], [2.0, -0.5]]), 0.0, 2.5, reactive.Avoidance(),
        front=0., rear=0.46, half_width=0.20, margin=0.02, speed=0.30, yaw_limit=1.0,
        braking=0.45, hold=0.35, forward_floor=0.05, yaw_floor=0.05, yaw_gain=0.75,
        measured=(0.20, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx == 0.0


def test_side_pinch_with_clear_corridor_ahead_creeps_out_instead_of_deadlocking():
    """When straight ahead is wide open (room >= 0.40 m) and a side doorframe at
    side_room >= 0.02 m both blocks stationary pivoting (not turn_clear) and reduces
    side_speed below forward_floor, creep forward at forward_floor instead of deadlocking.
    """
    # Left doorframe beside chassis (r=-0.355 -> side_room=0.025 >= 0.02, blocks pivot),
    # straight ahead clear to 2.5 m, target dead ahead.
    pts = np.array([[0.15, -0.355], [-0.15, -0.355], [2.50, 0.0]])
    vx, wz = reactive.command(
        pts, 0.0, 2.2, reactive.Avoidance(), front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.35, forward_floor=0.10, yaw_floor=0.05,
        standstill_floor=0.25, yaw_gain=0.75, measured=(0.0, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert vx == pytest.approx(0.10)
    assert wz <= 0.0  # steers straight or slightly right away from left doorframe


def test_high_speed_approach_triggers_detour_earlier_than_slow_floor():
    """At high approach speed (0.9 m/s), braking lookahead extends detour reach
    past the 1.15 m slow-speed floor so the robot starts curving around a 1.45 m
    obstacle instead of waiting until it brakes to the 0.60 m stop line.
    """
    box = np.array([[1.45, y] for y in np.linspace(-0.20, 0.20, 9)] + [[3.0, -1.0], [3.0, 1.0]])
    fast_state = reactive.Avoidance()
    reactive.command(
        box, 0.0, 2.5, fast_state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.90, yaw_limit=1.0, braking=0.45, hold=0.25, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.75, measured=(0.90, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert fast_state.side != 0 and fast_state.edge is not None

    slow_state = reactive.Avoidance()
    reactive.command(
        box, 0.0, 2.5, slow_state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.25, yaw_limit=1.0, braking=0.45, hold=0.25, forward_floor=0.05,
        yaw_floor=0.05, yaw_gain=0.75, measured=(0.25, 0., 0.), dt=0.1, forward_stop=0.60,
    )
    assert slow_state.side == 0 and slow_state.edge is None


def test_lagged_ego_registered_depth_after_detour_does_not_detour_around_person():
    """On a fixed camera with 700 ms ego-registered depth lag (Shanmao),
    reacquiring the person right after turning back from a detour must back-project
    the current bbox into the lagged depth frame and exclude the person from obstacles
    instead of locking a new detour around the user.
    """
    from plugins.navi import policy

    config = policy.Config(
        reactive_experiment=True, stop_distance_m=0.80, stop_tolerance_m=0.05,
        obstacle_stop_m=0.60, half_width_m=0.20, reactive_rear_m=0.46,
        reactive_intrinsics=(80, 40., 39.5), max_obs_age_ms=500,
    )
    state = policy.State(target="person")
    # Robot turned 0.35 rad left over the 700 ms depth lag; in the old depth frame,
    # the person (now dead center at 1.40 m) sat to the left (columns 17..35),
    # while the center of the old depth frame saw a 4.0 m background wall.
    lagged_frame = np.full((60, 80), 4.0)
    lagged_frame[6:54, 17:35] = 1.40
    obj = {"name": "person", "position": [0., 0.], "bbox_norm": [0.35, 0.10, 0.65, 0.90],
           "confidence": 0.95, "color": "green"}

    # Confirm the track right after detour exit (no prior _person_boxes at t-700ms).
    t_s = 100.0
    for i in range(config.confirm_hits):
        t_s += 0.1
        decision = policy.step(
            detections={"objects": [obj], "timestamp": t_s},
            depth={"map": lagged_frame, "source_ms": int((t_s - 0.70) * 1000),
                   "received_ms": int(t_s * 1000), "planar_delta": (0.0, 0.0, 0.35)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=0.1,
        )
    assert state.tracker.track is not None and state.tracker.track.observed
    assert state.reactive.edge is None
    assert state.reactive.side == 0
    assert decision.values is not None and decision.values[0] > 0.


def test_goal_surface_handles_overshot_track_range_and_body_thickness():
    """When track.range_m overshoots the person's actual depth (e.g. > measured + stop_distance)
    or body shoulders/legs sit > 5 cm behind torso p25, goal_surface must still mask the person
    while retaining a distinct foreground obstacle closer than measured - stop_distance.
    """
    from plugins.navi import policy

    config = policy.Config(
        reactive_experiment=True, stop_distance_m=0.80, stop_tolerance_m=0.05,
        obstacle_stop_m=0.60, half_width_m=0.20, reactive_rear_m=0.46,
        reactive_intrinsics=(80, 40., 39.5),
    )
    state = policy.State(target="person")
    obj = {"name": "person", "position": [0., 0.], "bbox_norm": [0.35, 0.10, 0.65, 0.90],
           "confidence": 0.95, "color": "green"}
    frame = np.full((60, 80), 4.0)
    # Torso center at 1.45 m, shoulders/back leg at 1.68 m (+23 cm behind torso p25).
    frame[6:54, 30:50] = 1.45
    frame[6:54, 28:30] = 1.68
    frame[6:54, 50:52] = 1.68
    for i in range(config.confirm_hits + 1):
        policy.step(detections={"objects": [obj], "timestamp": 10.0 + 0.1 * i},
                    depth={"map": frame}, odom=None, config=config, state=state, dt=0.1)
    # Force an overshot track.range_m (2.60 m vs measured 1.45 m) as after a detour.
    state.tracker.track.mean[:2] = np.array([2.60, 0.0])
    decision = policy.step(
        detections={"objects": [obj], "timestamp": 10.5},
        depth={"map": frame}, odom=None, config=config, state=state, dt=0.1,
    )
    assert state.reactive.edge is None
    assert decision.values is not None and decision.values[0] > 0.

    # A separate foreground obstacle at 0.55 m (< 1.45 - 0.80) must NOT be masked.
    frame[24:36, 36:44] = 0.55
    decision = policy.step(
        detections={"objects": [obj], "timestamp": 10.6},
        depth={"map": frame}, odom=None, config=config, state=state, dt=0.1,
    )
    assert decision.values[0] == 0.0


def test_single_frame_coast_after_detour_does_not_lock_detour_around_person():
    """A 1-frame VOP dropout (COASTING) while approaching the person must still
    mask the person's compact surface from steering, while keeping a wide wall unmasked.
    """
    from plugins.navi import policy

    config = policy.Config(
        reactive_experiment=True, stop_distance_m=0.80, stop_tolerance_m=0.05,
        obstacle_stop_m=0.60, half_width_m=0.20, reactive_rear_m=0.46,
        reactive_intrinsics=(80, 40., 39.5),
    )
    state = policy.State(target="person")
    obj = {"name": "person", "position": [0., 0.], "bbox_norm": [0.38, 0.10, 0.62, 0.90],
           "confidence": 0.95, "color": "green"}
    frame = np.full((60, 80), 4.0)
    frame[6:54, 32:48] = 1.45
    for i in range(config.confirm_hits + 1):
        policy.step(detections={"objects": [obj], "timestamp": 20.0 + 0.1 * i},
                    depth={"map": frame}, odom={"vx": 0., "vy": 0., "wz": 0.},
                    config=config, state=state, dt=0.1)
    # Artificially widen track.range_m so the person sits inside nose + reach if unmasked.
    state.tracker.track.mean[:2] = np.array([2.20, 0.0])
    # VOP drops for 1 frame -> COASTING (available=True, live=False).
    decision = policy.step(
        detections={"objects": [], "timestamp": 20.5},
        depth={"map": frame}, odom={"vx": 0., "vy": 0., "wz": 0.},
        config=config, state=state, dt=0.1,
    )
    assert state.tracker.track is not None and not state.tracker.track.observed
    assert state.reactive.edge is None
    assert decision.values is not None and decision.values[0] > 0.

    # A wide wall spanning the frame at the same depth must NOT be masked while coasting.
    wall = np.full((60, 80), 1.45)
    mask = policy._coasted_person_mask(
        np.column_stack((np.full(80, 1.45), np.linspace(-1.5, 1.5, 80))),
        state.tracker.track, config, rear=0.46, use_body=False,
    )
    assert mask is None


def test_close_visible_person_inside_stop_line_does_not_trigger_escape_pivot():
    """When the visible target person is the only surface inside forward_stop
    (e.g. legs at 0.55 m while track.range_m is 0.95 m > arrival_distance_m),
    holding stationary must NOT trigger the front_hold_escape pivot away from the user.
    """
    from plugins.navi import policy

    config = policy.Config(
        reactive_experiment=True, stop_distance_m=0.80, stop_tolerance_m=0.05,
        obstacle_stop_m=0.60, half_width_m=0.20, reactive_rear_m=0.46,
        reactive_intrinsics=(80, 40., 39.5), front_hold_escape_s=0.3,
    )
    state = policy.State(target="person")
    obj = {"name": "person", "position": [0., 0.], "bbox_norm": [0.35, 0.10, 0.65, 0.90],
           "confidence": 0.95, "color": "green"}
    frame = np.full((60, 80), 4.0)
    # Torso at 0.95 m (above arrival_distance_m=0.85), lower legs at 0.55 m (inside forward_stop=0.60).
    frame[6:36, 28:52] = 0.95
    frame[36:54, 28:52] = 0.55
    for i in range(config.confirm_hits + 10):
        decision = policy.step(
            detections={"objects": [obj], "timestamp": 30.0 + 0.1 * i},
            depth={"map": frame}, odom={"vx": 0., "vy": 0., "wz": 0.},
            config=config, state=state, dt=0.1,
        )
    assert state.tracker.track is not None and state.tracker.track.observed
    assert decision.values == [0., 0., 0., 0., 0., 0.]
    assert "原地脱困" not in decision.reason


def _tianyi_mount(pitch_rad: float = -0.15, tx: float = 0.076, tz: float = 1.49):
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    # Optical frame: x right (-y_body), y down (-z_body tilted by pitch), z forward (+x_body tilted by pitch).
    return np.array([
        [0., -sp, cp, tx],
        [-1., 0., 0., 0.],
        [0., -cp, -sp, tz],
        [0., 0., 0., 1.],
    ], dtype=float)


def test_retain_front_stop_clears_when_depth_sees_open_space_behind_spike():
    """A 1-frame close depth spike inside turn_radius latches near_front, then
    clears immediately once the next frame shows valid open depth behind it,
    preventing a permanent (vx=0, wz=0) deadlock.
    """
    from plugins.navi import depth as depth_mod

    mount = _tianyi_mount()
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    rear, half_w, keepout = 0.60, 0.30, 0.33
    fstop = max(0., 0.60 + mount[0, 3] - rear / 2.)

    spike = np.full((480, 640), 2.0, dtype=np.float32)
    spike[320:342, 160:180] = 0.35
    pts_spike, _ = depth_mod.obstacle_samples(spike, 0.576, h_intr, body=(mount, v_intr))
    pts_spike[:, 0] -= rear / 2.

    state = reactive.Avoidance(side=1, edge=(0.6, 0.4), target_heading=0.2)
    assert reactive.retain_front_stop(
        pts_spike, state, keepout, rear, fstop,
        depth_view=(spike, mount, h_intr, v_intr, None), half_fov_rad=0.576, intrinsics=h_intr,
    )
    assert state.near_front is not None
    assert not reactive.turning_clear(pts_spike, state.near_front, front=0., rear=rear,
                                      half_width=half_w, padding=0.03)

    clear = np.full((480, 640), 2.0, dtype=np.float32)
    pts_clear, _ = depth_mod.obstacle_samples(clear, 0.576, h_intr, body=(mount, v_intr))
    pts_clear[:, 0] -= rear / 2.
    assert not reactive.retain_front_stop(
        pts_clear, state, keepout, rear, fstop,
        depth_view=(clear, mount, h_intr, v_intr, None), half_fov_rad=0.576, intrinsics=h_intr,
    )
    assert state.near_front is None
    assert reactive.turning_clear(pts_clear, state.near_front, front=0., rear=rear,
                                  half_width=half_w, padding=0.03)


def test_retain_front_stop_keeps_near_front_on_nan_dropout():
    """A genuine near-range stereo NaN dropout at the latched obstacle's 3D
    position must NOT clear near_front, even if higher rows see a far wall.
    """
    from plugins.navi import depth as depth_mod

    mount = _tianyi_mount()
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    rear, keepout = 0.60, 0.33
    fstop = max(0., 0.60 + mount[0, 3] - rear / 2.)

    close = np.full((480, 640), 2.0, dtype=np.float32)
    close[320:350, 290:350] = 0.35
    pts_close, _ = depth_mod.obstacle_samples(close, 0.576, h_intr, body=(mount, v_intr))
    pts_close[:, 0] -= rear / 2.

    state = reactive.Avoidance(side=1, edge=(0.6, 0.4), target_heading=0.2)
    assert reactive.retain_front_stop(
        pts_close, state, keepout, rear, fstop,
        depth_view=(close, mount, h_intr, v_intr, None), half_fov_rad=0.576, intrinsics=h_intr,
    )

    dropout = np.full((480, 640), 2.0, dtype=np.float32)
    dropout[310:360, 280:360] = np.nan
    pts_drop, _ = depth_mod.obstacle_samples(dropout, 0.576, h_intr, body=(mount, v_intr))
    pts_drop[:, 0] -= rear / 2.
    assert reactive.retain_front_stop(
        pts_drop, state, keepout, rear, fstop,
        depth_view=(dropout, mount, h_intr, v_intr, None), half_fov_rad=0.576, intrinsics=h_intr,
    )
    assert state.near_front is not None


def test_body_projected_obstacles_use_bottom_rows_below_85_percent():
    """When body projection is active (z_body > 0.20 m filters the floor),
    a low box occupying only the bottom 15% of the depth image must still be
    detected as an obstacle instead of being cropped by OBSTACLE_ROW_SPAN.
    """
    from plugins.navi import depth as depth_mod

    mount = _tianyi_mount(pitch_rad=-0.15, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    dm = np.full((480, 640), 4.0, dtype=np.float32)
    # Place a low box strictly in rows 420..475 (below 0.85 * 480 = 408) at 1.2 m
    # where z_body ≈ 1.49 - 1.2 * sin(0.15 + atan((447-229)/493)) ≈ 0.84 m > 0.20 m.
    dm[420:475, 260:380] = 1.20
    pts, _ = depth_mod.obstacle_samples(dm, 0.576, h_intr, body=(mount, v_intr))
    in_corridor = pts[np.abs(pts[:, 1]) <= 0.35]
    assert len(in_corridor) > 0
    assert float(in_corridor[:, 0].min()) < 1.35


def test_low_front_obstacle_retained_after_dropping_below_head_camera_fov():
    """A genuinely low box (z <= 0.75 m) seen near the bottom edge of a high
    head camera stays in low_front memory after advancing drops it below row h.
    """
    from plugins.navi import depth as depth_mod

    mount = _tianyi_mount(pitch_rad=0.20, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    rear, keepout = 0.60, 0.33

    dm = np.full((480, 640), 4.0, dtype=np.float32)
    # At depth 1.40 m, rows 445..478, downward pitch 0.20 rad -> z_body ≈ 0.57 m (<= 0.75 m).
    dm[445:478, 280:360] = 1.40
    pts, _ = depth_mod.obstacle_samples(dm, 0.576, h_intr, body=(mount, v_intr))
    pts[:, 0] -= rear / 2.

    state = reactive.Avoidance(body_projection=True)
    assert reactive.update_low_front(pts, state, keepout, rear, (dm, mount, h_intr, v_intr, None)) is None
    assert state.low_front is not None
    assert state.low_front[2] <= 0.75

    # Advance forward by 0.65 m so the low box drops below the bottom of the camera FOV.
    reactive.advance_detour(state, (0.65, 0., 0.), 1.0, rear)
    clear = np.full((480, 640), 4.0, dtype=np.float32)
    pts_clear, _ = depth_mod.obstacle_samples(clear, 0.576, h_intr, body=(mount, v_intr))
    pts_clear[:, 0] -= rear / 2.
    virtual = reactive.update_low_front(pts_clear, state, keepout, rear, (clear, mount, h_intr, v_intr, None),
                                        dt=0.1, measured=(0.3, 0., 0.))
    assert virtual is not None
    assert virtual[0] < 0.70

    # A farther low return (e.g., person's feet at 1.40 m) must NOT overwrite the closer blind-zone box.
    far_feet = np.full((480, 640), 4.0, dtype=np.float32)
    far_feet[445:478, 280:360] = 1.40
    pts_far, _ = depth_mod.obstacle_samples(far_feet, 0.576, h_intr, body=(mount, v_intr))
    pts_far[:, 0] -= rear / 2.
    virtual2 = reactive.update_low_front(pts_far, state, keepout, rear, (far_feet, mount, h_intr, v_intr, None),
                                         dt=0.1, measured=(0.3, 0., 0.))
    assert virtual2 is not None
    assert virtual2[0] == pytest.approx(virtual[0])
    assert state.low_front[0] < 0.70


def test_low_front_rejects_tall_obstacles_opening_and_expires_on_ttl():
    """Tall door jambs/chairs (z > 0.75 m) and doorway openings must not latch
    low_front, and a stationary blind-zone low_front must expire after 1.5 s.
    """
    from plugins.navi import depth as depth_mod

    mount = _tianyi_mount(pitch_rad=-0.15, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    rear, keepout = 0.60, 0.33

    # Tall obstacle (z_body ≈ 0.90 m > 0.75 m) near bottom rows must not latch.
    tall = np.full((480, 640), 4.0, dtype=np.float32)
    tall[420:478, 280:360] = 1.05
    pts_tall, _ = depth_mod.obstacle_samples(tall, 0.576, h_intr, body=(mount, v_intr))
    pts_tall[:, 0] -= rear / 2.
    state = reactive.Avoidance(body_projection=True)
    reactive.update_low_front(pts_tall, state, keepout, rear, (tall, mount, h_intr, v_intr, None))
    assert state.low_front is None

    # Active doorway opening clears any existing low_front.
    state.low_front = (0.30, 0.10, 0.50)
    state.opening = (0.50, 0.0, 0.90)
    clear = np.full((480, 640), 4.0, dtype=np.float32)
    pts_clear, _ = depth_mod.obstacle_samples(clear, 0.576, h_intr, body=(mount, v_intr))
    pts_clear[:, 0] -= rear / 2.
    assert reactive.update_low_front(pts_clear, state, keepout, rear, (clear, mount, h_intr, v_intr, None)) is None
    assert state.low_front is None

    # Stationary low_front expires after 1.5 s so it cannot permanently deadlock in open space.
    state.opening = None
    state.low_front = (0.25, 0.0, 0.55)
    for _ in range(16):
        reactive.update_low_front(pts_clear, state, keepout, rear, (clear, mount, h_intr, v_intr, None),
                                  dt=0.1, measured=(0., 0., 0.))
    assert state.low_front is None


def test_low_front_does_not_latch_on_masked_target_person():
    """Approaching a centered live person whose legs reach the bottom rows must
    not latch low_front or trigger a spurious detour.
    """
    from plugins.navi import policy

    mount = _tianyi_mount(pitch_rad=-0.20, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    cfg = policy.Config(
        reactive_experiment=True, half_width_m=0.30, reactive_rear_m=0.60,
        stop_distance_m=0.60, obstacle_stop_m=0.60, half_fov_rad=0.576,
        reactive_intrinsics=h_intr, reactive_vertical_intrinsics=v_intr,
    )
    state = policy.State(target="person")
    person = {"name": "person", "confidence": 0.96, "position": [0., 0.],
              "bbox_norm": [0.35, 0.05, 0.65, 0.99], "color": "blue"}
    dm = np.full((480, 640), 4.0, dtype=np.float32)
    dm[24:478, 224:416] = 1.40  # person from head to feet including bottom rows
    for i in range(cfg.confirm_hits + 2):
        ms = 10_000 + i * 100
        policy.step(
            detections={"timestamp": ms / 1000., "objects": [person]},
            depth={"map": dm, "paired_map": dm, "body_from_optical": mount,
                   "source_ms": ms, "paired_source_ms": ms},
            odom={"vx": 0.2, "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1,
        )
    assert state.tracker.track is not None and state.tracker.track.observed
    assert state.reactive.low_front is None
    assert state.reactive.edge is None


def test_goal_only_front_block_within_arrival_distance_clears_detour_instead_of_deadlocking():
    """When a detour leaves the live target person within arrival_distance_m as
    the only front blocker, clear the detour so the robot can align or arrive
    instead of holding (0, 0) until idle_timeout_s.
    """
    from plugins.navi import policy

    cfg = policy.Config(
        reactive_experiment=True, stop_distance_m=0.60, stop_tolerance_m=0.05,
        obstacle_stop_m=0.60, half_width_m=0.20, reactive_rear_m=0.46,
        reactive_intrinsics=(80, 40., 39.5), floor_wz=0.25,
    )
    state = policy.State(target="person")
    obj = {"name": "person", "position": [-0.60, 0.], "bbox_norm": [0.05, 0.10, 0.35, 0.90],
           "confidence": 0.95, "color": "blue"}
    dm = np.full((60, 80), 4.0)
    dm[6:54, 4:28] = 0.58  # live person at 0.58 m <= arrival_distance_m (0.65 m), off-center
    for i in range(cfg.confirm_hits):
        policy.step(
            detections={"objects": [obj], "timestamp": 10.0 + 0.1 * i},
            depth={"map": dm}, odom={"vx": 0., "vy": 0., "wz": 0.},
            config=cfg, state=state, dt=0.1,
        )
    assert state.tracker.track is not None and state.tracker.track.observed

    # Simulate stale detour edge active while person is already within arrival distance.
    state.reactive.edge = (0.30, -0.35)
    state.reactive.side = -1
    state.reactive.target_heading = -0.50
    decision = policy.step(
        detections={"objects": [obj], "timestamp": 10.5},
        depth={"map": dm}, odom={"vx": 0., "vy": 0., "wz": 0.},
        config=cfg, state=state, dt=0.1,
    )
    assert state.reactive.edge is None
    assert decision.status == policy.ARRIVED or (decision.values is not None and decision.values[5] > 0.)


def test_narrow_fov_corridor_detects_walls_beyond_short_reach():
    """Corridor walls that only enter a narrow FOV beyond `reach` (1.3-2.4 m)
    still engage corridor centering instead of drifting toward one side.
    """
    left_wall = [[f, -0.75] for f in np.linspace(1.25, 2.35, 12)]
    right_wall = [[f, 0.75] for f in np.linspace(1.25, 2.35, 12)]
    pts = np.array(left_wall + right_wall, dtype=float)
    state = reactive.Avoidance()
    vx, wz = reactive.command(
        pts, 0.0, 3.0, state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(0.25, 0., 0.), dt=0.1, forward_stop=0.38,
    )
    assert vx > 0.
    assert abs(wz) < 0.05


def test_stale_detour_edge_behind_robot_clears_when_rotated_away():
    """When a stale detour edge has rotated behind -rear with |axis| >= 1.0 rad
    and the corridor straight ahead toward the person is clear, the stale edge
    must clear instead of commanding a full-speed turn away from the person.
    """
    state = reactive.Avoidance(
        side=1, axis=1.40, edge=(-0.59, -0.26), edge_offset=0.32,
        obstacle_depth=1.50, target_heading=1.21, remaining=1.2,
    )
    pts = np.array([[2.0, 0.0]], dtype=float)
    vx, wz = reactive.command(
        pts, 0.0, 1.5, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.5, yaw_gain=1., measured=(0., 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    assert state.edge is None
    assert state.side == 0
    assert wz < 0.5


def test_glass_side_low_coverage_suppresses_push_toward_glass_unless_solid_wall_critical():
    """When the right side has low depth coverage (<0.85, typical of glass
    walls with dropout holes), soft repulsion from a non-critical left wall
    must not push the robot into the glass; a critically close left wall
    (< width + 0.08 m) still repels safely.
    """
    from plugins.navi import depth as depth_mod

    dm = np.full((60, 80), 3.0, dtype=np.float32)
    dm[21:51, 54:] = np.nan  # right third ~0% valid (glass dropout)
    cov_l, cov_r = depth_mod.side_coverage(dm)
    assert cov_l > 0.95 and cov_r < 0.1

    # Non-critical left wall at 0.43 m (>= width 0.33 + 0.08 = 0.41 m) with right glass side
    left_wall = np.array([[f, -0.43] for f in np.linspace(0.4, 1.8, 12)], dtype=float)
    vx, wz = reactive.command(
        left_wall, 0.0, 3.0, reactive.Avoidance(), front=0., rear=0.60,
        half_width=0.30, margin=0.03, speed=0.30, yaw_limit=1.0, braking=0.45,
        hold=0.8, forward_floor=0., yaw_floor=0.04, yaw_gain=1.,
        measured=(0.25, 0., 0.), dt=0.1, forward_stop=0.38,
        side_coverage=(0.98, 0.65),
    )
    assert vx > 0.
    assert wz >= 0.0

    # Critically close left wall at 0.36 m (< 0.41 m) still repels right
    crit_wall = np.array([[f, -0.36] for f in np.linspace(0.4, 1.8, 12)], dtype=float)
    vx2, wz2 = reactive.command(
        crit_wall, 0.0, 3.0, reactive.Avoidance(), front=0., rear=0.60,
        half_width=0.30, margin=0.03, speed=0.30, yaw_limit=1.0, braking=0.45,
        hold=0.8, forward_floor=0., yaw_floor=0.04, yaw_gain=1.,
        measured=(0.25, 0., 0.), dt=0.1, forward_stop=0.38,
        side_coverage=(0.98, 0.65),
    )
    assert wz2 < 0.0


def test_through_glass_far_wall_does_not_trigger_corridor_pull():
    """A 1.34 m through-glass reading (> width + 0.85 m) opposite a close solid
    wall must not engage corridor centering to pull the robot sideways into
    the glass.
    """
    left_wall = [[f, -0.45] for f in np.linspace(0.5, 2.0, 12)]
    glass_far = [[f, 1.34] for f in np.linspace(0.5, 2.0, 12)]
    pts = np.array(left_wall + glass_far, dtype=float)
    vx, wz = reactive.command(
        pts, 0.05, 3.0, reactive.Avoidance(), front=0., rear=0.60,
        half_width=0.30, margin=0.03, speed=0.30, yaw_limit=1.0, braking=0.45,
        hold=0.8, forward_floor=0., yaw_floor=0.04, yaw_gain=1.,
        measured=(0.25, 0., 0.), dt=0.1, forward_stop=0.38,
        side_coverage=(0.98, 0.70),
    )
    assert vx > 0.
    assert wz >= 0.0


def test_detour_sides_extends_oblique_box_flank_across_band():
    """An oblique/deep box whose flank extends from r=+0.08 (f=0.91) to r=-0.03
    (f=1.43) with open floor for r < -0.03 must report an open left gap instead
    of hitting its own continuing flank at gap=0.08 m.
    """
    pts = np.array([
        [0.81, 0.70], [0.85, 0.40], [0.87, 0.20], [0.91, 0.08],
        [1.00, 0.06], [1.08, 0.04], [1.12, 0.03], [1.24, 0.01],
        [1.31, -0.01], [1.43, -0.03],
        [3.00, -1.00],  # visible background beyond the open left floor
    ], dtype=float)
    choices = reactive.detour_sides(pts[:, 0], pts[:, 1], 0.87, body_length=0.60, extend_oblique=True)
    left_choice = next(c for c in choices if c[0] == 1)
    assert left_choice[1] == pytest.approx(0.03)
    assert math.isinf(left_choice[2])


def test_low_front_lid_reading_does_not_overwrite_closer_advanced_edge():
    """As the robot walks toward a flat low box lid, a farther lid reading
    (>= state.low_front[0]) must not push state.low_front farther away and
    erase advance_detour progress.
    """
    from plugins.navi import depth as depth_mod

    mount = _tianyi_mount(pitch_rad=0.20, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    rear, keepout = 0.60, 0.33

    dm = np.full((480, 640), 4.0, dtype=np.float32)
    dm[445:478, 280:360] = 1.40
    pts, _ = depth_mod.obstacle_samples(dm, 0.576, h_intr, body=(mount, v_intr))
    pts[:, 0] -= rear / 2.

    state = reactive.Avoidance(body_projection=True)
    reactive.update_low_front(pts, state, keepout, rear, (dm, mount, h_intr, v_intr, None))
    initial_f = state.low_front[0]
    reactive.advance_detour(state, (0.10, 0., 0.), 1.0, rear)
    advanced_f = state.low_front[0]
    assert advanced_f == pytest.approx(initial_f - 0.10)

    # Same lid depth at initial_f must NOT reset state.low_front[0] back to initial_f.
    reactive.update_low_front(pts, state, keepout, rear, (dm, mount, h_intr, v_intr, None),
                              dt=0.1, measured=(0.3, 0., 0.))
    assert state.low_front[0] == pytest.approx(advanced_f)


def test_stale_edge_behind_robot_clears_for_new_frontal_obstacle_and_caps_depth():
    """A stale edge behind -rear with a new frontal box ahead must clear so
    reactive.command can plan a fresh detour, and obstacle_depth must not grow
    beyond 2.5 m or while reversing.
    """
    state = reactive.Avoidance(
        side=1, axis=0.04, edge=(-1.25, -0.60), edge_offset=0.32,
        obstacle_depth=1.80, target_heading=0.0, remaining=2.0,
    )
    box = np.array([[0.80, r] for r in np.linspace(-0.20, 0.40, 10)], dtype=float)
    mount = _tianyi_mount(pitch_rad=0.20, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    flank_view = (np.full((480, 640), 4.0, dtype=np.float32), mount, h_intr, v_intr, None)
    reactive.command(
        box, 0.0, 3.0, state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(0.25, 0., 0.), dt=0.1,
        forward_stop=0.38, target_observed=True, flank_view=flank_view,
    )
    assert state.edge is None
    assert state.target_heading is None

    # When target is NOT observed (mid-detour occlusion), stale_behind / new_front_obstacle
    # must NOT prematurely unlock the detour or drop target_heading.
    occ_state = reactive.Avoidance(
        side=1, axis=0.04, edge=(-0.90, -0.60), edge_offset=0.32,
        obstacle_depth=1.80, target_heading=0.35, remaining=2.0,
    )
    reactive.command(
        box, 0.0, 3.0, occ_state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(0.25, 0., 0.), dt=0.1,
        forward_stop=0.38, target_observed=False,
    )
    assert occ_state.edge is not None
    assert occ_state.target_heading == pytest.approx(0.35)

    # While reversing, obstacle_depth must not grow.
    rev_state = reactive.Avoidance(
        side=-1, axis=0.0, edge=(0.20, 0.45), edge_offset=0.32,
        obstacle_depth=0.50, target_heading=0.1, remaining=1.0,
    )
    long_wall = np.array([[f, -0.45] for f in np.linspace(0.20, 5.0, 40)], dtype=float)
    reactive.command(
        long_wall, 0.0, 5.0, rev_state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(-0.40, 0., 0.), dt=0.1,
        forward_stop=0.38, target_observed=True, flank_view=flank_view,
    )
    assert rev_state.obstacle_depth == pytest.approx(0.50)


def test_lens_glare_speckle_below_17cm_filtered_and_near_front_ignores_behind_nose_and_expires():
    """Ultra-close lens-glare speckles (<0.17 m) are filtered generically in
    obstacle_samples; retain_front_stop ignores points behind -0.05 m and
    expires an unverified near_front after 1.5 s of open front clearance.
    """
    from plugins.navi import depth as depth_mod

    glare = np.full((60, 80), 2.5, dtype=np.float32)
    glare[24:45, 38:42] = 0.16
    pts, _ = depth_mod.obstacle_samples(glare, 0.576)
    assert float(pts[:, 0].min()) > 2.0

    # Points behind -0.05 m must not latch near_front.
    state = reactive.Avoidance(side=1, edge=(0.5, 0.4), target_heading=0.2)
    behind = np.array([[-0.076, -0.05], [2.0, 0.0]], dtype=float)
    assert not reactive.retain_front_stop(behind, state, 0.33, 0.60, 0.38, dt=0.1)
    assert state.near_front is None

    # Latched near_front without depth_view clears after >= 1.5 s of open corridor (> stop_line + 0.25).
    state.near_front = (0.10, 0.0)
    open_pts = np.array([[2.0, 0.0]], dtype=float)
    for _ in range(14):
        assert reactive.retain_front_stop(open_pts, state, 0.33, 0.60, 0.38, dt=0.1)
    assert not reactive.retain_front_stop(open_pts, state, 0.33, 0.60, 0.38, dt=0.1)
    assert state.near_front is None


def test_outer_wall_does_not_block_detour_exit_and_sub_deadband_creep_clamps_to_zero():
    """A corridor wall on the outer side of a detour must not block unlocking
    state.edge to return away from that wall, and side-limited creep below
    0.03 m/s must clamp to 0.0 so idle/escape watchdogs can act.
    """
    # Detouring right (side=-1) past a chair, right corridor wall at r=+0.34 m (side_room=0.01 < 0.06),
    # left/return side open. Chair is far behind (along=-1.8, obstacle_depth=0.5, tail=0.6 -> <=0).
    state = reactive.Avoidance(
        side=-1, axis=0.0, edge=(-1.8, 0.50), edge_offset=0.40,
        obstacle_depth=0.50, target_heading=0.50, remaining=0.0,
    )
    # Wall at f=0.40..0.80 (outside turn_radius=0.454 so turn_clear=True) on right (r=+0.34)
    right_wall = np.array([[0.45, 0.34], [0.65, 0.34], [0.85, 0.34]], dtype=float)
    reactive.command(
        right_wall, 0.50, 2.5, state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(0.0, 0., 0.), dt=0.1,
        forward_stop=0.38, target_observed=False,
    )
    assert state.edge is None

    # Sub-deadband side-limited creep (<0.03 m/s) with forward_floor=0 clamps to 0.0.
    creep_state = reactive.Avoidance()
    tight_side = np.array([[0.35, 0.332], [2.5, 0.0]], dtype=float)  # lateral = 0.002 -> side_speed ~0.006 m/s
    vx, _ = reactive.command(
        tight_side, 0.0, 2.5, creep_state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(0.0, 0., 0.), dt=0.1,
        forward_stop=0.38, target_observed=True,
    )
    assert creep_state.side_limited
    assert creep_state.forward_below_floor
    assert vx == 0.0


def test_direct_clear_unlocks_detour_early_for_close_visible_person():
    """After passing a box (remaining <= margin, flank_clearance >= pivot_radius)
    with a close confirmed person visible in an unobstructed corridor along
    target_yaw, state.edge unlocks even if flank_clear_depth is None (narrow FOV).
    """
    mount = _tianyi_mount(pitch_rad=0.20, tx=0.076, tz=1.49)
    h_intr = (640, 492.63, 318.41)
    v_intr = (480, 492.63, 228.73)
    flank_view = (np.full((480, 640), 4.0, dtype=np.float32), mount, h_intr, v_intr, None)
    # Robot turned ~40 deg left (axis=-0.70) away from the box flank (outside narrow FOV)
    # after passing it (along=-1.25, across=-0.55), with confirmed person close on the right.
    axis = -0.70
    c, s = math.cos(axis), math.sin(axis)
    along, across = -1.25, -0.70
    state = reactive.Avoidance(
        side=1, axis=axis, edge=(c * along - s * across, s * along + c * across),
        edge_offset=0.40, obstacle_depth=0.50, target_heading=-0.75, remaining=0.0,
    )
    clear = np.array([[3.5, 0.0]], dtype=float)
    reactive.command(
        clear, -0.75, 0.65, state, front=0., rear=0.60, half_width=0.30, margin=0.03,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.04, yaw_gain=1., measured=(0.25, 0., 0.), dt=0.1,
        forward_stop=0.38, target_observed=True, flank_view=flank_view,
    )
    assert state.edge is None
    assert state.target_heading is None


def test_detour_escape_does_not_spin_into_outer_side_wall():
    """During a left detour (side=+1), a close frontal wall on the outer/left
    side (r < -0.05) must suppress outward escape so the robot does not spin
    face-first into the wall (Shanmao R1 17:09:15-16).
    """
    state = reactive.Avoidance(
        side=1, axis=0.20, edge=(0.25, -0.15), edge_offset=0.32,
        obstacle_depth=0.50, target_heading=-0.50, remaining=1.0,
    )
    # Left wall entering front corridor at f=0.40 m, r=-0.16..-0.30 m (outer wall for side=+1)
    pts = np.array([[0.40, -0.16], [0.42, -0.18], [0.45, -0.25], [0.48, -0.30], [2.0, 0.30]], dtype=float)
    vx, wz = reactive.command(
        pts, -0.50, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.30, yaw_limit=1.0, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.10, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
    )
    assert vx == 0.0
    assert wz <= 0.0


def test_supported_surface_rejects_flat_floor_slope_while_keeping_vertical_box():
    """On a 480p fixed-camera depth map (use_body=False), supported_surface=True
    rejects a gentle monocular floor slope (even with mild vertical gradient)
    while retaining a vertical wall/box surface.
    """
    from plugins.navi import depth as depth_mod

    h, w = 480, 640
    dm = np.full((h, w), 2.5, dtype=np.float32)
    # Gentle corridor floor slope across rows 320..407 (1.50 m -> 1.15 m, ~0.04 m per 10 px)
    for row in range(320, 408):
        dm[row, :] = 1.50 - 0.35 * (row - 320) / 87.0
    # Vertical box at 1.80 m in rows 200..310
    dm[200:310, 280:360] = 1.80
    pts, _ = depth_mod.obstacle_samples(dm, 0.793, (640, 314.96, 336.65), supported_surface=True)
    center = pts[np.abs(pts[:, 1]) <= 0.22]
    assert len(center) > 0
    assert float(center[:, 0].min()) > 1.70


def test_detour_escape_does_not_spin_into_blinded_outer_wall():
    """Even when a close outer wall (< 0.17 m) drops outer depth coverage below
    0.50 so no returns remain beyond -width, a left detour must still steer away
    from the close left-side face instead of spinning into it (R1 17:09:16.58).
    """
    state = reactive.Avoidance(
        side=1, axis=0.15, edge=(0.20, -0.15), edge_offset=0.32,
        obstacle_depth=0.50, target_heading=-0.59, remaining=1.8,
    )
    pts = np.array([[0.30, -0.12], [0.34, -0.10], [2.0, 0.30]], dtype=float)
    vx, wz = reactive.command(
        pts, -0.59, 2.0, state, front=0., rear=0.46, half_width=0.20, margin=0.02,
        speed=0.38, yaw_limit=0.80, braking=0.45, hold=0.8, forward_floor=0.,
        yaw_floor=0.05, standstill_floor=0.25, yaw_gain=1., measured=(0.10, 0., 0.),
        dt=0.1, forward_stop=0.60, target_observed=True,
        side_coverage=(0.01, 0.95),
    )
    assert vx == 0.0
    assert wz < 0.0


def test_front_hold_escape_unsticks_corner_in_045_to_stop_line_even_with_blocked_edge():
    """When a non-target corner sits at 0.50 m (inside [0.45 m, forward_stop])
    with an open right side and blocked_edge latched, after front_hold_escape_s
    the robot pivots safely toward the open side instead of deadlocking.
    """
    from plugins.navi import policy

    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, front_hold_escape_s=0.3,
        reactive_intrinsics=(80, 62., 40.), floor_wz=0.25,
    )
    state = policy.State(target="person")
    clear = np.full((60, 80), 2.5, dtype=np.float32)
    person = [{"name": "person", "confidence": 0.92, "position": [0.0, 0.0],
               "bbox_norm": [0.42, 0.10, 0.58, 0.85], "color": "green"}]
    for i in range(cfg.confirm_hits):
        t = 1.0 + i * 0.1
        policy.step(detections={"timestamp": t, "objects": person},
                    depth={"map": clear, "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)

    # Corner at 0.50 m across left/center, open corridor on right (2.5 m).
    corner = np.full((60, 80), 2.5, dtype=np.float32)
    corner[:, :48] = 0.50
    state.reactive.blocked_edge = (0.50, 0.10)
    state.reactive.edge = (0.50, -0.10)
    state.reactive.side = 1
    state.reactive.target_heading = 0.0

    escaped = None
    for i in range(10):
        t = 2.0 + i * 0.1
        d = policy.step(detections={"timestamp": t, "objects": person},
                        depth={"map": corner, "source_ms": int(t * 1000)},
                        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1)
        if d.values and d.values[0] == 0.0 and d.values[5] < -0.20 and "脱困" in d.reason:
            escaped = d
            break
    assert escaped is not None, "expected safe in-place escape pivot toward open right side"


def test_front_hold_escape_holds_strictly_stopped_below_045_m():
    """Hard safety bound: an obstacle/foot closer than 0.45 m (e.g. 0.35 m) must
    NEVER trigger an in-place escape pivot, whether the target is lost
    (_recovery_brake) or visible (_reactive_decision).
    """
    from plugins.navi import policy

    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, front_hold_escape_s=0.3,
        reactive_intrinsics=(80, 40., 39.5), floor_wz=0.25,
    )
    # 1) Target lost (_recovery_brake): obstacle at 0.35 m on left/center, open on right.
    state_lost = policy.State(target="person")
    close_dm = np.full((60, 80), 2.5, dtype=np.float32)
    close_dm[:, :45] = 0.35
    for tick in range(10):
        d = policy.step(detections={"objects": []},
                        depth={"source_ms": 100 + tick * 100, "map": close_dm},
                        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state_lost, dt=0.1)
        assert "脱困" not in d.reason
        if d.values is not None:
            assert d.values == [0.] * 6

    # 2) Target visible (_reactive_decision): obstacle at 0.35 m, distant person at 2.5 m.
    state_vis = policy.State(target="person")
    clear = np.full((60, 80), 2.5, dtype=np.float32)
    person = [{"name": "person", "confidence": 0.92, "position": [0.0, 0.0],
               "bbox_norm": [0.42, 0.10, 0.58, 0.85], "color": "green"}]
    for i in range(cfg.confirm_hits):
        t = 1.0 + i * 0.1
        policy.step(detections={"timestamp": t, "objects": person},
                    depth={"map": clear, "source_ms": int(t * 1000)},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state_vis, dt=0.1)
    for i in range(10):
        t = 2.0 + i * 0.1
        d = policy.step(detections={"timestamp": t, "objects": person},
                        depth={"map": close_dm, "source_ms": int(t * 1000)},
                        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state_vis, dt=0.1)
        assert "脱困" not in d.reason
        assert d.values is None or d.values[0] == 0.0 and d.values[5] == 0.0
