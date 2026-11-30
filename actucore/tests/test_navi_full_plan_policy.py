from types import SimpleNamespace

import pytest

from plugins.navi import policy
from plugins.navi.timing import PublishedCommands
from test_navi_compensated_motion import gap_observation


def test_retained_route_registration_composes_velocity_islands():
    feedback, history = gap_observation([(stamp, (.2, 0., 0.)) for stamp in (1000, 1100, 1500, 1600)])
    timeline = feedback["velocity_timeline"]
    geometry = SimpleNamespace(camera_approx=False)
    view = policy.motion_registration(timeline.at(1000), timeline.at(1600), 1000, 1600, geometry,
                                      ((.2, 0., 0.),), feedback, policy.Config(),
                                      dict(capture_ms=1000, published_commands=history))
    assert view.forward == pytest.approx(-.04)
    assert view.shift_error >= .08
    with pytest.raises(policy.DwaFrameMismatch):
        policy.motion_registration(timeline.at(1000), timeline.at(1600), 1000, 1600, geometry,
                                   ((.2, 0., 0.),), feedback, policy.Config(),
                                   dict(capture_ms=1000, pose_epoch_mismatch=True))


def test_stuck_uses_sent_velocity_ramp_during_slow_start():
    state = policy.State()
    config = policy.Config(stuck_window_s=.3, motion_acceleration=(.08, .2, .8))
    history = PublishedCommands(((1000, (.5, 0., 0.), 3000),), 0)
    for now in range(1100, 1901, 100):
        speed = .08 * (now - 1000) / 1000
        assert not policy._stuck(dict(vx=speed), state, .5, .1, config, history=history, now=now)
    for now in range(2000, 2800, 100):
        reason = policy._stuck(dict(vx=0.), state, .5, .1, config, history=history, now=now)
    assert "blocked" in reason


def test_camera_route_keeps_command_estimate_separate_from_feedback(monkeypatch):
    import numpy as np
    geometry = policy.Geometry(None, None, np.eye(4), .15, .12, None)
    route = policy.Detour(None, ((0., 0.), (.5, 0.), (.9, .18)), geometry)
    previous = (.13, 0., 0.)
    original = policy.dwa.track_route
    motions = []

    def track(*args, **kwargs):
        motions.append(kwargs.get("motion"))
        return original(*args, **kwargs)

    monkeypatch.setattr(policy.dwa, "track_route", track)
    assert policy.camera_route_command(route, policy.Config(), (2., .4), .25, previous, previous, .08,
                                       occupied=(), require_turn=False)
    assert motions and motions[0] is not None
    assert motions[0].measured is None and motions[0].previous == previous


def test_frozen_detour_goal_survives_only_bounded_same_stream_gap():
    from test_navi_dwa import _geometry

    geometry = _geometry()
    feedback, history = gap_observation([(stamp, (.2, 0., 0.)) for stamp in (1000, 1100, 1500, 1600)])
    anchor = policy.DetourGoal(2., 0., reference_ms=1000)
    depth = dict(capture_ms=1000, published_commands=history)
    anchor.advance(feedback, (0., 0., 0.), .1, now_ms=1600, geometry=geometry, config=policy.Config(), depth=depth)
    assert not anchor.registration_missing
    assert anchor.x == pytest.approx(1.96)
    assert anchor.predicted_m >= .08
    assert anchor.source_anchor[2] == (2., 0.)
    anchor.advance(feedback, (0., 0., 0.), .1, now_ms=1600, geometry=geometry, config=policy.Config(),
                   depth=dict(depth, pose_epoch_mismatch=True))
    assert anchor.registration_missing


def test_graph_sees_registered_obstacle_and_observed_space_at_control_time():
    import numpy as np
    from plugins.navi import local_path

    free = (local_path.FORWARD >= .4) & (local_path.FORWARD < 2.)
    hit = (abs(local_path.FORWARD - 1.) < .01) & (abs(local_path.RIGHT) < .01)
    view = local_path.GridTransform(forward=-.4)
    registered_free, occupied = policy._scene_grid(free, view, (view.squares(hit),))
    assert np.all(occupied[(abs(local_path.FORWARD - .6) < .01) & (abs(local_path.RIGHT) < .01)])
    assert not occupied[hit].any()
    assert not registered_free[occupied].any()
    assert registered_free[local_path.START]


def test_observation_accepts_rolling_arc_only_with_full_stopping_room():
    from test_navi_dwa_integration import observation_case

    config, state, depth, odom = observation_case()
    config.floor_wz = .4
    config.floor_wz_moving = .1
    scan, geometry = state.active_scan, config.scan_geometry
    scan.update(depth, odom, geometry, receipt_only=True)
    state.dwa_odom = odom
    state.dwa_trace = dict(angular_checks=0, angular_cache_hits=0)
    scan.route_segment, scan.advance_m, scan.origin = True, 1., scan.pose
    assert policy._check_dwa_turn(depth, config, state, geometry, (3., 0.), "observation", (.1, 0., .2))
    assert state.dwa_proposal.guard.trace.travel_bound_m > 0.
    scan.advance_m = .01
    assert not policy._check_dwa_turn(depth, config, state, geometry, (3., 0.), "observation", (.1, 0., .2))


@pytest.mark.parametrize("reason", ["candidate_budget", "search_deadline"])
def test_incomplete_work_does_not_advance_obstacle_recovery(monkeypatch, reason):
    state = policy.State()
    scan = state.active_scan
    monkeypatch.setattr(scan, "new_dwa_view", lambda: True)

    def incomplete(*args):
        state.dwa_trace["fallback_reason"] = reason

    monkeypatch.setattr(policy, "_dwa_route_motion", incomplete)
    policy._dwa_recovery_route({}, policy.Config(), state, None, .8, 2., 0.)
    assert scan.dwa_failures == 0


def test_any_angle_chord_retains_the_observed_part_before_frontier():
    from plugins.navi import local_path
    import numpy as np
    from test_navi_dwa import _geometry

    geometry = _geometry()
    route = policy.Detour(None, ((0., 0.), (.05, 0.), (1.8, .6)), geometry, reachable_prefix=True)
    free = np.ones(local_path.SHAPE, dtype=bool) & (local_path.FORWARD < .9)
    clipped, visible = policy._observed_graph_prefix(route, free, None)
    assert .79 < clipped.points[visible - 1][0] < .9
    assert clipped.points[-1] == route.points[-1]


@pytest.mark.parametrize("initial_blind", [0., .15])
def test_visible_prefix_does_not_join_disconnected_free_space(initial_blind):
    from plugins.navi import local_path
    from test_navi_dwa import _geometry

    geometry = _geometry()
    route = policy.Detour(None, ((0., 0.), (1.2, 0.)), geometry, reachable_prefix=True)
    free = ((local_path.FORWARD >= initial_blind) & (local_path.FORWARD < .3)) | (local_path.FORWARD > .9)
    clipped, visible = policy._observed_graph_prefix(route, free, None)
    assert .19 < clipped.points[visible - 1][0] < .3
    assert clipped.points[-1] == route.points[-1]


def test_repair_selector_keeps_disconnected_registered_suffix_in_preview(monkeypatch):
    import numpy as np
    from plugins.navi import local_path, dwa
    from test_navi_dwa import _geometry

    geometry = _geometry()
    occupied = np.zeros(local_path.SHAPE, dtype=bool)
    # The acquisition image alone cannot describe the support in the control frame.
    image_free = ~occupied
    registered_free = (local_path.FORWARD < .3) | (local_path.FORWARD > .9)
    route = policy.Detour(None, ((0., 0.), (1.2, 0.)), geometry, reachable_prefix=True)
    state = policy.State(target="chair")
    state.active_scan = SimpleNamespace(grid=lambda: (image_free, occupied), receipt_only=False, motion=(0., 0., 0.))
    state.dwa_budget = dwa.CandidateBudget(64)
    state.dwa_trace["attempts"] = []
    config = policy.Config(local_planning=True, scan_geometry=geometry, local_geometry=geometry)
    refs = []

    def capture(depth, config, state, reference, *args, **kwargs):
        refs.append(reference)

    monkeypatch.setattr(policy, "dwa_grid_pose", lambda *args: None)
    monkeypatch.setattr(policy, "_clearance_survey", lambda *args, **kwargs: (registered_free, local_path.GridTransform()))
    monkeypatch.setattr(policy, "_graph_grid", lambda *args: (registered_free, occupied))
    monkeypatch.setattr(local_path, "clearance_route", lambda *args, **kwargs: route)
    monkeypatch.setattr(policy, "_dwa_detour", capture)
    policy._repair_detour_segment(dict(ground=image_free, control_ms=1000), config, state, geometry, None, 1.7, 0.,
                                  SimpleNamespace(side=1., route_id=1), (0., 0., 1., 0., 1.), route)
    assert .19 < refs[0].points[-1][0] < .3
    assert refs[0].preview[-1] == route.points[-1]
    assert not state.dwa_trace["repair_searches"][0]["complete"]
