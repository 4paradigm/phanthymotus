import numpy as np
import pytest

from plugins.navi.camera import HorizontalIntrinsics
from plugins.navi.depth import ground_mask
from plugins.navi import local_path as replay

DECLARED_SPEEDS = ((0., .6), (0., .4))


@pytest.mark.parametrize("surface", ["floor", "missing", "foreground"])
def test_near_ground_projection_distinguishes_floor_endpoints_from_missing_or_weak_returns(surface):
    horizontal = HorizontalIntrinsics(640, 420, 319.5)
    vertical = (480, 420, 239.5)
    geometry = replay.camera_square(horizontal, vertical, .20)
    tangent = (np.arange(480) - 239.5) / 420
    floor = .42 / np.maximum(tangent, .001)
    frame = np.broadcast_to(floor[:, None], (480, 640)).copy()
    if surface != "floor":
        frame[371:378, 310:330] = np.nan if surface == "missing" else 1.055
    ground = ground_mask(frame, horizontal, vertical)
    assert ground is not None

    grid = replay.observe(frame, geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION, ground)
    free, occupied = grid
    clear = replay.confirmed_free(grid)
    center_col = replay.START[1]
    # The edited pixels do not replace the measured floor endpoints at 1 m.
    near = replay.START[0] + 20, center_col
    assert free[near] and clear[near] and not occupied[near]
    patched = replay.START[0] + 26, center_col
    assert bool(free[patched]) is (surface == "floor")
    assert bool(clear[patched]) is (surface == "floor")
    assert not occupied[patched]
    if surface == "foreground":
        weak = replay.START[0] + 21, center_col
        assert not free[weak] and not clear[weak]
    # The floor at 0.55 m is below the image.
    blind = replay.START[0] + 11, center_col
    assert not free[blind] and not clear[blind] and not occupied[blind]


@pytest.mark.parametrize("height", [.08, .199, .201])
@pytest.mark.parametrize("calibrated", [False, True])
def test_camera_grid_keeps_supported_raised_surfaces(height, calibrated):
    horizontal = HorizontalIntrinsics(640, 315, 337)
    vertical = (480, 420, 243)
    geometry = replay.camera_square(horizontal, vertical, .20)
    if calibrated:
        geometry = replay.body_square(geometry, {"body_from_optical": geometry.base_from_optical})
    tangent = (np.arange(480) - 243) / 420
    camera_height = .65
    floor = np.minimum(camera_height / np.maximum(tangent - .02, .001), 4.)
    frame = np.broadcast_to(floor[:, None], (480, 640)).copy()
    patch = np.s_[427:439, 320:345]
    frame[patch] *= (camera_height - height) / camera_height
    ground = ground_mask(frame, horizontal, vertical)
    assert ground is not None and not ground[patch].any()

    args = (frame, geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION, ground)
    grid = replay.observe(*args)
    free, occupied = grid
    _, safety_occupied = replay.observe(*args, check_free_space=False)
    np.testing.assert_array_equal(safety_occupied, occupied)
    center = ((abs(replay.RIGHT) <= .05) & (replay.FORWARD >= frame[patch].min() - .025)
              & (replay.FORWARD <= frame[patch].max() + .025))
    assert (occupied & center).any()
    assert not (occupied & free).any()


def test_grid_can_make_a_complete_right_detour_with_confirmed_space():
    grid = np.full((34, 33), replay.FREE, dtype=np.int8)
    grid[10:16, 12:19] = replay.OCCUPIED
    start, right, goal = (5, 15), (13, 22), (22, 15)
    path = replay.plan_right(grid, start, right, goal, (2, 2))
    assert path is not None
    assert path[0] == start and path[-1] == goal and right in path
    for row, col in path:
        assert not (grid[row-2:row+3, col-2:col+3] == replay.OCCUPIED).any()


def test_unknown_near_the_current_footprint_blocks_a_detour():
    grid = np.full((34, 33), replay.UNKNOWN, dtype=np.int8)
    # Distant right passage is clear. The first step still enters a blind area.
    grid[9:, :] = replay.FREE
    assert replay.plan_right(grid, (5, 15), (13, 22), (22, 15), (2, 2)) is None


def test_a_diagonal_step_checks_the_intermediate_sweep():
    allowed = np.zeros((8, 8), dtype=bool)
    allowed[3, 3] = allowed[4, 4] = True
    assert replay.shortest_path(allowed, (3, 3), (4, 4)) is None


def test_velocity_ramp_checks_hits_up_to_the_edge_of_the_sweep():
    geometry = replay.Geometry(None, None, np.eye(4), .20, .20, None)
    free = np.zeros(replay.SHAPE, dtype=bool)
    occupied = np.zeros_like(free)
    velocities = ((-.30, 0.),)
    assert replay.transition_clear((free, occupied), geometry, .25, 1.45, velocities)
    # The rear sweep ends at -0.635 m. It reaches the -0.65 m cell's
    # front edge at -0.625 m, but not the next cell's at -0.675 m.
    occupied[replay.START[0] - 14, replay.START[1]] = True
    assert replay.transition_clear((free, occupied), geometry, .25, 1.45, velocities)
    occupied[replay.START[0] - 13, replay.START[1]] = True
    assert not replay.transition_clear((free, occupied), geometry, .25, 1.45, velocities)


def test_search_prefers_a_clearer_path_when_distance_costs_are_close():
    allowed = np.ones((5, 7), dtype=bool)
    allowed[2, 3] = False
    clearance_cost = np.zeros_like(allowed, dtype=float)
    clearance_cost[:2, 1:6] = .2
    path = replay.shortest_path(allowed, (2, 0), (2, 6), cell_cost=clearance_cost)
    assert (3, 3) in path
    assert not any(row < 2 for row, _ in path)


@pytest.mark.parametrize("observed", [False, True])
def test_observed_detour_cannot_route_through_an_unknown_band(observed):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .20)
    occupied = (abs(replay.RIGHT) <= .10) & np.isclose(replay.FORWARD, .90)
    free = ~occupied
    if not observed:
        free &= replay.FORWARD >= .30
    route = replay._checked_translation(None, None, geometry, .25, .90, 1., 500, 600,
                                        velocity_limits=None, observed_grid=(free, occupied),
                                        body_half_width=.20)
    assert (route is not None) is observed


def test_observed_detour_can_stop_at_a_known_prefix_before_occlusion():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .20)
    occupied = (abs(replay.RIGHT) <= .10) & np.isclose(replay.FORWARD, 1.40)
    free = (replay.FORWARD <= 1.) & ~occupied
    route = replay._checked_translation(None, None, geometry, .25, 1.40, 1., 500, 600,
                                        velocity_limits=None, observed_grid=(free, occupied),
                                        body_half_width=.20)
    assert route is not None
    assert .1 <= route.points[-1][0] <= 1. - geometry.front + 1e-9


@pytest.mark.parametrize("case", ["open_side", "wall", "unobserved"])
@pytest.mark.parametrize("execute", [False, True])
def test_camera_route_can_sweep_unknown_cells_towards_an_observed_waypoint(case, execute):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .20)
    occupied = (abs(replay.RIGHT) <= .10) & np.isclose(replay.FORWARD, .90)
    if case == "wall":
        occupied |= np.isclose(replay.FORWARD, .30)
    free = ((replay.FORWARD >= .30) & (replay.FORWARD <= 1.20)
            & (replay.RIGHT >= .45) & (replay.RIGHT <= .80) & ~occupied)
    if case == "unobserved":
        free[:] = False
    route = replay._checked_translation(None, None, geometry, .25, .90, 1., 500, 600,
                                        velocity_limits=DECLARED_SPEEDS if execute else None,
                                        observed_grid=(free, occupied),
                                        body_half_width=.20, allow_unknown=True)
    if case != "open_side":
        assert route is None
        return
    assert route is not None
    if execute:
        assert route.command and replay.transition_clear((free, occupied), geometry, .25, 1.15, (route.command,))
    forward, right = route.points[-1]
    assert .30 <= forward <= 1.20 and .45 <= right <= .80
    allowed = replay.allowed_centers(replay._route_grid((free, occupied)), replay.START,
                                     (4, 5, 4), allow_unknown=True)
    assert all(allowed[
        replay.START[0] + round(f / .05), replay.START[1] + round(r / .05)] for f, r in route.points)


@pytest.mark.parametrize("initial_hit", [False, True])
def test_current_discrete_envelope_can_contain_unknown_but_not_occupied(initial_hit):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .23)
    occupied = (abs(replay.RIGHT) <= .10) & np.isclose(replay.FORWARD, .90)
    occupied[replay.START[0] - 5, replay.START[1]] = initial_hit
    free = (replay.FORWARD > -.249) & ~occupied
    route = replay._checked_translation(None, None, geometry, .28, .90, 1., 500, 600,
                                        velocity_limits=None, observed_grid=(free, occupied),
                                        body_half_width=.23)
    assert (route is not None) is not initial_hit


@pytest.mark.parametrize("side", [-1., 1.])
def test_partial_route_selects_the_reachable_point_toward_the_original_target(side):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .23)
    wall = np.isclose(replay.FORWARD, 1.15)
    route = replay._checked_translation(None, None, geometry, .28, 1.15, side, 500, 600,
                                        velocity_limits=None, observed_grid=(~wall, wall),
                                        body_half_width=.23, target=(2.4, side * .95, .60, .05),
                                        closest=True)
    assert route is not None
    forward, right = route.points[-1]
    assert forward == pytest.approx(.85)
    assert right == pytest.approx(side * .95)


def test_partial_endpoint_has_a_prefix_above_the_declared_velocity_floor():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .23)
    wall = np.isclose(replay.FORWARD, .35)
    route = replay._checked_translation(None, None, geometry, .28, .35, 1., 500, 600,
                                        velocity_limits=((0., .35), (.30, .40)), allow_forward=False,
                                        observed_grid=(~wall, wall), body_half_width=.23,
                                        target=(1.8, .35, .6, .05), closest=True)
    assert route is not None and route.command is not None
    assert route.command[0] == 0. and -.4 <= route.command[1] <= -.30
    assert route.points[1] == pytest.approx((0., .35))


def test_front_depth_can_execute_a_detour_with_an_unmeasured_prefix():
    horizontal = HorizontalIntrinsics(640, 315, 337)
    vertical = (480, 420, 243)
    geometry = replay.camera_square(horizontal, vertical, .23)
    tangent = (np.arange(480) - 243) / 420
    floor = np.minimum(.42 / np.maximum(tangent - .02, .001), 4.0)
    frame = np.broadcast_to(floor[:, None], (480, 640)).copy()
    frame[200:240, 318:358] = .90
    ground = ground_mask(frame, horizontal, vertical)
    assert ground is not None
    free, occupied = replay.observe(frame, geometry, replay.RIGHT, replay.FORWARD,
                                    replay.RESOLUTION, ground)
    assert free.any() and occupied.any()
    detour = replay._checked_translation(frame, ground, geometry, .33, .90, 1., 500, 600,
                                         velocity_limits=DECLARED_SPEEDS)
    assert detour is not None and detour.command is not None
    assert -detour.command[1] > 0.


def test_detour_limits_travel_to_the_checked_prefix_over_the_full_timeout(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)

    def observed(_frame, _geometry, right, forward, _resolution, _ground):
        known_obstacle = (abs(right) <= .05) & np.isclose(forward, .9)
        free = (abs(right) <= .35 + 1e-9) & (forward > .20) & (forward <= .30 + 1e-9)
        return free, known_obstacle

    monkeypatch.setattr(replay, "observe", observed)
    command = replay._checked_translation(None, None, geometry, .33, .9, 1, 500, 600,
                                          velocity_limits=DECLARED_SPEEDS)
    assert command is not None
    vx, vy = command.command
    assert .095 / 1.15 < vx <= .6
    assert 0 < -vy <= .4
    assert np.hypot(vx, vy) * 1.15 <= np.hypot(*command.points[1]) + 1e-12


@pytest.mark.parametrize("side", [-1., 1.])
def test_live_detour_tries_a_wider_bypass_and_later_rejoin(monkeypatch, side):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)

    def observed(_frame, _geometry, right, forward, _resolution, _ground):
        box = (abs(right) <= .05) & (forward >= .85) & (forward <= 1.26)
        side_obstacle = np.isclose(right, side * .55) & np.isclose(forward, .90)
        return np.ones_like(box), box | side_obstacle

    monkeypatch.setattr(replay, "observe", observed)
    command = replay._checked_translation(None, None, geometry, .33, .90, side, 500, 600,
                                          velocity_limits=DECLARED_SPEEDS)
    assert command is not None
    vx, vy = command.command
    assert vx > 0 and vy * side < 0
    assert abs(vx) != pytest.approx(abs(vy))
    assert np.hypot(vx, vy) > .10
    assert vx <= .6 and abs(vy) <= .4


def test_near_detour_can_choose_a_verified_lateral_only_command(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = (abs(replay.RIGHT) <= .05) & np.isclose(replay.FORWARD, .9)
    monkeypatch.setattr(replay, "observe", lambda *args: (~box, box))
    depth = {"frame_id": 500, "ground": box, "map": box}
    planner = replay.PlanCache()
    limits = ((.04, .20), (.03, .07))
    command = planner.translation(depth, geometry, .33, .90, 1., 500, 600,
                                  allow_forward=False, velocity_limits=limits)
    assert command is not None and command[0] == 0
    assert .03 <= -command[1] <= .07


def test_short_lateral_prefix_uses_a_longer_checked_move_when_clear():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .20)
    occupied = (abs(replay.RIGHT) <= .1) & np.isclose(replay.FORWARD, .90)
    detour = replay._checked_translation(
        None, None, geometry, .30, .90, 1., 800, 600, velocity_limits=DECLARED_SPEEDS,
        allow_forward=False, observed_grid=(~occupied, occupied))
    assert detour is not None
    assert detour.command[0] == 0.
    assert detour.command[1] <= -.15 / 1.45
    assert replay.transition_clear((~occupied, occupied), geometry, .30, 1.45,
                                   (detour.command,))


@pytest.mark.parametrize('side', [-1., 1.])
def test_detour_falls_back_to_strafe_then_forward_with_bumi_speed_ranges(side):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .21)
    box = (abs(replay.RIGHT) <= .05) & np.isclose(replay.FORWARD, .9)
    free = (replay.FORWARD <= .25) & (abs(replay.RIGHT) <= .65)
    limits = ((.25, .55), (.12, .20))
    args = (None, None, geometry, .31, .90, side, 500, 300)
    detour = replay._checked_translation(*args, velocity_limits=limits, allow_forward=False,
                                         observed_grid=(free, box))
    assert detour is not None
    assert detour.command[0] == 0. and .12 <= -side * detour.command[1] <= .20
    assert detour.points[1][0] == 0.
    assert detour.points[-1][0] > .9 and detour.points[-1][1] == 0.
    limited_view = replay._checked_translation(*args, velocity_limits=limits, allow_forward=False,
                                               observed_grid=(free & (abs(replay.RIGHT) < .4), box))
    assert limited_view.command == detour.command


@pytest.mark.parametrize("start_occupied", [False, True])
def test_live_detour_stops_if_the_start_or_passing_lane_is_blocked(monkeypatch, start_occupied):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)

    def observed(_frame, _geometry, right, forward, _resolution, _ground):
        if start_occupied:
            occupied = np.isclose(right, 0) & (np.isclose(forward, .2) | np.isclose(forward, .9))
        else:
            occupied = ((np.isclose(right, 0) & np.isclose(forward, .90))
                        | np.isclose(forward, .60))
        return np.ones_like(occupied), occupied

    monkeypatch.setattr(replay, "observe", observed)
    assert replay._checked_translation(None, None, geometry, .33, .90, 1., 500, 600,
                                       velocity_limits=DECLARED_SPEEDS) is None


@pytest.mark.parametrize("side", [-1., 1.])
def test_live_detour_can_continue_along_the_side_when_centerline_is_blocked(monkeypatch, side):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = np.isclose(replay.RIGHT, 0.) & np.isclose(replay.FORWARD, .90)
    center_wall = np.isclose(replay.RIGHT, 0.) & (replay.FORWARD >= 1.35)
    occupied = box | center_wall
    monkeypatch.setattr(replay, "observe", lambda *args: (~occupied, occupied))

    detour = replay._checked_translation(None, None, geometry, .33, .90, side, 500, 600,
                                         velocity_limits=DECLARED_SPEEDS)

    assert detour is not None and detour.command is not None
    assert -side * detour.command[1] > 0.
    forward, right = detour.points[-1]
    assert forward >= 1.35 and side * right >= .35


def test_live_detour_can_enter_passing_lane_without_a_complete_exit(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = (abs(replay.RIGHT) <= .15) & np.isclose(replay.FORWARD, .90)
    wall = np.isclose(replay.FORWARD, 1.35)
    occupied = box | wall
    monkeypatch.setattr(replay, "observe", lambda *args: (~occupied, occupied))

    detour = replay._checked_translation(None, None, geometry, .33, .90, 1.,
                                         800, 600, velocity_limits=DECLARED_SPEEDS)

    assert detour is not None and detour.command is not None
    assert detour.command[1] < 0.
    assert .90 <= detour.points[-1][0] < 1.35
    assert replay.transition_clear((~occupied, occupied), geometry, .33, 1.45,
                                   ((0., 0.), detour.command))


@pytest.mark.parametrize("stop", [.45, .60, .90])
def test_detour_can_finish_at_the_requested_standoff_before_the_rejoin_point(monkeypatch, stop):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    occupied = (abs(replay.RIGHT) <= .1) & np.isclose(replay.FORWARD, 1.45)
    monkeypatch.setattr(replay, "observe", lambda *args: (~occupied, occupied))
    target_forward, target_right, tolerance = 1.90, .40, .05

    detour = replay._checked_translation(
        None, None, geometry, .33, 1.45, 1., 800, 600, velocity_limits=DECLARED_SPEEDS,
        target=(target_forward, target_right, stop, tolerance))

    assert detour is not None and detour.command is not None
    forward, right = detour.points[-1]
    assert stop <= np.hypot(target_forward - forward, target_right - right) <= stop + tolerance
    assert forward < 1.45 + geometry.rear + .25


def test_parking_ring_is_considered_even_beyond_the_obstacle_rejoin_depth():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .15)
    # The only opening near the object is on its left. The first box is
    # much farther back than the parking ring.
    start_box = (abs(replay.RIGHT) <= .10) & np.isclose(replay.FORWARD, .80)
    front_of_target = (replay.RIGHT >= -.15) & (replay.RIGHT <= .30) & (
        (replay.FORWARD >= 1.92) & (replay.FORWARD <= 2.36))
    occupied = start_box | front_of_target
    target = (2.60, 0., .60, .05)
    detour = replay._checked_translation(
        None, None, geometry, .20, .80, -1., 800, velocity_limits=None,
        target=target, projected_grid=(~occupied, occupied), body_half_width=.15,
        allow_unknown=True)

    assert detour is not None
    forward, right = detour.points[-1]
    assert right < -.30
    assert .55 <= np.hypot(2.60 - forward, right) <= .65


def test_detour_can_start_sideways_when_the_passing_lane_is_only_partly_reachable(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = (abs(replay.RIGHT) <= .10) & np.isclose(replay.FORWARD, .90)
    occupied = box | np.isclose(replay.FORWARD, 1.10)
    monkeypatch.setattr(replay, "observe", lambda *args: (~occupied, occupied))

    detour = replay._checked_translation(None, None, geometry, .33, .90, 1.,
                                         800, 600, velocity_limits=DECLARED_SPEEDS)

    assert detour is not None and detour.command[0] == 0. and detour.command[1] < 0.
    assert replay.transition_clear((~occupied, occupied), geometry, .33, 1.45,
                                   (detour.command,))


def test_left_and_right_plans_reuse_the_same_depth_projection(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    empty = np.zeros_like(replay.RIGHT, dtype=bool)
    projections = []

    def observed(*_args):
        projections.append(True)
        return empty, empty

    monkeypatch.setattr(replay, "observe", observed)
    cache = replay.PlanCache()
    depth = {"map": empty, "ground": empty, "frame_id": 1000}
    for side in (-1., 1.):
        cache.translation(depth, geometry, .33, 1.4, side, 800,
                          velocity_limits=DECLARED_SPEEDS)
    assert len(projections) == 1
    cache.translation(dict(depth, frame_id=1100), geometry, .33, 1.4, 1., 800,
                      velocity_limits=DECLARED_SPEEDS)
    assert len(projections) == 2


def test_scanned_free_space_supports_a_bend_before_returning_to_the_route(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = np.isclose(replay.RIGHT, 0) & np.isclose(replay.FORWARD, .90)
    wall = (replay.RIGHT >= .65) & np.isclose(replay.FORWARD, 1.50)
    occupied = box | wall
    unmeasured = np.zeros_like(occupied)
    monkeypatch.setattr(replay, "observe", lambda *args: (unmeasured, occupied))

    args = (None, None, geometry, .33, .90, 1., 500, 600)
    prefix = replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS)
    assert prefix is not None and prefix.points[-1][0] < 1.35
    assert replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS,
                                       observed_grid=(unmeasured, unmeasured)) is None
    command = replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS,
                                          observed_grid=(~occupied, occupied))
    assert command is not None and 0 < np.hypot(*command.command)
    assert abs(command.command[0]) <= .6 and abs(command.command[1]) <= .4


def test_unmeasured_scanned_cells_do_not_change_the_detour_command():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = (abs(replay.RIGHT) <= .05) & np.isclose(replay.FORWARD, .9)
    unknown = np.zeros_like(box)
    nearby = (replay.FORWARD <= .45) & (abs(replay.RIGHT) <= .5)
    args = (None, None, geometry, .33, .90, 1., 500, 600)
    narrow = replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS,
                                         observed_grid=(nearby, box))
    blind = replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS,
                                        observed_grid=(unknown, box))
    assert 0 < np.hypot(*narrow.command)
    assert blind.command == narrow.command and blind.points == narrow.points


def test_pose_aligned_scan_uses_only_obstacles_at_the_current_pose(monkeypatch):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .23)
    box = np.isclose(replay.RIGHT, 0) & np.isclose(replay.FORWARD, .90)
    original = box | (np.isclose(replay.RIGHT, 0) & np.isclose(replay.FORWARD, .20))
    monkeypatch.setattr(replay, "observe", lambda *args: (~original, original))
    args = (None, None, geometry, .33, .90, 1., 500, 600)
    assert replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS) is None
    detour = replay._checked_translation(*args, velocity_limits=DECLARED_SPEEDS,
                                         observed_grid=(np.zeros_like(box), box))
    assert detour is not None and detour.command is not None


@pytest.mark.parametrize("case,occupied_cells", [
    ("weak_speckle", 0),
    ("low_single", 0),
    ("low_pair", 0),
    ("low_strip", 0),
    ("thin_leg", 1),
    ("near_single_row", 0),
])
def test_depth_grid_requires_spatial_support_and_preserves_thin_legs(case, occupied_cells):
    horizontal = HorizontalIntrinsics(640, 420, 320)
    vertical = (480, 420, 240)
    geometry = replay.camera_square(horizontal, vertical, .20)
    geometry = replay.body_square(geometry, {"body_from_optical": geometry.base_from_optical})
    tangent = (np.arange(480) - 240) / 420
    frame = np.broadcast_to(.42 / np.maximum(tangent[:, None], .09), (480, 640)).copy()
    if case == "weak_speckle":
        frame[380, 319:322] = .90
    elif case == "low_single":
        frame[418:422, 317:324] = .90
    elif case == "low_pair":
        frame[418:422, 320:342] = .90
    elif case == "low_strip":
        frame[418:422, 267:374] = .90
    elif case == "thin_leg":
        frame[315:395, 319:321] = .90
    else:
        frame[415, 319:322] = .30
    ground = ground_mask(frame, horizontal, vertical)
    grid = replay.observe(frame, geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION, ground)
    free, occupied = grid
    assert np.count_nonzero(occupied) == occupied_cells
    _, fast = replay.observe(frame, geometry, replay.RIGHT, replay.FORWARD,
                            replay.RESOLUTION, ground, check_free_space=False)
    assert np.array_equal(fast, occupied)
    if occupied_cells == 0:
        patch_cell = replay.START[0] + (6 if case == "near_single_row" else 18), replay.START[1]
        assert not free[patch_cell] and not replay.confirmed_free(grid)[patch_cell]


def test_depth_without_floor_can_plan_around_a_visible_post():
    horizontal = HorizontalIntrinsics(640, 420, 320)
    geometry = replay.camera_square(horizontal, (480, 420, 240), .20)
    tangent = (np.arange(480) - 240) / 420
    depth = np.broadcast_to(.42 / np.maximum(tangent[:, None], .09), (480, 640)).copy()
    depth[240:375, 306:335] = 1.
    free, occupied = replay.observe(depth, geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION, None)
    post = (abs(replay.RIGHT) <= .05) & np.isclose(replay.FORWARD, 1.)
    assert occupied[post].any()
    assert not occupied[replay.FORWARD < .90].any()
    assert free[replay.START[0] + 18, replay.START[1]]
    assert not free[replay.FORWARD < 0.].any()
    destination = dict(map=depth, frame_id=1000, allow_unknown=True, body_half_width=.20)
    plan = replay.PlanCache().route(destination, geometry, .25, 1., 1., 500, 600)
    assert plan is not None
    assert max(right for _, right in plan.points) >= .30


def test_fresh_frames_without_floor_are_usable_for_active_scan():
    from plugins.navi.active_scan import ActiveScan

    horizontal = HorizontalIntrinsics(640, 420, 320)
    geometry = replay.camera_square(horizontal, (480, 420, 240), .20)
    frame = np.full((480, 640), np.nan)
    frame[200:345, 303:337] = 1.10
    look = ActiveScan()
    odom = dict(vx=0., vy=0., wz=0., received_ms=1000)
    assert look.update(dict(map=frame, frame_id=1000), odom, geometry, receipt_only=True) is None
    assert look.current_frame == 1000
    assert look.grid()[1].any()
    assert look.begin((1.,))
    assert look.update(dict(map=np.full_like(frame, np.nan), frame_id=1100),
                       dict(odom, received_ms=1100), geometry, receipt_only=True) is not None
    assert not look.current_frame


@pytest.mark.parametrize("case", ["floor_patch", "unknown_context", "low_edge", "tilted_edge", "thin_rod"])
def test_camera_projection_distinguishes_two_row_patches_from_upright_edges(case):
    horizontal = HorizontalIntrinsics(640, 480, 320)
    geometry = replay.camera_square(horizontal, (480, 480, 240), .275, at_front=True)
    tangent = (np.arange(480) - 240) / 480
    angle = .2 if case == "tilted_edge" else 0.
    sn, cs = np.sin(angle), np.cos(angle)
    coefficient = sn + cs * tangent
    floor = .42 / np.where(coefficient > .1, coefficient, np.nan)
    frame = np.broadcast_to(floor[:, None], (480, 640)).copy()
    ground = np.isfinite(frame)
    if case in ("floor_patch", "unknown_context"):
        rows, cols = slice(316, 318), slice(316, 325)
        if case == "unknown_context":
            frame[280:351, cols] = np.nan
            ground[280:351, cols] = False
        frame[rows, cols] = (.42 - .056) / tangent[rows, None]
    else:
        obstacle_height = .28 if case == "thin_rod" else .058
        depth = 2.30 / (cs - sn * tangent)
        height = .42 - coefficient * depth
        visible = np.flatnonzero((height > .004) & (height <= obstacle_height))
        rows, cols = slice(visible[0], visible[-1] + 1), slice(320, 321 if case == "thin_rod" else 322)
        frame[rows, cols] = depth[rows, None]
    ground[rows, cols] = False

    args = (frame, geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION, ground)
    free, occupied = replay.observe(*args)
    _, fast = replay.observe(*args, check_free_space=False)
    assert np.array_equal(fast, occupied)
    assert bool(occupied.any()) is (case in ("low_edge", "tilted_edge", "thin_rod"))
    if case == "floor_patch":
        assert not free[replay.START[0] + 46, replay.START[1]]


def test_rasterizer_preserves_classified_hits_and_unknown_voxels():
    horizontal = HorizontalIntrinsics(640, 480, 320)
    geometry = replay.camera_square(horizontal, (480, 480, 240), .275, at_front=True)
    depth = np.array([1., 1.05, 1.05, 1.1, 1.15])
    x = np.zeros_like(depth)
    hit = np.array([True, False, False, False, False])
    floor = np.array([False, True, False, True, False])
    args = geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION, x, x, depth, hit
    grid = replay._project_observed(*args, floor_samples=floor, check_free_space=True)
    fast = replay._project_observed(*args, floor_samples=floor, check_free_space=False)
    assert np.array_equal(grid[1], fast[1])
    assert grid[1].sum() == grid[0].sum() == 1
    assert grid.ambiguous.sum() == 2
    assert not fast[0].any()


def test_dwa_route_can_end_at_a_waypoint_with_limited_turning_space():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337), (480, 420, 243), .23)
    post = np.isclose(replay.FORWARD, .65) & (abs(replay.RIGHT) <= .05)
    # A straight slot centered at right=.55 admits the footprint at the
    # target ring, while obstructing a complete in-place rotation there.
    slot = (replay.FORWARD >= 1.35) & (abs(replay.RIGHT - .55) >= .30)
    hits = post | slot
    cache = replay.PlanCache()
    observation = dict(frame_id=1000, map=np.ones((5, 5)), projected_grid=(~hits, hits),
                       stop_target=(2.55, .55, .50, .05), body_half_width=.23, allow_unknown=True)
    legacy = cache.route(observation, geometry, .253, .65, 1., 500)
    finite = cache.route(dict(observation, finite_turn=True), geometry, .253, .65, 1., 500)
    assert finite is not None
    end = finite.points[-1]
    assert np.hypot(2.55 - end[0], .55 - end[1]) <= .55 + 1e-9
    assert legacy is None or legacy.points[-1] != end


@pytest.mark.parametrize("ranked", [True, False])
def test_clear_straight_goal_uses_its_grid_path_without_expanding_neighbors(monkeypatch, ranked):
    allowed = np.ones((20, 9), dtype=bool)
    goals = np.zeros_like(allowed)
    goals[14, 2:7] = True
    ranks = np.abs(np.arange(9) - 4) + np.zeros_like(allowed) if ranked else None
    monkeypatch.setattr(replay.heapq, "heappop", lambda _: pytest.fail("expanded a proven shortest path"))
    path = replay.shortest_path(allowed, (2, 4), (14, 4), target_cells=goals, target_cost=ranks,
                                cell_cost=np.zeros_like(allowed, dtype=float))
    assert path == [(r, 4) for r in range(2, 15)]


def test_depth_cutoff_preserves_the_visible_edge_of_a_platform():
    geometry = replay.camera_square(HorizontalIntrinsics(640, 480, 320), (480, 480, 240), .275)
    frame = np.broadcast_to(np.linspace(.95, 1.3, 640), (480, 640)).copy()
    grid = replay.observe(frame, geometry, replay.RIGHT, replay.FORWARD, replay.RESOLUTION,
                          None, check_free_space=False, max_hit_depth=1.01)
    assert grid[1].any()
    assert replay.FORWARD[grid[1]].max() <= 1.025


def test_depth_passage_transfers_the_same_bend_to_the_next_view():
    before = np.zeros(replay.SHAPE, dtype=bool)
    row, col = replay.START
    before[row+12:row+41, col-13] = True
    before[row+29, col-13:col+10] = True
    after = np.roll(before, (-2, 1), axis=(0, 1))
    route = ((0., 0.), (1., 0.), (1.5, .2), (1.5, 1.))
    registered = replay.register_passage_route(route, before, after, .14, .04)
    assert registered is not None
    np.testing.assert_allclose(registered, np.array(route) + (-.10, .05), atol=.051)


def test_depth_passage_does_not_invent_progress_between_parallel_walls():
    occupied = np.zeros(replay.SHAPE, dtype=bool)
    row, col = replay.START
    occupied[:, [col-10, col+10]] = True
    route = ((0., 0.), (1., 0.), (1.5, .2))
    assert replay.register_passage_route(route, occupied, occupied, .14, .04) is None


def test_camera_corner_falls_back_to_recent_depth_when_its_keyframe_ages_out():
    from plugins.navi.policy import CameraPassage, Config

    geometry = replay.Geometry(None, None, np.eye(4), .25, .25, None)
    route = replay.Detour(None, ((0., 0.), (1., 0.), (1.6, .8)), geometry, corridor_corner=True)
    occupied = np.zeros(replay.SHAPE, dtype=bool)
    row, col = replay.START
    occupied[row+12:row+41, col-13] = True
    occupied[row+29, col-13:col+10] = True
    previous = np.roll(occupied, -1, axis=0)
    passage = CameraPassage(route, previous, 1140, None, corridor_corner=True,
                            keyframe=(route, occupied, 1000))
    config = Config(max_feedback_gap_ms=300, max_depth_age_ms=300)

    assert passage.register(config, geometry, previous, 1140) is route
    following = passage.register(config, geometry, np.roll(previous, -1, axis=0), 1310,
                                 previous=(.3, 0., 0.))

    assert following is not None
    np.testing.assert_allclose(following.points, np.array(route.points) + (-.05, 0.), atol=.01)


def test_opening_connects_to_visible_corridor_without_turning_inside_jambs():
    geometry = replay.Geometry(None, None, np.eye(4), .25, .25, None)
    occupied = ((abs(replay.FORWARD - 1.) < .03) & (abs(replay.RIGHT) > .48))
    occupied |= replay.FORWARD > 2.35
    through = ((0., 0.), (.6, 0.), (1., 0.), (1.40, 0.))
    opening = replay.Detour(None, through, geometry)
    joined = replay.extend_passage(opening, (~occupied, occupied), .31, (1.85, 1.38), .34)
    assert joined.points[:len(through)] == through
    assert joined.points[-1][1] > .8
    assert all(f >= through[-1][0] - 1e-8 for f, _ in joined.points[len(through):])


@pytest.mark.parametrize("side", [-1., 1.])
def test_bypass_centres_between_the_box_and_a_measured_opposite_wall(side):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315, 337),
                                    (480, 420, 243), .20, half_length=.23, at_front=True)
    beside = (replay.FORWARD >= .8) & (replay.FORWARD <= 1.6)
    occupied = beside & ((abs(replay.RIGHT) <= .11) | np.isclose(replay.RIGHT, side * .85))
    route = replay._checked_translation(
        None, None, geometry, .22, .8, side, 500, velocity_limits=None,
        target=(2.6, 0., .60, .05), projected_grid=(~occupied, occupied),
        body_half_width=.20, allow_unknown=True, finite_turn=True)

    middle = [side * r for f, r in route.points if .95 <= f <= 1.25]
    assert middle and min(middle) >= .425 and max(middle) <= .525


def test_opening_handoff_tracker_keeps_positive_drive():
    from plugins.navi import policy

    geometry = replay.Geometry(None, None, np.eye(4), .25, .25, None)
    config = policy.Config(half_width_m=.2, stop_distance_m=.34)
    route = replay.Detour(None, ((-.1, 0.), (.5, 0.), (.9, .20), (1., .55)), geometry)
    motion = (0., 0., 0.)
    command = policy.camera_route_command(route, config, (2., .65), .30, motion, motion, .08,
                                          occupied=(), require_turn=False)
    assert command is not None and command[0] > 0.


def test_corner_needs_two_distinct_travel_directions():
    assert replay.has_corridor_corner(((0., 0.), (.4, 0.), (.72, .08), (.85, .40), (.85, .85)), .30)
    assert not replay.has_corridor_corner(((0., 0.), (.4, 0.), (.55, .15), (.9, .10)), .30)
    assert not replay.has_corridor_corner(((0., 0.), (.5, 0.), (.5, .15)), .30)


def test_corner_with_no_target_still_bounds_the_complete_stop_to_the_route():
    from plugins.navi import policy

    geometry = replay.Geometry(None, None, np.eye(4), .25, .25, None)
    config = policy.Config(half_width_m=.20)
    args = geometry, config, (.2, 0., 0.), (.2, 0., 0.), (.2, 0., 0.), .1
    assert policy.camera_arc_clear(*args, occupied=(), route_room=.8)
    assert not policy.camera_arc_clear(*args, occupied=(), route_room=.04)


def test_corridor_corner_previews_the_observed_exit_around_a_wall():
    geometry = replay.Geometry(None, None, np.eye(4), .25, .25, None)
    side_wall = (abs(replay.RIGHT + .60) <= .026) & (replay.FORWARD > -.40)
    end_wall = (abs(replay.FORWARD - 1.35) <= .026) & (replay.RIGHT > -.65)
    occupied = side_wall | end_wall
    route = replay.corridor_corner_route((~occupied, occupied), geometry, .30, (.80, 1.02))
    assert route is not None and replay.has_corridor_corner(route.points, .30)
    assert route.points[-1][1] > .6
    assert all(a[0] <= b[0] for a, b in zip(route.points, route.points[1:]))
    assert replay.corridor_corner_route((~side_wall, side_wall), geometry, .30, (.80, 1.02)) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_corner_prefers_standoff_when_an_earlier_exit_is_clear(side):
    geometry = replay.camera_square(HorizontalIntrinsics(640, 315., 337.), (480, 420., 243.),
                                    .20, half_length=.23, at_front=True)
    side_wall = (abs(replay.RIGHT + side * .55) < .026) & (replay.FORWARD > 0.)
    box = (abs(replay.FORWARD - 1.70) < .026) & (abs(replay.RIGHT) <= .25)
    occupied = side_wall | box
    width = .22

    def route_for(grid):
        return replay.corridor_corner_route((~grid, grid), geometry, width, (3., side * .3))

    route = route_for(occupied)
    assert route is not None
    # Measure the same turning footprint used by the corner preview.
    radius = abs(route.points[-1][1]) - width
    entry = route.points[-1][0] - radius
    poses = [(f - geometry.half_length, r, side * np.arctan2(
        np.clip((f - entry) / radius, 0., 1.), np.clip(1. - abs(r) / radius, 0., 1.)))
             for f, r in route.points]
    gap, hit = replay.rectangle_clearance(poses, replay.occupied_squares(occupied),
                                          .23, .23, width, padding=replay.RESOLUTION / 2)
    assert hit is None and gap >= width / 2

    # A post in the earlier arc leaves the original, later turn usable.
    exit_strip = abs(replay.RIGHT - side * .65) < .035
    post = exit_strip & (abs(replay.FORWARD - .98) < .035)
    later = route_for(occupied | post)
    assert later is not None and later.points[-1][0] > route.points[-1][0]

    blocked = exit_strip & (abs(replay.FORWARD - 1.) < .4)
    assert route_for(occupied | blocked) is None


def test_timeline_preserves_exposure_and_recorded_receipt_through_reordered_delivery(tmp_path, monkeypatch):
    import json
    import zlib
    from test_navi_timing import card_and_clock
    from tools import replay_local_path as timeline

    card, clock = card_and_clock(monkeypatch)
    a, b = 1000000001, 1100000002
    for index, (stamp, mm) in enumerate(((a, 3100), (b, 800))):
        name = f"{index}.z"
        (tmp_path / name).write_bytes(zlib.compress(np.full((480, 640), mm, dtype="<u2").tobytes()))
        row = dict(received_ns=stamp + 1000000, data=dict(file=name, source_stamp_ns=stamp, source_frame_id="front_optical"))
        with (tmp_path / "depth.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
    objects = dict(timestamp=1.11, source_stamp_ns=a, source_frame_id="front_optical", objects=[])
    (tmp_path / "objects.jsonl").write_text(json.dumps(dict(received_ns=1110000000, data=objects)))
    capture = timeline.read_sources(tmp_path)
    schedule = [
        dict(at_ns=1111000000, stream="depth", row=1),
        dict(at_ns=1112000000, stream="objects", row=0),
        dict(at_ns=1113000000, stream="depth", row=0),
        dict(at_ns=1114000000, stream="objects", row=0)]
    applied = timeline.replay_schedule(capture, schedule, card=card, set_clock=lambda ns: clock.__setitem__(0, ns // 1000000))
    scene = card._observation_snapshot(with_capture_timing=True)[1]
    assert scene["source_stamp_ns"] == b and scene["target_observation"].depth["source_stamp_ns"] == a
    assert scene["map"][240, 320] == pytest.approx(.8)
    assert scene["target_observation"].depth["map"][240, 320] == pytest.approx(3.1)
    assert applied[-1]["received_ns"] == 1110000000 and applied[-1]["at_ns"] == 1114000000
    assert applied[-1]["sha256"] == applied[1]["sha256"]
    assert len({r["sha256"] for r in applied}) == 3


def test_successful_write_gaps_ignore_proposals_and_respect_sequence_coverage():
    from tools import replay_local_path as timeline

    def packet(seq, ms, speed):
        return dict(session="s", seq=seq, epoch=1, action_id="go", values=[speed, 0, 0, 0, 0, 0],
                    write_ms=ms, write_monotonic_s=100 + ms / 1000, stamp_ms=ms-5, ttl_ms=55,
                    obs_stamp_ms=ms-15, reason=None if speed else "operator_stop")
    records = [packet(seq, ms, speed) for seq, ms, speed in
               [(2, 1000, .1), (3, 1080, .1), (5, 1195, .1), (6, 1200, 0), (7, 1201, 0), (8, 1260, .2)]]
    summary = timeline.wire_metrics(records, complete=True, watchdog_ms=100)
    assert summary["moving_gap_ms"]["count"] == 2
    assert summary["moving_gap_ms"]["max"] == pytest.approx(115)
    assert summary["moving_gap_ms"]["p50"] == pytest.approx(97.5)
    assert summary["stop_episodes"] == 1 and summary["zero_writes"] == 2
    assert summary["restart_delay_ms"]["max"] == pytest.approx(60)
    assert summary["watchdog_overruns"] == 1
    assert summary["packet_admission_remaining_ms"]["p50"] == 50
    incomplete = timeline.wire_metrics(records, complete=False)
    assert incomplete["moving_gap_ms"]["count"] == 1
    assert incomplete["sequence_holes"] == 1 and incomplete["failed_sends"] is None
    assert timeline.wire_metrics([])["moving_gap_ms"]["max"] is None


def _recorded_navigation(tmp_path, *, odom_hz=10, end_ms=1400, obstacle_ms=1300):
    import json
    import zlib
    from test_navi_card import _descriptor

    binding = dict(objects="/front/jpeg/objects", depth_map="/front/jpeg/visual_depth", odom="/driver/odom")
    vendor = dict(frame_id="front_optical", timestamp_semantics="source_capture_mapped",
                  clock_reference=dict(clock_id="host_realtime", timestamp_basis="host_realtime", domain_id="fixture"))
    declarations = {binding[role]: dict(id="front", schema="motus.camera/1", distortion_model="pinhole", width=640, height=480,
                    K=[420., 0, 320., 0, 420., 240., 0, 0, 1], vendor=vendor, half_fov_rad=.65,
                    topic=binding[role], pipeline=["camera", stage]) for role, stage in
                    (("objects", "perception/vop"), ("depth_map", "perception/visual_depth"))}
    setup = dict(config=dict(use_obstacle_history=True), binding=binding, navigate_to=dict(target="chair"),
                 start=dict(camera_info=declarations, control_interface=_descriptor(
                     footprint=dict(half_width=.20, half_length=.30),
                     rate=dict(max_hz=20, expected_hz=10, watchdog_ms=500)),
                     odom_interface=dict(schema="motus.odom/1", topic=binding["odom"], rate_hz=10,
                                         timing=dict(stamp_source="robot"))))
    schedule = []
    setup["start"]["odom_interface"]["rate_hz"] = odom_hz
    for i, stamp in enumerate(range(700, end_ms + 1, 100)):
        ns = stamp * 10**6
        im = np.full((480, 640), 5000, dtype="<u2")
        im[220:370, 302:338] = 100 if stamp >= obstacle_ms else 2000
        name = f"view{i}.z"
        (tmp_path / name).write_bytes(zlib.compress(im.tobytes()))
        sensor = dict(odom=dict(schema="motus.odom/1", stamp_ms=stamp, frame="body",
                                twist=[.1, 0., None, None, None, 0.]),
                      depth=dict(file=name, source_stamp_ns=ns, source_frame_id="front_optical"),
                      objects=dict(timestamp=stamp/1000, source_stamp_ns=ns, source_frame_id="front_optical",
                                   objects=[dict(name="chair", confidence=.99, position=[0., -.6], bbox=[280, 22, 360, 120])]))
        for stream, data in sensor.items():
            with (tmp_path / f"{stream}.jsonl").open("a") as out:
                print(json.dumps(dict(received_ns=ns+1000000, data=data)), file=out)
            schedule.append(dict(at_ns=ns+2000000, stream=stream, row=i))
        schedule.extend([dict(at_ns=ns+3000000, stream="control"), dict(at_ns=ns+5000000, stream="publisher")])
    if odom_hz != 10:
        schedule = [event for event in schedule if event["stream"] != "odom"]
        with (tmp_path / "odom.jsonl").open("w") as out:
            for i, stamp in enumerate(range(700, end_ms + 1, 1000 // odom_hz)):
                ns = stamp * 10**6
                data = dict(sensor["odom"], stamp_ms=stamp)
                print(json.dumps(dict(received_ns=ns + 10**6, data=data)), file=out)
                schedule.append(dict(at_ns=ns + 2 * 10**6, stream="odom", row=i))
        schedule.sort(key=lambda event: (event["at_ns"], event["stream"] != "odom"))
    return setup, schedule


@pytest.mark.parametrize("hz", [10, 50])
def test_speed_frequency_preserves_unobstructed_wire_progress(tmp_path, hz):
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path, odom_hz=hz, end_ms=2500, obstacle_ms=2600)
    run = timeline.simulate(timeline.read_sources(tmp_path), schedule, setup)
    moving = [event["write_ms"] for event in run["writes"] if any(event["values"])]
    assert moving and moving[-1] >= 2400
    assert max(b - a for a, b in zip(moving, moving[1:])) < 500


def test_offline_timeline_cli_joins_actual_wire_and_guard_at_registered_owner(tmp_path):
    import json
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    (tmp_path / "schedule.json").write_text(json.dumps(schedule))
    (tmp_path / "config.json").write_text(json.dumps(setup))
    output = tmp_path / "timeline.json"
    timeline.timeline_main([str(tmp_path), "--schedule", str(tmp_path / "schedule.json"),
                            "--run-config", str(tmp_path / "config.json"), "--report", str(output)])
    report = json.loads(output.read_text())
    run = report["simulation"]
    moving = [row for row in run["writes"] if any(row["values"])]
    assert len(moving) >= 2
    assert run["metrics"]["moving_gap_ms"]["count"] >= 1
    assert run["metrics"]["zero_writes"] >= 1
    assert run["metrics"]["absolute_pair_skew_ms"]["max"] == 0.
    assert run["metrics"]["depth_source_to_bound_callback_entry_ms"]["p50"] == 2.
    assert run["metrics"]["depth_source_to_projection_completion_ms"]["count"] == 0
    assert run["metrics"]["depth_host_duration_ms"]["count"] == 8
    assert run["metrics"]["depth_host_duration_ms"]["max"] > 0
    assert all(row["updated_current_depth_projection"] for row in run["callbacks"] if row["stream"] == "depth")
    assert run["metrics"]["control_virtual_interval_ms"]["p50"] == 100.
    assert all(row["guard"]["trace_command"] == [row["values"][i] for i in (0, 1, 5)] for row in moving)
    assert all(row["guard"]["stopped"] and row["guard"]["remaining_ms"] > 0 for row in moving)
    assert all(row["guard"]["measured_points_covered"] is None for row in moving)
    assert any(not any(row["values"]) and row["write_ms"] >= 1300 for row in run["writes"])
    assert report["recorded_write_metrics"] is None


@pytest.mark.parametrize("height_cm", [0, 3, 5, 8, 12, 19, 21])
def test_startup_height_override_and_longitudinal_stop_have_distinct_effects(height_cm, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import zlib
    import yaml
    from plugins.navi import plugin, policy
    from test_navi_depth import _floor_scene

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())["plugins"]["navi"]
    optics = HorizontalIntrinsics(640, 315., 337.)
    vertical = (480, 420., 243.2)
    geometry = replay.camera_square(optics, vertical, .275)
    frame = _floor_scene()
    patch = np.s_[388:402, 318:350]
    frame[patch] *= (.42-height_cm/100)/.42
    frame[425:, :160] = 0  # explicit unmeasured area
    raw = zlib.compress(np.rint(frame*1000).astype("<u2").tobytes())
    header = SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=123), frame_id="fixture")
    monkeypatch.setattr(plugin.time, "time", lambda: 1.005)
    results = []
    for settings in (cfg, dict(cfg, min_obstacle_height_m=.20), dict(cfg, obstacle_stop_m=.20)):
        card = plugin.NaviPlugin(settings, executor=None)
        card._config.local_geometry = geometry
        card._config.depth_intrinsics = optics
        card._depth_vertical = vertical
        card._on_depth_map(SimpleNamespace(header=header, data=raw))
        data = card._observation_snapshot(with_capture_timing=True)[1]
        surface = data["surface_evidence"]
        grid = replay.project_observation(data, geometry)
        z = data["map"][patch]
        c = np.indices(z.shape)[1] + 318
        cells = (np.rint(z/replay.RESOLUTION).astype(int)+replay.START[0],
                 np.rint((c-optics.cx)/optics.fx*z/replay.RESOLUTION).astype(int)+replay.START[1])
        assert surface.unknown[425:, :160].all() and surface.ground[427:, 395:].all()
        if height_cm:
            assert grid[1][cells].any() and grid.rememberable[cells].any() and not grid[0][cells].any()
            assert float(z.min())-.002 <= policy._clearance(data, card._config)[0] <= float(z.max())+.002
        else:
            assert not grid[1].any() and grid[0][cells].all()
        assert card._config.obstacle_stop_m == settings["obstacle_stop_m"]
        results.append((surface.ground, surface.obstacle, surface.unknown, grid[0], grid[1], grid.rememberable))
    for first, second, third in zip(*results):
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, third)


def test_timeline_uses_independent_control_clock_over_delayed_and_repeated_rows(tmp_path):
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    inputs = timeline.read_sources(tmp_path)
    delayed = []
    for event in schedule:
        change = dict(event)
        if event["stream"] == "objects":
            change["at_ns"] += 34_000_000
        elif event["stream"] == "depth" and event["row"] == 2:
            change["at_ns"] += 110_000_000
        delayed.append(change)
    duplicate = dict(delayed[2], at_ns=schedule[-1]["at_ns"] + 50_000_000)
    delayed.append(duplicate)
    delayed.sort(key=lambda event: event["at_ns"])
    first = timeline.simulate(inputs, schedule, setup)
    second = timeline.simulate(inputs, delayed, setup)
    def source_set(run):
        return {(r["stream"], r["row"], r["sha256"], r["received_ns"], r["source_stamp_ns"])
                for r in run["deliveries"] if "row" in r}
    assert source_set(first) == source_set(second)
    assert first["metrics"]["publisher_virtual_interval_ms"] == second["metrics"]["publisher_virtual_interval_ms"]
    assert first["metrics"]["successful_writes"] and second["metrics"]["successful_writes"]
    assert second["deliveries"][-1]["sha256"] == first["deliveries"][2]["sha256"]
    assert second["deliveries"][-1]["received_ns"] == first["deliveries"][2]["received_ns"]
    assert all(row["guard"]["remaining_ms"] > 0 for row in second["writes"] if row.get("guard"))


def test_timeline_measurements_match_original_packet_and_directional_outline(tmp_path):
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    run = timeline.simulate(timeline.read_sources(tmp_path), schedule, setup)
    row = next(w for w in run["writes"] if w["guard"])
    proof = row["guard"]
    elapsed = proof["trace"]["times"][-1]
    poses = proof["trace"]["camera_poses"] if proof["footprint"]["mode"] == "camera_approx" else proof["trace"]["body_poses"]
    f, r, _ = poses[-1]
    base = dict(kind="outline", condition="synthetic", session=row["session"], seq=row["seq"], elapsed_s=elapsed)
    measurements = [dict(base, points=[(f, r)], clearance_m=.24), dict(base, points=[(f, r+5.)]),
                    dict(base, elapsed_s=elapsed+2, points=[(f, r)]), dict(base, seq=0, points=[(f, r)])]
    actual = timeline.measurement_report(run["writes"], measurements, [row])["conditions"]["synthetic"]
    assert actual["outline_envelope"] == {"positive": 1, "observed": 2, "rate": .5}
    assert actual["minimum_observed_clearance_m"] == .24
    assert actual["stopping_distance_m"]["count"] == 0 and actual["detection"]["rate"] is None
    assert timeline.measurement_report([], [])["observation_count"] == 0


def test_unbound_and_differently_routed_inputs_remain_undelivered(tmp_path):
    import json
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    del setup["binding"]["odom"]
    schedule = schedule[:10]
    (tmp_path / "body_mount.jsonl").write_text(json.dumps(dict(received_ns=701000000, data={"stamp_ns": 700000000})))
    schedule.insert(0, dict(stream="body_mount", row=0, at_ns=schedule[0]["at_ns"]))
    objects = tmp_path / "objects.jsonl"
    rows = objects.read_text().splitlines()
    rows[1] = json.dumps(dict(json.loads(rows[1]), topic="/rear/jpeg/objects"))
    objects.write_text("\n".join(rows))
    run = timeline.simulate(timeline.read_sources(tmp_path), schedule, setup)
    skipped = [row for row in run["deliveries"] if row.get("delivered") is False]
    assert [(r["stream"], r["delivery_reason"]) for r in skipped] == [
        ("body_mount", "unbound_role"), ("odom", "unbound_role"),
        ("odom", "unbound_role"), ("objects", "topic_mismatch")]
    assert all(r["received_ns"] and r["sha256"] for r in skipped)
    assert all(r["stream"] not in ("odom", "body_mount") for r in run["callbacks"])
    omitted = [event for event, attempted in zip(schedule, run["deliveries"]) if attempted.get("delivered") is not False]
    baseline = timeline.simulate(timeline.read_sources(tmp_path), omitted, setup)
    assert [w["values"] for w in run["writes"]] == [w["values"] for w in baseline["writes"]]
    assert all(w["guard"] is None or w["guard"]["feedback_ms"] is None for w in run["writes"])


def test_control_dispatches_pending_stop_without_repeating_decision(tmp_path, monkeypatch):
    from plugins.navi import plugin
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    from unittest.mock import patch
    tick = plugin.NaviPlugin._tick

    def request_stop_at_second_tick(card):
        if card._wire_moving:
            with patch.object(card._publisher, "publish", side_effect=RuntimeError("test sink unavailable")):
                card._cancel_scheduled_motion(stop=(803, "temporary hold", False))
            assert card._scheduled_command.stop_reason is not None
        return tick(card)
    monkeypatch.setattr(plugin.NaviPlugin, "_tick", request_stop_at_second_tick)
    run = timeline.simulate(timeline.read_sources(tmp_path), schedule[:10], setup)
    first, stop = [r for r in run["callbacks"] if r["stream"] == "control"]
    assert [d["at_ns"] for d in run["decisions"]] == [first["at_ns"]]
    assert "decision_id" not in stop and stop["write_seqs"] == [3]
    assert not any(run["writes"][1]["values"])


@pytest.fixture
def recorded_owner(tmp_path):
    from tools import replay_local_path as timeline
    setup, schedule = _recorded_navigation(tmp_path)
    run = timeline.simulate(timeline.read_sources(tmp_path), schedule[:5], setup)
    wire = run["writes"][0]
    trace = wire["guard"]["trace"]
    outline = dict(condition="test", kind="outline", session=wire["session"], seq=wire["seq"],
                   elapsed_s=trace["times"][-1], points=[trace["camera_poses"][-1][:2]], clearance_m=.17)
    return wire, outline


@pytest.mark.parametrize("corruption", [
    "unsupported_axis", "trace_command", "wire_conflict", "guard_conflict", "owner", "missing_owner",
    "packet_changed", "packet_expired", "guard_expired", "guard_future", "monotonic_expired",
    "range_expired", "unstopped", "terminal_velocity", "footprint", "truncated_trace",
])
def test_imported_outline_proof_excludes_invalid_evidence(recorded_owner, corruption):
    from copy import deepcopy
    from tools import replay_local_path as timeline

    wire, outline = recorded_owner
    sidecar = deepcopy(wire)
    guard = sidecar["guard"]
    wires, guards = [wire], [sidecar]
    if corruption == "unsupported_axis":
        wire["values"][2] = sidecar["values"][2] = .2
    elif corruption == "trace_command":
        guard["trace"]["command"] = (.8, 0, 0)
    elif corruption == "wire_conflict":
        wires.append(dict(wire, obs_stamp_ms=wire["obs_stamp_ms"]-1))
    elif corruption == "guard_conflict":
        other = deepcopy(sidecar)
        other["guard"]["footprint"]["rear"] += .1
        guards.append(other)
    elif corruption == "owner":
        guard["session"] = "other"
    elif corruption == "missing_owner":
        wire["session"] = sidecar["session"] = outline["session"] = None
    elif corruption == "packet_changed":
        sidecar["ttl_ms"] += 1
    elif corruption == "packet_expired":
        wire["ttl_ms"] = sidecar["ttl_ms"] = 0
    elif corruption == "guard_expired":
        guard["deadline_ms"] = wire["write_ms"]
    elif corruption == "guard_future":
        guard["checked_ms"] = wire["write_ms"] + 1
    elif corruption == "monotonic_expired":
        guard["admission_deadline_monotonic_s"] = wire["write_monotonic_s"]
    elif corruption == "range_expired":
        guard["prior_range_deadline_ms"] = wire["write_ms"]
    elif corruption == "unstopped":
        guard["trace"]["stopped"] = False
    elif corruption == "terminal_velocity":
        guard["trace"]["velocities"] = [(.1, 0, 0)] * len(guard["trace"]["times"])
    elif corruption == "footprint":
        guard["footprint"]["mode"] = "body"
    elif corruption == "truncated_trace":
        guard["trace"]["camera_poses"] = []
    result = timeline.measurement_report(wires, [outline], guards)["conditions"]["test"]
    assert result["outline_envelope"]["observed"] == 0
    assert result["outline_comparisons"][0]["covered"] is None
    assert result["outline_comparisons"][0]["reason"]
    assert result["outline_comparisons"][0]["observation"] == outline
    assert result["minimum_observed_clearance_m"] == .17


def test_imported_outline_after_packet_expiry_uses_original_braking_tail(recorded_owner):
    from tools import replay_local_path as timeline

    wire, outline = recorded_owner
    assert wire["guard"]["checked_ms"] + 1000 * outline["elapsed_s"] > wire["stamp_ms"] + wire["ttl_ms"]
    result = timeline.measurement_report([wire], [outline], [wire])["conditions"]["test"]
    assert result["outline_envelope"]["observed"] == result["outline_envelope"]["positive"] == 1


def test_conflicting_wire_log_retains_raw_outline_without_a_coverage_verdict(tmp_path, recorded_owner):
    import json
    from tools import replay_local_path as timeline

    wire, outline = recorded_owner
    native = {k: v for k, v in wire.items() if k not in ("guard", "matched_selection")}
    log = tmp_path / "wire.log"
    log.write_text("".join(timeline.WIRE_PREFIX + json.dumps(r) + "\n" for r in
                           (native, dict(native, stamp_ms=native["stamp_ms"]-1))))
    annotations = tmp_path / "measurements.jsonl"
    annotations.write_text(json.dumps(outline))
    output = tmp_path / "report.json"
    timeline.timeline_main([str(tmp_path), "--report", str(output), "--wire-log", str(log),
                            "--measurements", str(annotations)])
    result = json.loads(output.read_text())
    assert result["recorded_write_metrics"] is None and "conflicting" in result["recorded_write_metrics_error"]
    comparison, = result["physical_measurements"]["conditions"]["test"]["outline_comparisons"]
    assert comparison["reason"] == "conflicting_owner_records" and comparison["covered"] is None
    assert comparison["observation"]["clearance_m"] == .17


def test_virtual_callback_entry_and_host_runtime_have_separate_endpoints(tmp_path, monkeypatch):
    from plugins.navi import plugin
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    host_ns = [0]
    callback = plugin.NaviPlugin._on_depth_map

    def timed_projection(card, message):
        result = callback(card, message)
        host_ns[0] += 17_000_000
        return result

    monkeypatch.setattr(timeline.time, "perf_counter_ns", lambda: host_ns[0])
    monkeypatch.setattr(plugin.NaviPlugin, "_on_depth_map", timed_projection)
    run = timeline.simulate(timeline.read_sources(tmp_path), schedule[:3], setup)
    depth, = [row for row in run["callbacks"] if row["stream"] == "depth"]
    assert depth["updated_current_depth_projection"] and depth["depth_source_to_bound_callback_entry_ms"] == 2
    assert depth["host_duration_ms"] == 17
    assert run["metrics"]["depth_source_to_projection_completion_ms"]["max"] is None


def test_unmatched_driver_row_has_no_derived_result():
    from tools import replay_local_path as timeline

    driver = dict(kind="driver", condition="road", session="unknown", seq=2, accepted=True)
    result = timeline.measurement_report([], [driver])
    assert result["observation_count"] == 1 and result["results_available"] is False
    assert result["conditions"]["road"]["driver_exclusions"] == [dict(observation=driver, reason="missing_write")]


def test_timeline_recorded_log_requires_success_and_retains_optional_lineage(tmp_path):
    import json
    from tools import replay_local_path as timeline

    row = dict(session="s", seq=11, values=[.3, 0, 0, 0, 0, 0], stamp_ms=1000, obs_stamp_ms=990,
               write_ms=1010, write_monotonic_s=9., ttl_ms=100, route_id=4,
               detour_lineage=["s", 2], logical_route_id=["s", 4], epoch=1, action_id="a")
    trace = tmp_path / "navi.log"
    trace.write_text('DEBUG navi dwa publication: {"event": "veto", "reason":"publish_error"}\n'
                     + "DEBUG " + timeline.WIRE_PREFIX + json.dumps(row) + "\n")
    output = tmp_path / "out.json"
    timeline.timeline_main([str(tmp_path), "--wire-log", str(trace), "--report", str(output)])
    report = json.loads(output.read_text())
    assert report["recorded_writes"] == [row]
    assert report["recorded_write_metrics"]["successful_writes"] == 1
    assert report["recorded_write_metrics"]["moving_gap_ms"]["count"] == 0
    assert report["recorded_write_metrics"]["failed_sends"] is None
    assert report["physical_measurements"] == dict(observation_count=0, conditions={}, results_available=False)


def test_written_route_lineage_across_a_held_zero_and_a_repair(monkeypatch, caplog):
    import json
    import logging
    from dataclasses import replace
    from test_navi_dwa_publish import selected_card, advance_snapshot
    from navi_acquisition import acquired_scene
    from plugins.navi import plugin
    from tools import replay_local_path as timeline

    caplog.set_level(logging.DEBUG, logger=plugin.log.name)
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=True, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    basis = card._state.route_commitment
    card._cancel_scheduled_motion(stop=(1000, "temporary hold", False))
    advance_snapshot(snapshot, clock, 1050, vx=0., record_speed=True)
    obj, dep, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(obj, timestamp=1.05), dep, odom, 1050)
    message = card.next_command()
    origin = card._staged_dwa_command[1]
    acceptance = replace(origin.acceptance, followed_route=False, repair_parent=basis.route_id, repair_side=basis.side)
    card._staged_dwa_command = message["seq"], replace(origin, acceptance=acceptance)
    card._stage_command(message, card._output_epoch)
    written = [json.loads(r.getMessage().removeprefix(timeline.WIRE_PREFIX)) for r in caplog.records
               if r.getMessage().startswith(timeline.WIRE_PREFIX)]
    first, zero, repaired = written
    assert [w["values"] for w in written] == [p["values"] for p in packets]
    assert not any(zero["values"]) and any(repaired["values"])
    assert first["detour_lineage"] == zero["detour_lineage"] == repaired["detour_lineage"]
    assert first["logical_route_id"] == zero["logical_route_id"] == [first["session"], first["seq"]]
    assert repaired["logical_route_id"] == [repaired["session"], repaired["seq"]]
    assert zero["route_id"] == first["route_id"] != repaired["route_id"]
    assert timeline.written_guard(card, first) is None
    assert timeline.written_guard(card, repaired)["detour_side"] == basis.side


def test_stationary_cli_keeps_report_and_npz_coordinates(tmp_path, monkeypatch):
    import json
    import sys
    import zlib
    from tools import replay_local_path as timeline

    capture = tmp_path / "capture"
    capture.mkdir()
    intrinsics = dict(schema="motus.camera/1", distortion_model="pinhole", width=640, height=480,
                      K=[420., 0, 320., 0, 420., 240., 0, 0, 1],
                      vendor=dict(camera_optical_from_cloud=[[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]))
    cards = [dict(tool="camera_front_depth", data=dict(camera_info=[intrinsics])),
             dict(tool="loco_servo", data=dict(control_interface=dict(footprint=dict(half_width=.2))))]
    (tmp_path / "cards-before.jsonl").write_text("".join(json.dumps(c)+"\n" for c in cards))
    frame = np.full((480, 640), 2500, dtype="<u2")
    (capture / "depth.z").write_bytes(zlib.compress(frame.tobytes()))
    for name, n, payload in (("depth", 3, dict(file="depth.z")),
                             ("odom", 10, dict(twist=[0]*6, vendor=dict(stamp_source="robot")))):
        (capture / f"{name}.jsonl").write_text("".join(json.dumps(dict(
            received_ns=10**9+i, first_after_subscription=False, data=payload))+"\n" for i in range(n)))
    output = tmp_path / "stationary.json"
    monkeypatch.setattr(sys, "argv", ["replay_local_path.py", str(capture), "--end-ns", str(10**9+10),
                                      "--box-roi", "300", "100", "340", "140", "--report", str(output)])
    timeline.main()
    report = json.loads(output.read_text())
    assert report["depth_frames"] == 3 and report["odom_samples"] == 10
    assert report["odom_stamp_sources"] == ["robot"] and report["standing_length_estimate_m"] == .6
    assert report["box_visible_face_optical_m"] == pytest.approx(2.5)
    with np.load(output.with_suffix(".npz")) as grid:
        assert set(grid.files) == {"grid", "right", "forward", "start", "via", "goal", "path", "geometry_only"}
        assert grid["grid"].shape == (len(grid["forward"]), len(grid["right"]))
        assert grid["right"][grid["start"][1]] == grid["forward"][grid["start"][0]] == 0.


def test_recorded_watchdog_boundary_and_action_change_are_explicit():
    from tools import replay_local_path as timeline

    base = dict(session="s", seq=1, epoch=2, action_id="a", values=[.1, 0, 0, 0, 0, 0],
                write_monotonic_s=8., stamp_ms=1000, write_ms=1001, obs_stamp_ms=995, ttl_ms=30)
    rows = [base, dict(base, seq=2, action_id="b", write_monotonic_s=8.4)]
    report = timeline.wire_metrics(rows, complete=True, watchdog_ms=100, observed_until={"s": 8.5})
    assert report["moving_gap_ms"]["count"] == 0
    assert report["watchdog_limit_reached"] == 1 and report["watchdog_overruns"] == 0
    assert report["observed_tail_ms"]["s"] == pytest.approx(100)
    partial = timeline.wire_metrics(rows, observed_until={"s": 8.5}, watchdog_ms=100)
    assert partial["observed_tail_ms"]["s"] is None


@pytest.mark.parametrize("change", ["equivalent", "closer-obstacle", "candidate-only", "person-front",
                                    "revoke-original", "revoke-successor", "wall-cutoff", "monotonic-cutoff"])
def test_registered_exposures_during_serialization_reach_the_actual_sink(tmp_path, monkeypatch, change):
    import json
    import math
    import zlib
    from types import SimpleNamespace
    from unittest.mock import patch
    from plugins.navi import motion, plugin
    from tools import replay_local_path as timeline

    setup, schedule = _recorded_navigation(tmp_path)
    sources = timeline.read_sources(tmp_path)
    cutoff = 1_270_000_000 if change in ("equivalent", "closer-obstacle") else 806_000_000
    schedule = [event for event in schedule if event["at_ns"] < cutoff]
    if change in ("revoke-original", "revoke-successor", "wall-cutoff", "monotonic-cutoff"):
        schedule = [event for event in schedule if event["at_ns"] != 805_000_000]
    faults = change.startswith("revoke-") or change.endswith("-cutoff")
    physical_check = plugin.NaviPlugin._pair_at_write if faults else None
    evaluate = motion.evaluate_motion
    publish = plugin.NaviPlugin._publish_checked_command
    dumps = json.dumps
    def simulate(during):
        injected, late_traces, safe_windows, owners, faults_applied = [], [], [], [], []
        def finish(card, physical, authority, original, latest, values, now_ms, prediction):
            proof, reason = physical_check(card, physical, authority, original, latest, values, now_ms, prediction)
            assert proof is not None and reason is None
            faults_applied.append(now_ms)
            if change.startswith("revoke-"):
                token = original.revision if change == "revoke-original" else latest[1]["target_observation"].revision
                card._superseded_pair_revisions.add(token)
            if change in ("wall-cutoff", "monotonic-cutoff"):
                at = physical.motion_guard.deadline_ms / 1000 if change == "wall-cutoff" else physical.sweep_evidence.deadline_at
                assert math.isfinite(at)
                scoped.setattr(plugin.time, "time" if change == "wall-cutoff" else "monotonic", lambda: at)
            return proof, reason
        def publish_with_update(card, message, *args, **kwargs):
            ms = (card._depth_source_ns or 0) // 10**6
            eligible = any(message["values"]) and 800 <= ms <= 1200 and ms % 100 == 0 and ms not in injected
            def acquire():
                injected.append(ms)
                index = (ms-700)//100
                ns = (ms+1)*10**6
                sec, nanosec = divmod(ns, 10**9)
                old = card._usable_target_pair()
                generation = card._pair_generation
                feedback = json.loads(sources["odom", index].raw)["data"]
                objects = json.loads(sources["objects", index].raw)["data"]
                feedback["stamp_ms"] = ms+1
                objects.update(timestamp=ns/1e9, source_stamp_ns=ns)
                header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec), frame_id="front_optical")
                data = sources["depth", 6 if change == "closer-obstacle" else index].image
                if change in ("candidate-only", "person-front"):
                    image = np.frombuffer(zlib.decompress(data), dtype="<u2").reshape(480, 640).copy()
                    if change == "candidate-only":
                        image[220:370, 302:338] = 950
                    else:
                        image[65:145, 370:415] = 730
                        objects["objects"].append(dict(name="person", confidence=.99, position=[.23, -.56],
                                                       bbox=[370, 65, 415, 145]))
                    data = zlib.compress(image.tobytes())
                card._on_string("odom", SimpleNamespace(data=dumps(feedback)))
                card._on_depth_map(SimpleNamespace(header=header, data=data))
                card._on_string("objects", SimpleNamespace(data=dumps(objects)))
                new = card._usable_target_pair()
                assert new.capture_ms == ms+1 and old.capture_ms == ms
                assert generation == card._pair_generation and old.revision not in card._superseded_pair_revisions
            def encode(payload, *a, **kw):
                encoded = dumps(payload, *a, **kw)
                if (ms not in injected and isinstance(payload, dict)
                        and payload.get("schema") == "motus.control/1" and any(payload["values"])):
                    acquire()
                return encoded
            if eligible and during:
                evaluations = []
                incumbent = card._wire_forward_check.motion_guard.trace if card._wire_forward_check else None
                def counted(trace, **options):
                    result = evaluate(trace, **options)
                    evaluations.append(trace)
                    if ms in injected:
                        late_traces.append((trace is incumbent, result.reason))
                    return result
                window = owners[-1] if owners else None
                until = (window.expires_ms, window.expires_at) if window is not None else None
                with patch.object(json, "dumps", encode), patch.object(motion, "evaluate_motion", counted):
                    result = publish(card, message, *args, **kwargs)
                assert len(evaluations) <= 2
                if change == "candidate-only":
                    safe_windows.append((card._scheduled_command is window, (window.expires_ms, window.expires_at) == until))
                return result
            result = publish(card, message, *args, **kwargs)
            if eligible:
                acquire()
            if card._wire_moving:
                owners.append(card._scheduled_command)
            return result
        with monkeypatch.context() as scoped:
            scoped.setattr(plugin.NaviPlugin, "_publish_checked_command", publish_with_update)
            if faults:
                scoped.setattr(plugin.NaviPlugin, "_pair_at_write", finish)
            result = timeline.simulate(sources, schedule, setup)
        assert injected == (list(range(800, 1201, 100)) if cutoff > 1_000_000_000 else [800])
        if faults:
            assert faults_applied == [803]
        if change == "candidate-only":
            assert late_traces == [(True, None)] and safe_windows == [(True, True)]
        return result["writes"]

    if change == "candidate-only" or change.startswith("revoke-") or change.endswith("-cutoff"):
        writes = simulate(True)
        assert [(w["write_ms"], w["values"][0]) for w in writes] == [(703, .35)]
    elif change == "person-front":
        writes = simulate(True)
        assert [(w["write_ms"], w["values"][0], w["reason"]) for w in writes] == [
            (703, .35, None), (803, 0., "target_standoff")]
    elif change == "closer-obstacle":
        writes = simulate(True)
        assert [row["write_ms"] for row in writes if any(row["values"])] == [703]
        assert any(not any(row["values"]) for row in writes)
    else:
        ordered, concurrent = simulate(False), simulate(True)
        assert [row["write_ms"] for row in ordered] == list(range(703, 1204, 100))
        assert all(any(row["values"]) and row["guard"]["stopped"] for row in ordered)
        fields = ("values", "seq", "stamp_ms", "obs_stamp_ms", "ttl_ms", "write_ms", "route_id")
        assert [[r[k] for k in fields] for r in concurrent] == [[r[k] for k in fields] for r in ordered]
        assert all(row["guard"]["stopped"] and row["guard"]["remaining_ms"] > 0 for row in concurrent)

@pytest.mark.parametrize(("phase", "delta_ns", "scene"), [
    ("complete", 1_000_000, "candidate-only"), ("pending", 1_000_000, "candidate-only"),
    ("complete", 500_000, "candidate-only"), ("complete", 500_000, "clear"),
    ("pending", 1_000_000, "clear"), ("complete", 500_000, "blocked"),
    ("pending", 1_000_000, "blocked"), ("pending", 1_000_000, "person"),
    ("pending", 1_000_000, "retired"), ("pending", 1_000_000, "generation"),
    ("pending", 1_000_000, "wall-expired"), ("pending", 1_000_000, "mono-expired"),
    ("pending", 1_000_000, "second-retired"), ("pending", 1_000_000, "second-rebind"),
    ("pending", 1_000_000, "second-wall"), ("pending", 1_000_000, "second-monotonic"),
    ("pending", 1_000_000, "late-clear"), ("pending", 1_000_000, "later-source"), ("pending", 1_000_000, "short-candidate"),
])
def test_incomplete_or_same_millisecond_handoff_keeps_wire_ownership(tmp_path, monkeypatch, phase, delta_ns, scene):
    import json
    import zlib
    from types import SimpleNamespace
    from unittest.mock import patch
    from plugins.navi import motion, plugin
    from tools import replay_local_path as timeline

    invalid = scene in ("retired", "generation", "wall-expired", "mono-expired")
    late = scene in ("late-clear", "later-source", "short-candidate")
    setup, schedule = _recorded_navigation(tmp_path)
    sources = timeline.read_sources(tmp_path)
    schedule = [event for event in schedule if event["at_ns"] < (805_000_000 if invalid else 806_000_000)]
    if late:
        schedule.append(dict(at_ns=807_000_000, stream="publisher"))
    ns = 800_000_000 + delta_ns
    feedback = json.loads(sources["odom", 1].raw)["data"]
    feedback["stamp_ms"] = 801
    objects = json.loads(sources["objects", 1].raw)["data"]
    objects.update(source_stamp_ns=ns, timestamp=ns/1e9)
    pixels = np.frombuffer(zlib.decompress(sources["depth", 1].image), dtype="<u2").reshape(480, 640).copy()
    if scene in ("candidate-only", "blocked", "later-source", "short-candidate"):
        pixels[220:370, 302:338] = 950 if scene == "candidate-only" else 100
    elif scene == "person":
        pixels[65:145, 370:415] = 730
        objects["objects"].append(dict(name="person", confidence=.99, position=[.23, -.56], bbox=[370, 65, 415, 145]))
    image = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=ns),
                                                   frame_id="front_optical"), data=zlib.compress(pixels.tobytes()))
    dumps, publish, dispatch = json.dumps, plugin.NaviPlugin._publish_checked_command, plugin.NaviPlugin._dispatch_command
    evaluate = motion.evaluate_motion
    owners, traces, attempts, snapshots, faults, waiting = [], [], [], [], [], []

    def count_dispatch(card):
        first = len(traces)
        result = dispatch(card)
        attempts.append((int(plugin.time.time()*1000), len(traces)-first))
        if waiting and attempts[-1][0] == 805:
            card._on_depth_map(waiting.pop())
        return result

    def count_motion(trace, **kw):
        result = evaluate(trace, **kw)
        traces.append((int(plugin.time.time()*1000), trace, result.reason))
        return result

    def inject(card, message, *args, **kwargs):
        if owners and scene.startswith("second-") and any(message["values"]) and int(plugin.time.time()*1000) == 805:
            proof = card._wire_forward_check
            def at_write(payload, *pos, **kw):
                value = dumps(payload, *pos, **kw)
                if faults or not isinstance(payload, dict) or payload.get("schema") != "motus.control/1":
                    return value
                faults.append(scene)
                if scene == "second-retired":
                    card._superseded_pair_revisions.add(proof.range_revision)
                elif scene == "second-rebind":
                    card._reset_pair_source(card._pair_source[1:])
                elif scene == "second-wall":
                    clock.setattr(plugin.time, "time", lambda: proof.motion_guard.deadline_ms / 1000)
                else:
                    clock.setattr(plugin.time, "monotonic", lambda: proof.sweep_evidence.deadline_at)
                return value
            with monkeypatch.context() as clock, patch.object(json, "dumps", at_write):
                return publish(card, message, *args, **kwargs)
        if owners or not any(message["values"]) or card._depth_source_ns != 800_000_000:
            return publish(card, message, *args, **kwargs)
        incumbent, proof, challenger = card._wire_work, card._wire_forward_check, card._scheduled_command
        assert incumbent.sent and not challenger.sent and incumbent is not challenger
        assert proof.motion_guard.trace.command == (.35, 0., 0.) and message["values"][0] == .7
        lease = incumbent.expires_ms, incumbent.expires_at, incumbent.repeat_until, proof.motion_guard.deadline_ms
        original = card._usable_target_pair()
        generation = card._pair_generation
        inserted = []
        def encode(payload, *pos, **kw):
            value = dumps(payload, *pos, **kw)
            if inserted or not isinstance(payload, dict) or payload.get("schema") != "motus.control/1":
                return value
            inserted.append(True)
            card._on_string("odom", SimpleNamespace(data=dumps(feedback)))
            if phase == "complete":
                card._on_depth_map(image)
            card._on_string("objects", SimpleNamespace(data=dumps(objects)))
            if phase == "pending":
                # The latest acquisition is incomplete, but its matching crop
                # can still refer to the old immutable range at its original age.
                retained = card._usable_target_pair()
                assert retained.revision is original.revision and retained.depth is original.depth
                assert retained.observation_ms == original.observation_ms
                assert retained.depth["source_stamp_ns"] < ns
            if scene == "retired":
                card._superseded_pair_revisions.add(proof.range_revision)
            elif scene == "generation":
                card._state.tracker.track.generation += 1
            elif scene == "wall-expired":
                clock.setattr(plugin.time, "time", lambda: proof.motion_guard.deadline_ms / 1000)
            elif scene == "mono-expired":
                clock.setattr(plugin.time, "monotonic", lambda: proof.sweep_evidence.deadline_at)
            return value
        with monkeypatch.context() as clock, patch.object(json, "dumps", encode):
            if scene == "short-candidate":
                message = dict(message, ttl_ms=1)
            result = publish(card, message, *args, **kwargs)
            owners.append((card._scheduled_command is incumbent, card._scheduled_command is challenger))
        assert inserted == [True]
        if phase == "pending" and not invalid:
            pending = incumbent.pending_pair
            assert pending is not None and pending.original.revision is original.revision
            assert pending.source_ns == ns and pending.candidate is challenger
        assert (incumbent.expires_ms, incumbent.expires_at, incumbent.repeat_until, proof.motion_guard.deadline_ms) == lease
        if late:
            if scene == "later-source":
                card._on_string("odom", SimpleNamespace(data=dumps(dict(feedback, stamp_ms=802))))
                card._on_string("objects", SimpleNamespace(data=dumps(dict(objects, source_stamp_ns=ns+10**6,
                                                                            timestamp=(ns+10**6)/1e9))))
                image.header.stamp.nanosec += 10**6
            waiting.append(image)
            snapshots.append((proof.motion_guard.trace, card._last_wire_seq))
            return result
        if phase == "pending":
            card._on_depth_map(image)
        pair = card._usable_target_pair()
        assert pair.depth["source_stamp_ns"] == pair.detections["source_stamp_ns"] == pair.depth["obstacle_capture_pose"].stamp_ns == ns
        assert pair.capture_ms == ns//10**6 and original.capture_ms == 800 and generation == card._pair_generation
        snapshots.append((proof.motion_guard.trace, card._last_wire_seq))
        return result

    monkeypatch.setattr(motion, "evaluate_motion", count_motion)
    monkeypatch.setattr(plugin.NaviPlugin, "_dispatch_command", count_dispatch)
    monkeypatch.setattr(plugin.NaviPlugin, "_publish_checked_command", inject)
    writes = timeline.simulate(sources, schedule, setup)["writes"]
    assert owners and len(snapshots) == 1 and max(n for _, n in attempts) <= 2
    assert writes[0]["values"] == [.35, 0., 0., 0., 0., 0.] and writes[0]["stamp_ms"] == 703
    assert writes[0]["ttl_ms"] == 297 and writes[0]["obs_stamp_ms"] == 700
    for row in writes:
        if any(row["values"]):
            assert row["guard"]["stopped"] and row["guard"]["trace_command"] == tuple(row["values"][i] for i in (0, 1, 5))
    if late:
        assert owners == [(True, False)] and not waiting
        if scene == "late-clear":
            assert [r["write_ms"] for r in writes] == [703, 807]
            assert writes[1]["values"] == [.7, 0., 0., 0., 0., 0.]
            assert writes[1]["obs_stamp_ms"] == 800
            assert 0 < writes[1]["ttl_ms"] <= 1100 - writes[1]["write_ms"]
        else:
            assert [(r["write_ms"], r["reason"]) for r in writes[1:]] == [(807, "footprint_collision")]
    elif scene.startswith("second-"):
        assert faults == [scene] and len(writes) == 1
    elif invalid:
        assert owners == [(False, False)] and len(writes) == 1
    elif phase == "pending" or scene == "candidate-only":
        assert owners == [(True, False)]
        if scene == "candidate-only":
            assert len(writes) == 1
        elif scene == "clear":
            assert [r["write_ms"] for r in writes if any(r["values"])] == [703, 805]
            assert writes[1]["values"] == [.7, 0., 0., 0., 0., 0.]
            assert (writes[1]["obs_stamp_ms"], writes[1]["ttl_ms"]) == (800, 295)
        else:
            reason = "target_standoff" if scene == "person" else "footprint_collision"
            assert [(r["write_ms"], r["reason"]) for r in writes[1:]] == [(805, reason)]
    elif scene == "clear":
        assert [r["write_ms"] for r in writes if any(r["values"])] == [703, 803]
        assert writes[1]["obs_stamp_ms"] == 800 and writes[1]["ttl_ms"] == 297
    else:
        assert [(r["write_ms"], r["reason"]) for r in writes[1:]] == [(803, "footprint_collision")]
    if phase == "pending" and scene in ("candidate-only", "blocked", "person"):
        actual_trace, _ = snapshots[0]
        checked = [reason for stamp, trace, reason in traces if stamp == 805 and trace is actual_trace]
        assert checked == ["footprint_collision" if scene == "blocked" else None]
