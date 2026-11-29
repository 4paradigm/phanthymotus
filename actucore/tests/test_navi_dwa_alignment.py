"""Native DWA alignment about an offset front camera.

The body can rotate in place while its front camera traces an arc away from a
straight path reference.  Route following must not veto that useful alignment
after the complete physical stop has passed its actual footprint check.
"""
import math

import numpy as np
import pytest

from plugins.navi import dwa, local_path, motion
from plugins.navi.camera import HorizontalIntrinsics


def _case(side=1., yaw=.4, *, budgeted=True):
    geometry = local_path.camera_square(
        HorizontalIntrinsics(160, 100., 80.), (120, 100., 60.), .275,
        at_front=True)
    # A nearby wall corner prevents advancing before turning into its open side.
    occupied = ((abs(local_path.FORWARD - .2) < .026)
                & (side * local_path.RIGHT >= -.05))
    angle = math.radians(50.) * side
    options = dict(
        route=((0., 0.), (.6 * math.cos(angle), -.6 * math.sin(angle))),
        grid=(~occupied, occupied), geometry=geometry,
        footprint=motion.FootprintSpec(geometry.front, geometry.rear, .275, .0275, "camera_approx"),
        measured=(0., 0., side * yaw), previous=(0., 0., side * yaw),
        x_limit=(0., .15), y_limit=(0., 0.), yaw_limit=(-1., 1.),
        floors=(.15, 0., 1., .04), target=(3., -3. * side), stop_distance=.8,
        horizon=1.2, max_candidates=64, supported_region=local_path.SUPPORTED_REGION)
    if budgeted:
        options["candidate_budget"] = dwa.CandidateBudget(64)
    return options


def _context(options):
    return dwa.MotionContext(
        options["measured"], options["previous"], options["horizon"], 0.,
        options["geometry"], options["footprint"],
        local_path.occupied_squares(options["grid"][1]), options.get("remembered"),
        options["supported_region"], options["target"], options["stop_distance"])


def _score(options, command, trace, checked):
    reference = dwa._score_route(options["route"], .45)
    return dwa.score_candidate(
        command, trace, checked, reference, options["previous"],
        half_width=.3025,
        limits=(options["x_limit"], options["y_limit"], options["yaw_limit"]),
        progress_scale=.2, target=options["target"])


@pytest.mark.parametrize("budgeted", [False, True], ids=["direct", "decision-budget"])
@pytest.mark.parametrize("side", [-1., 1.], ids=["right", "left"])
@pytest.mark.parametrize("yaw", [.4, 1.], ids=["recover-selection", "keep-turn-direction"])
def test_camera_arc_does_not_veto_physically_checked_in_place_alignment(budgeted, side, yaw):
    options = _case(side, yaw, budgeted=budgeted)
    command = (0., 0., side)
    predicted, checked = _context(options).check(command)
    assert checked.accepted and predicted.stopped
    initial = predicted.body_poses[0][:2]
    assert all(math.dist(pose[:2], initial) < 1e-12 for pose in predicted.body_poses)
    # The camera moves on the chassis radius, although the chassis has not translated.
    end = predicted.camera_poses[predicted.moving_count - 1]
    direction = math.atan2(options["route"][-1][1], options["route"][-1][0])
    assert abs(math.remainder(end[2] - direction, math.tau)) < abs(direction)

    diagnostics = {}
    selected = dwa.select(**options, diagnostics=diagnostics)
    assert selected is not None, diagnostics
    assert selected.command == command
    assert selected.check.accepted and selected.trace.stopped
    assert selected.progress == 0.
    assert diagnostics["rejected"].get("footprint_collision", 0) > 0


@pytest.mark.parametrize("side", [-1., 1.], ids=["right", "left"])
def test_alignment_still_checks_new_obstacles_in_the_rotating_footprint(side):
    options = _case(side)
    occupied = options["grid"][1].copy()
    row = local_path.START[0] + round(-.2 / local_path.RESOLUTION)
    col = local_path.START[1] + round(-side * .4 / local_path.RESOLUTION)
    occupied[row, col] = True
    options["grid"] = (~occupied, occupied)
    command = (0., 0., side)
    predicted, checked = _context(options).check(command)
    assert not checked.accepted and checked.reason == "footprint_collision"
    selected = dwa.select(**options)
    assert selected is None or selected.command != command


@pytest.mark.parametrize("side", [-1., 1.], ids=["right", "left"])
def test_alignment_does_not_ignore_residual_translation_before_stopping(side):
    options = _case(side)
    options.update(measured=(.3, 0., side * .4), previous=(.3, 0., side * .4))
    command = (0., 0., side)
    predicted, checked = _context(options).check(command)
    assert math.dist(predicted.body_poses[0][:2], predicted.body_poses[-1][:2]) > .05
    assert not checked.accepted and checked.reason == "footprint_collision"
    selected = dwa.select(**options)
    assert selected is None or selected.command != command


@pytest.mark.parametrize("side", [-1., 1.], ids=["right", "left"])
def test_turn_away_from_reference_is_not_admitted_as_alignment(side):
    options = _case(side)
    command = (0., 0., -side)
    predicted, checked = _context(options).check(command)
    assert checked.accepted
    components, progress, reason = _score(options, command, predicted, checked)
    assert components is None and reason == "insufficient_progress"


@pytest.mark.parametrize("side", [-1., 1.])
def test_reversing_standing_request_cannot_claim_residual_heading_progress(side):
    options = _case(side, yaw=1.)
    command = (0., 0., -side)
    trace, checked = _context(options).check(command)
    bearing = math.atan2(options["route"][-1][1], options["route"][-1][0])
    held_yaw = trace.body_poses[trace.moving_count - 1][2]
    # The incoming yaw carries this opposite request closer to the route
    # before it reverses. The full stopped physical sweep is clear.
    assert checked.accepted and trace.stopped and abs(held_yaw - bearing) < abs(bearing)
    components, _, reason = _score(options, command, trace, checked)
    assert components is None and reason == "insufficient_progress"
    assert dwa.recovery_progress(options["route"], trace, .3025) is None


def test_translating_off_route_motion_keeps_its_existing_rejection():
    options = _case()
    free = np.ones(local_path.SHAPE, dtype=bool)
    options.update(grid=(free, ~free), measured=(.4, 0., 0.), previous=(.4, 0., 0.),
                   x_limit=(.4, .4), yaw_limit=(0., 0.))
    command = (.4, 0., 0.)
    predicted, checked = _context(options).check(command)
    assert checked.accepted and predicted.stopped
    components, progress, reason = _score(options, command, predicted, checked)
    assert progress > .025
    assert components is None and reason == "off_route"
    diagnostics = {}
    assert dwa.select(**options, diagnostics=diagnostics) is None
    assert diagnostics["rejected"] == {"off_route": 1}


def test_body_origin_turn_uses_source_knots_and_charges_control_tail_once():
    from dataclasses import replace
    from plugins.navi import odom, policy
    from plugins.navi.active_scan import ActiveScan
    # Pivot is 20 cm ahead. A stationary pivot rotating CCW moves the measured
    # body origin toward the right. The response model converts this exactly once.
    geometry = replace(_case()["geometry"], rotation_center=(.2, 0.))
    rate = (0., -.1, .5)
    timeline = odom.VelocityTimeline()
    for i in range(3):
        t = 1000 + 100*i
        timeline = timeline.insert((1250, t, rate), gap_ms=200)
    sample = {"velocity_timeline": timeline}
    look = ActiveScan()
    start = policy.dwa_body_pose(look, 1000, sample)
    end = policy.dwa_body_pose(look, 1300, sample)
    assert end.y == pytest.approx(-.01997, abs=1e-5)
    assert end.x == pytest.approx(.000999, abs=1e-5)
    assert end.yaw == pytest.approx(.1) and end.stamp_ms == 1200
    view = policy.dwa_registration(start, end, 1000, 1300, geometry, (rate,))
    assert view.turn_error == pytest.approx(.05)
    assert policy.dwa_body_pose(look, 1350, sample) == end


def test_uncovered_source_segment_cannot_transport_old_target_with_a_command():
    from plugins.navi import odom, policy
    timeline = odom.VelocityTimeline()
    for t in (1000, 1100, 1600):
        timeline = timeline.insert((t, t, (.1, 0., 0.)), gap_ms=200)
    feedback = {"velocity_timeline": timeline, "velocity_history": timeline.rows}
    assert policy.target_body_delta(timeline.at(1100), 1100, 1600, feedback,
                                    (.8, 0., 0.), timeline.at(1600)) is None


def test_old_absolute_fix_cannot_masquerade_as_covered_target_delta():
    from plugins.navi import odom, policy
    timeline = odom.VelocityTimeline()
    for t in (1000, 1100, 1600):
        timeline = timeline.insert((t, t, (.1, 0., 0.)), gap_ms=200)
    absolute = odom.PlanarPose(1100, ("map",), 1., 2., 0.)
    feedback = {"velocity_timeline": timeline, "motion_pose": absolute}
    end = policy.target_body_pose(1600, feedback, (1., 0., 0.))
    assert end.stamp_ms == 1100
    assert policy.target_body_delta(absolute, 1100, 1600, feedback, (1., 0., 0.), end) is None


def test_dwa_grid_retains_two_exact_exposures_within_one_millisecond():
    from plugins.navi import policy
    from plugins.navi.active_scan import ActiveScan
    from plugins.navi.odom import VelocityTimeline
    from test_navi_dwa_registration import measured_case
    geometry = measured_case(body=True)[0].scan_geometry
    timeline = VelocityTimeline()
    for ms in (1000, 1100):
        timeline = timeline.insert((ms, ms, (1., 0., 0.)), gap_ms=250, bias=0.)
    odom = {"velocity_timeline": timeline}
    for ns, x in ((1050100000, .0501), (1050900000, .0509)):
        pose = policy.dwa_grid_pose(ActiveScan(), geometry, 1050, odom, capture=timeline.at_ns(ns))
        assert pose.stamp_ns == ns and pose.x == pytest.approx(x)
