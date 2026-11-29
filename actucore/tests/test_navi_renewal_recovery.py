"""Finite recovery paths retain their proof under bounded measured feedback."""

from dataclasses import replace
import math

import pytest

from plugins.navi import dwa, local_path, motion, plugin, policy
from test_navi_motion import GEOMETRY
from test_navi_dwa_publish import (
    _committed_recovery_turn_card, acquired_scene, advance_snapshot, observation_card, tracked_route_card,
)


@pytest.mark.parametrize("axis", ["vx", "vy"])
def test_measured_stationary_pivot_turn_renews_with_linear_readout_noise(monkeypatch, axis):
    card, packets, clock, snapshot, accepted = _committed_recovery_turn_card(monkeypatch, measured_pose=True)
    first = packets[-1]
    deadline = first["stamp_ms"] + first["ttl_ms"]
    advance_snapshot(snapshot, clock, 1100, vx=0., record_speed=True)
    odom = snapshot[0][2]
    pose = replace(odom["motion_pose"], stamp_ms=1100)
    odom.update(motion_pose=pose, obstacle_pose=pose)
    snapshot[0][1]["obstacle_capture_pose"] = pose
    index = 0 if axis == "vx" else 1
    rates = [0., 0., 0.]
    rates[index] = .001
    odom[axis] = .001
    odom["velocity_history"] = (*odom["velocity_history"][:-1], (1100, 1100, tuple(rates)))
    recheck = card._recheck_dwa_motion

    def receive_during_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        stamp = clock[0] + 10
        clock[0] = stamp
        objects, depth, odom, receipt = snapshot[0]
        yaw = odom["wz"] - .001
        rates = [odom["vx"], odom["vy"], yaw]
        rates[index] *= -1
        # Independent absolute XY remains stationary, with exactly integrated
        # yaw. Only the measured linear component fluctuates around zero.
        pose = replace(odom["motion_pose"], stamp_ms=stamp,
                       yaw=odom["motion_pose"].yaw + (odom["wz"] + yaw) * .01 / 2)
        updated = dict(odom, vx=rates[0], vy=rates[1], wz=yaw, received_ms=stamp, source_sample_id=stamp,
                       motion_pose=pose, obstacle_pose=pose,
                       velocity_history=(*odom["velocity_history"], (stamp, stamp, tuple(rates))))
        snapshot[0] = objects, depth, updated, receipt
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", receive_during_check)
    card._dispatch_command()
    assert packets[-1]["seq"] > first["seq"]
    assert tuple(packets[-1]["values"][i] for i in (0, 1, 5)) == accepted.command
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= deadline
    assert card._wire_forward_check.motion_guard.trace.stopped
    assert card._wire_forward_check.motion_guard.trace.initial_body_bounds is not None


@pytest.mark.parametrize("axis", ["vx", "vy", "wz"])
def test_same_side_finite_repair_renews_across_readout_sign_changes(monkeypatch, axis):
    card, packets, clock, snapshot, raw_feed = tracked_route_card(monkeypatch)
    select = policy._dwa_detour

    def block_incumbent(depth, config, state, route, *args, **kwargs):
        if kwargs.get("follow_published") and not kwargs.get("recovery"):
            state.dwa_trace.setdefault("attempts", []).append(dict(
                reason="no_admissible_candidates", committed_search_complete=True,
                uncovered_families=[], rejected={"footprint_collision": 1}))
            state.dwa_trace["fallback_reason"] = "no_admissible_candidates"
            return None
        return select(depth, config, state, route, *args, **kwargs)

    monkeypatch.setattr(policy, "_dwa_detour", block_incumbent)
    raw_feed(1100, .1, frame=snapshot[0][1]["map"])
    objects, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.1), depth, odom, 1100)
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted is not None and accepted.repair_parent is not None
    assert accepted.motion_guard.recovery_points and not accepted.motion_guard.straight_entry
    monkeypatch.setattr(policy, "_dwa_detour", select)
    assert card._stage_command(message, card._output_epoch)
    deadline = card._scheduled_command.expires_ms
    recheck = card._recheck_dwa_motion
    sign = .001

    def feed(stamp, *, refresh=False):
        raw_feed(stamp, .1, frame=snapshot[0][1]["map"] if refresh else None)
        odom = snapshot[0][2]
        rates = [.1, 0., 0.]
        index = ("vx", "vy", "wz").index(axis)
        rates[index] += sign
        odom[axis] = rates[index]
        odom["velocity_history"] = (*odom["velocity_history"][:-1], (stamp, stamp, tuple(rates)))

    def receive_during_check(*args, **kwargs):
        nonlocal sign
        result = recheck(*args, **kwargs)
        sign *= -1
        feed(clock[0] + 10)
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", receive_during_check)
    for stamp in (1200, 1300, 1400, 1500):
        sign = .001
        feed(stamp, refresh=True)
        card._dispatch_command()
        assert packets[-1]["stamp_ms"] >= stamp
        assert any(packets[-1]["values"])
        assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= deadline
        assert card._wire_forward_check.motion_guard.trace.stopped
        assert card._wire_dwa_origin.acceptance is accepted


def _trace(command, *, measured=None, bounds=None, hold=.6, geometry=GEOMETRY):
    return motion.predict_motion(command if measured is None else measured, command, command,
        hold_s=hold, latency_s=min(.05, hold / 2), acceleration=(.5, .5, 1.), braking=(.5, .5, 1.),
        geometry=geometry, mode="body", initial_bounds=bounds)


@pytest.mark.parametrize("straight_entry", [False, True])
def test_finite_progress_cannot_use_nominal_forward_when_interval_can_reverse(straight_entry):
    command = (.01, 0., 0.)
    low, high = (-.05, 0., 0.), command
    trace = _trace(command, bounds=(low, high), hold=.02)
    actual = _trace(command, measured=low, hold=.02)
    points = ((0., 0.), (.5, 0.))
    assert dwa.recovery_progress(points, trace, .2, straight_entry=straight_entry) > 0.
    assert actual.body_poses[actual.moving_count-1][0] < 0.
    assert dwa.recovery_progress(points, trace, .2, straight_entry=straight_entry, bounded=True) is None
    padding = .025
    padded = replace(trace, position_error=trace.position_error+padding,
                     interval_errors=tuple((linear+padding, angular) for linear, angular in trace.interval_errors))
    assert dwa.recovery_progress(points, padded, .2, straight_entry=straight_entry, bounded=True,
        origin_error=padding, origin_translation_error=padding) is None


@pytest.mark.parametrize("lateral_spread,allowed", [(.001, True), (.17, False)])
def test_curved_recovery_checks_side_through_complete_stopped_interval(lateral_spread, allowed):
    command = (.2, 0., -.1)
    bounds = ((.199, -lateral_spread, -.101), (.201, lateral_spread, -.099))
    trace = _trace(command, bounds=bounds)
    points = ((0., 0.), (.4, .04), (.8, .12))
    side = (0., 0., 1., 0., 1.)
    assert trace.stopped
    assert dwa.recovery_progress(points, trace, .2, bounded=True) > 0.
    assert dwa.poses_on_route_side(trace.body_poses, trace.body_offset, side)
    assert dwa.poses_on_route_side(trace.body_poses, trace.body_offset, side,
        errors=dwa.motion_position_errors(trace, pivot=True)) is allowed
    if not allowed:
        actual = _trace(command, measured=(.2, lateral_spread, -.1))
        assert not dwa.poses_on_route_side(actual.body_poses, actual.body_offset, side)


def test_finite_turn_charges_platform_heading_residual_at_zero_pivot_offset():
    geometry = replace(GEOMETRY, tracking_residual=motion.TrackingResidual("measured", yaw_s=.2))
    trace = _trace((0., 0., -.1), hold=.2, geometry=geometry)
    points = ((0., 0.), (0., 1.))
    assert trace.body_offset == (0., 0.) and trace.residual_rad == pytest.approx(.02)
    assert dwa.recovery_progress(points, trace, .2) is not None
    assert dwa.recovery_progress(points, trace, .2, bounded=True) is None


def test_side_registration_charges_full_trace_extent_beyond_short_axis():
    trace = _trace((.2, 0., 0.), hold=1.)
    side = (0., .01, .001, 0., 1.)
    view = local_path.GridTransform(turn_error=.1)
    assert dwa.poses_on_route_side(trace.body_poses, trace.body_offset, side)
    assert not dwa.poses_on_route_side(trace.body_poses, trace.body_offset, side,
        errors=dwa.route_side_position_errors(trace, view))
    # Independent edge of the permitted registration interval: the line's
    # tiny encoded segment still constrains every point on its extension.
    start, end = local_path.GridTransform(yaw=.1).points(((0., .01), (.001, .01)))
    actual_side = (*start, *(end-start), 1.)
    assert not dwa.poses_on_route_side(trace.body_poses, trace.body_offset, actual_side)


def test_common_origin_error_cannot_turn_nominal_heading_improvement_into_overshoot():
    trace = _trace((0., 0., -.1), hold=.8)
    bearing, error, distance = .05, .015, .45
    points = ((0., 0.), (distance*math.cos(bearing), distance*math.sin(bearing)))
    padding = distance * math.sin(error)
    trace = replace(trace, position_error=trace.position_error+padding,
                    interval_errors=tuple((linear+padding, angular) for linear, angular in trace.interval_errors))
    assert dwa.recovery_progress(points, trace, .2) is not None
    actual_bearing = bearing-error
    held = trace.body_poses[trace.moving_count-1][2]
    assert abs(actual_bearing-held) > abs(actual_bearing)
    assert dwa.recovery_progress(points, trace, .2, bounded=True, origin_error=padding) is None


@pytest.mark.parametrize("feedback", ["clean", "noise", "slower_retry"])
def test_low_speed_repair_reserves_only_its_bounded_check_to_wire_motion(monkeypatch, feedback):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=True, live_target=True)
    card._config.vx_max = .01
    card._config.floor_vx = card._config.floor_vx_moving = .005
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 500
    snapshot[0][2].update(vx=.01, vy=0., wz=0., velocity_history=(
        (900, 900, (.01, 0., 0.)), (1000, 1000, (.01, 0., 0.))))
    assert card._stage_command(card.next_command(), card._output_epoch)
    select = policy._dwa_detour

    def block_incumbent(depth, config, state, route, *args, **kwargs):
        if kwargs.get("follow_published") and not kwargs.get("recovery"):
            state.dwa_trace.setdefault("attempts", []).append(dict(
                reason="no_admissible_candidates", committed_search_complete=True,
                uncovered_families=[], rejected={"footprint_collision": 1}))
            state.dwa_trace["fallback_reason"] = "no_admissible_candidates"
            return None
        return select(depth, config, state, route, *args, **kwargs)

    monkeypatch.setattr(policy, "_dwa_detour", block_incumbent)
    advance_snapshot(snapshot, clock, 1100, vx=.01, record_speed=True)
    objects, depth, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.1), depth, odom, 1100)
    message = card.next_command()
    accepted = card._last_decision.dwa_acceptance
    assert accepted is not None and accepted.repair_parent is not None
    assert accepted.motion_guard.recovery_points and not accepted.motion_guard.straight_entry
    assert accepted.command == (.01, 0., 0.)
    assert card._stage_command(message, card._output_epoch)
    monkeypatch.setattr(policy, "_dwa_detour", select)
    original_end = card._scheduled_command.expires_ms
    original = card._recheck_dwa_motion
    noise = 0. if feedback == "clean" else .001
    checks = []

    def feed(stamp, *, refresh=False):
        if refresh:
            advance_snapshot(snapshot, clock, stamp, vx=.01, record_speed=True)
        objects, depth, odom, receipt = snapshot[0]
        rate = (.01, noise, 0.)
        history = tuple(row for row in odom["velocity_history"] if row[1] < stamp)
        odom = dict(odom, vx=rate[0], vy=rate[1], wz=rate[2], received_ms=stamp, source_sample_id=stamp,
                    velocity_history=(*history, (stamp, stamp, rate)))
        snapshot[0] = objects, depth, odom, receipt
        clock[0] = stamp

    def during(*args, **kwargs):
        nonlocal noise
        checked = original(*args, **kwargs)
        checks.append(checked)
        noise *= -1
        duration = 60 if feedback == "slower_retry" and len(checks) % 2 == 0 else 10
        feed(clock[0] + duration)
        return checked

    monkeypatch.setattr(card, "_recheck_dwa_motion", during)
    for stamp in (1200, 1300, 1400, 1500):
        noise = 0. if feedback == "clean" else .001
        feed(stamp, refresh=True)
        previous_checks = len(checks)
        card._dispatch_command()
        assert len(checks)-previous_checks <= 2
        if stamp >= 1300 or feedback != "slower_retry":
            assert packets[-1]["stamp_ms"] >= stamp
            assert tuple(packets[-1]["values"][i] for i in (0, 1, 5)) == accepted.command
            proof = card._wire_forward_check
            assert proof.motion_guard.trace.stopped
            if feedback != "clean":
                assert 0. < proof.forward_feedback_room_m < local_path.RESOLUTION / 2
                assert proof.motion_guard.trace.initial_body_bounds is not None
        assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= original_end
    assert all(any(packet["values"]) for packet in packets)
    assert max(b["stamp_ms"]-a["stamp_ms"] for a, b in zip(packets, packets[1:])) < card._config.watchdog_ms


@pytest.mark.parametrize("points,offset", [
    (((0., 0.), (.01, 0.)), (.02, 0.)),
    (((0., 0.), (.005, 0.), (.005, .5)), (.02, 0.)),
    (((0., 0.), (.1, 0.), (.1, .02), (0., .02)), (0., .02)),
])
def test_common_origin_cannot_cancel_clipping_corners_or_opposed_route_segments(points, offset):
    trace = _trace((.01, 0., 0.))
    padding = .025
    trace = replace(trace, position_error=trace.position_error+padding,
                    interval_errors=tuple((linear+padding, angular) for linear, angular in trace.interval_errors))
    assert dwa.recovery_progress(points, trace, .2) is not None
    assert math.hypot(*offset) <= padding
    start, held = trace.body_poses[0], trace.body_poses[trace.moving_count-1]
    actual_start = dwa._project_to_route((start[0]+offset[0], start[1]+offset[1]), points)[0]
    actual_end = dwa._project_to_route((held[0]+offset[0], held[1]+offset[1]), points)[0]
    assert actual_end <= actual_start
    assert dwa.recovery_progress(points, trace, .2, bounded=True,
        origin_error=padding, origin_translation_error=padding) is None


def test_speed_only_origin_budget_covers_mixed_velocity_interval_corners():
    command = (.01, -.01, 0.)
    bounds = ((.005, -.015, 0.), (.015, -.005, 0.))
    trace = _trace(command, bounds=bounds, hold=.01)
    footprint = motion.FootprintSpec(.2, .2, .2, .02, "body")
    linear, angular = plugin._sweep_shift_rates(trace, footprint, (command, *bounds))
    # This legitimate mixed corner decelerates toward the common request.
    # Its actual integrated displacement exceeds the old two-corner budget.
    actual = _trace(command, measured=(.015, -.015, 0.), hold=.01)
    held = actual.body_poses[actual.moving_count-1]
    old_budget = max(math.hypot(*rate[:2]) for rate in (command, *bounds)) * .01
    assert old_budget < math.hypot(*held[:2]) <= linear * .01
    assert angular == 0.
    assert plugin._sweep_translation_room(trace, footprint, (command, *bounds), .025) == pytest.approx(.025)


def test_affine_progress_keeps_angular_origin_allowance_independent():
    command = (.01, 0., .1)
    trace = _trace(command)
    footprint = motion.FootprintSpec(.2, .2, .2, .02, "body")
    padding = .025
    common = plugin._sweep_translation_room(trace, footprint, (command,), padding)
    assert 0. < common < padding
    trace = replace(trace, position_error=trace.position_error+padding,
                    interval_errors=tuple((linear+padding, angular) for linear, angular in trace.interval_errors))
    points = ((0., 0.), (1., 0.))
    assert dwa.recovery_progress(points, trace, .2, bounded=True,
        origin_error=padding, origin_translation_error=padding) > 0.
    assert dwa.recovery_progress(points, trace, .2, bounded=True,
        origin_error=padding, origin_translation_error=common) is None
