"""Finite recovery plans keep their stopped trajectory, route side, and original window."""

from dataclasses import replace
import math

import pytest

from plugins.navi import dwa, local_path, motion, policy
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
    card._dispatch_command()
    assert packets[-1]["seq"] > first["seq"]
    assert tuple(packets[-1]["values"][i] for i in (0, 1, 5)) == accepted.command
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= deadline
    assert card._wire_forward_check.motion_guard.trace.stopped
    assert packets[-1]["obs_stamp_ms"] == first["obs_stamp_ms"]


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
    assert card._wire_dwa_origin.acceptance is accepted
    deadline = card._scheduled_command.expires_ms
    sign = .001

    def feed(stamp, *, refresh=False):
        raw_feed(stamp, .1, frame=snapshot[0][1]["map"] if refresh else None)
        odom = snapshot[0][2]
        rates = [.1, 0., 0.]
        index = ("vx", "vy", "wz").index(axis)
        rates[index] += sign
        odom[axis] = rates[index]
        odom["velocity_history"] = (*odom["velocity_history"][:-1], (stamp, stamp, tuple(rates)))

    for stamp in (1101, (1100 + deadline) // 2, deadline-1):
        sign *= -1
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


@pytest.mark.parametrize("feedback", ["clean", "noise"])
def test_low_speed_repair_keeps_original_rate_and_expiry(monkeypatch, feedback):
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
    for stamp in (1101, (1100 + original_end) // 2, original_end - 1):
        advance_snapshot(snapshot, clock, stamp, vx=.01, record_speed=True)
        odom = snapshot[0][2]
        noise = 0. if feedback == "clean" else .001 * (-1 if stamp % 2 else 1)
        odom.update(vy=noise, velocity_history=(*odom["velocity_history"][:-1], (stamp, stamp, (.01, noise, 0.))))
        card._dispatch_command()
        packet = packets[-1]
        assert packet["stamp_ms"] == stamp
        assert tuple(packet["values"][i] for i in (0, 1, 5)) == accepted.command
        assert packet["stamp_ms"] + packet["ttl_ms"] <= original_end
    clock[0] = original_end
    card._dispatch_command()
    assert not any(any(p["values"]) for p in packets if p["stamp_ms"] >= original_end)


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
