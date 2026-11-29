"""Ordinary approach uses the same bounded feedback proof as route motion."""
from dataclasses import replace

import pytest

from plugins.navi.odom import PlanarPose
from test_navi_dwa_publish import acquired_scene, direct_tracking_card


def direct_feedback_stream(monkeypatch, *, body=False):
    card, packets, clock = direct_tracking_card(monkeypatch, body=body)
    card._command_timer = object()
    snapshot = [card._observation_snapshot(with_capture_timing=True)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    original_map = snapshot[0][1]["map"].copy()
    ground = snapshot[0][1]["ground"]

    def feed(stamp, noise=0., *, fresh=False):
        objects, depth, odom, receipt = snapshot[0]
        pose = PlanarPose(stamp, ("odom",), .1 * (stamp-1000) / 1000, 0., 0.)
        rates = .1, noise, 0.
        history = tuple(row for row in odom.get("velocity_history", ()) if row[1] < stamp)
        odom = dict(odom, vx=.1, vy=noise, wz=0., motion_pose=pose, obstacle_pose=pose,
                    received_ms=stamp, source_sample_id=stamp,
                    velocity_history=(*history, (stamp, stamp, rates)))
        clock[0] = stamp
        if fresh:
            # A stationary floor stays at the same camera height. Background
            # surfaces approach consistently with the independently measured pose.
            image = original_map.copy()
            image[~ground] -= .1 * (stamp-1000) / 1000
            depth = dict(depth, map=image, frame_id=stamp, capture_ms=stamp, control_ms=stamp,
                         source_stamp_ns=stamp, obstacle_capture_pose=pose)
            snapshot[0] = acquired_scene(dict(objects, timestamp=stamp/1000), depth, odom, stamp)
        else:
            snapshot[0] = objects, depth, odom, receipt

    def plan():
        message = card.next_command()
        assert message is not None and message["values"][0] > 0.
        assert card._last_decision.dwa_acceptance is None
        card._stage_command(message, card._output_epoch)

    return card, packets, clock, snapshot, feed, plan


@pytest.mark.parametrize("body", [False, True], ids=["camera", "body"])
@pytest.mark.parametrize("phase", ["cold", "handoff", "timer"])
@pytest.mark.parametrize("noisy", [False, True], ids=["steady", "readout-noise"])
def test_direct_approach_keeps_publishing_with_feedback_during_checks(monkeypatch, body, phase, noisy):
    card, packets, clock, snapshot, feed, plan = direct_feedback_stream(monkeypatch, body=body)
    if phase != "cold":
        feed(1000, fresh=True)
        plan()
        assert len(packets) == 1 and packets[-1]["values"][0] > 0.
    noise = .001 if noisy else 0.
    recheck = card._recheck_forward

    def feedback_during_check(*args, **kwargs):
        nonlocal noise
        result = recheck(*args, **kwargs)
        noise *= -1
        feed(clock[0] + 10, noise)
        return result

    monkeypatch.setattr(card, "_recheck_forward", feedback_during_check)
    for stamp in range(1000 if phase == "cold" else 1100, 1901, 100):
        noise = .001 if noisy else 0.
        feed(stamp, noise, fresh=True)
        if phase != "timer":
            plan()
        card._dispatch_command()
        assert packets and packets[-1]["values"][0] > 0.
        assert clock[0] - packets[-1]["stamp_ms"] < card._config.watchdog_ms

    assert packets[-1]["stamp_ms"] >= 1800
    assert all(any(packet["values"]) for packet in packets)
    assert all(packet["stamp_ms"] + packet["ttl_ms"]
               <= packet["obs_stamp_ms"] + card._config.max_obs_age_ms for packet in packets)
    assert card._wire_forward_check.motion_guard.trace.stopped


@pytest.mark.parametrize("change", ["obstacle", "expiry", "cancel", "unknown-axis", "frame", "overspeed", "target"])
def test_direct_retry_rechecks_physical_constraints_and_ownership_at_publication(monkeypatch, change):
    card, packets, clock, snapshot, feed, _ = direct_feedback_stream(monkeypatch)
    feed(1000, .001, fresh=True)
    message = card.next_command()
    assert message["values"][0] > 0. and card._last_decision.dwa_acceptance is None
    deadline = message["stamp_ms"] + message["ttl_ms"]
    recheck = card._recheck_forward
    checked = []

    def arrive_after_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        checked.append(result)
        feed(clock[0] + 10, -.001 if len(checked) == 1 else .001)
        if len(checked) == 2:
            objects, depth, odom, receipt = snapshot[0]
            if change == "obstacle":
                image = depth["map"].copy()
                image[:] = .06
                depth = dict(depth, map=image, frame_id=clock[0], capture_ms=clock[0],
                             control_ms=clock[0], source_stamp_ns=clock[0],
                             obstacle_capture_pose=odom["motion_pose"])
                snapshot[0] = objects, depth, odom, receipt
            elif change == "expiry":
                clock[0] = deadline
            elif change == "cancel":
                card._halt(True)
            elif change == "unknown-axis":
                odom["vy"] = None
                odom["velocity_history"] = (*odom["velocity_history"][:-1], (clock[0], clock[0], None))
            elif change == "frame":
                pose = replace(odom["motion_pose"], frame=("reset-odom",))
                odom.update(motion_pose=pose, obstacle_pose=pose)
            elif change == "overspeed":
                odom["vx"] = 4.
                odom["velocity_history"] = (*odom["velocity_history"][:-1], (clock[0], clock[0], (4., .001, 0.)))
            elif change == "target":
                card._state.tracker.track.generation += 1
        return result

    monkeypatch.setattr(card, "_recheck_forward", arrive_after_check)
    card._stage_command(message, card._output_epoch)

    assert len(checked) == 2 and all(result is not None and result[2] for result in checked)
    assert checked[-1][3].direct_sweep.motion_guard.trace.initial_body_bounds is not None
    assert not any(any(packet["values"]) for packet in packets)
