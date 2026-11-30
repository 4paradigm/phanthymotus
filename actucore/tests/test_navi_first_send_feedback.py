"""A first DWA write retains the planning receipts while new feedback arrives."""
from dataclasses import replace

import pytest

from plugins.navi.odom import PlanarPose
from test_navi_dwa_publish import acquired_scene, observation_card


def cold_card(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    assert not packets and not card._wire_moving and card._wire_dwa_origin is None
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 500
    _, depth, odom, _ = snapshot[0]
    pose = PlanarPose(1000, ("odom",), 0., 0., 0.)
    odom.update(motion_pose=pose, obstacle_pose=pose)
    depth["obstacle_capture_pose"] = pose
    original_map = depth["map"].copy()

    def feed(stamp, rate=(.1, 0., 0.), *, fresh=False, position=None):
        objects, depth, previous, receipt = snapshot[0]
        current = replace(pose, stamp_ms=stamp, x=(stamp - 1000) / 10000 if position is None else position)
        if fresh:
            depth = dict(depth, map=original_map - current.x, frame_id=stamp, capture_ms=stamp,
                         control_ms=stamp, source_stamp_ns=stamp, obstacle_capture_pose=current)
        odom = dict(previous, vx=rate[0], vy=rate[1], wz=rate[2], motion_pose=current,
                    obstacle_pose=current, source_sample_id=stamp, received_ms=stamp,
                    velocity_history=(*previous["velocity_history"], (stamp, stamp, rate)))
        snapshot[0] = (acquired_scene(dict(objects, timestamp=stamp / 1000), depth, odom, stamp)
                       if fresh else (objects, depth, odom, receipt))
        clock[0] = stamp

    return card, packets, clock, snapshot, feed


@pytest.mark.parametrize("noisy", [False, True], ids=["steady", "lateral-readout-noise"])
def test_cold_first_send_survives_feedback_updates_and_later_fresh_plans(monkeypatch, noisy):
    card, packets, clock, _, feed = cold_card(monkeypatch)
    for stamp in range(1100, 2101, 100):
        noise = .001 if noisy else 0.
        feed(stamp, (.1, noise, 0.), fresh=True)
        message = card.next_command()
        accepted = card._last_decision.dwa_acceptance
        assert accepted is not None and accepted.motion_guard.trace.stopped
        assert message["values"][0] > 0.
        deadline = message["stamp_ms"] + message["ttl_ms"]
        # A newer feedback knot arrives after selection but before the first write.
        feed(stamp + 10, (.1, -noise, 0.))
        card._stage_command(message, card._output_epoch)
        card._dispatch_command()
        packet = packets[-1]
        assert packet["values"] == message["values"]
        assert packet["obs_stamp_ms"] == stamp
        assert packet["stamp_ms"] == int(clock[0] / 1000 * 1000)
        assert packet["stamp_ms"] + packet["ttl_ms"] <= deadline
        assert card._wire_dwa_origin.acceptance is accepted
    assert all(any(packet["values"]) for packet in packets)


@pytest.mark.parametrize("rate_hz", [2., 5., 10.])
def test_delayed_first_write_uses_remaining_plan_window_at_each_rate(monkeypatch, rate_hz):
    card, packets, _, _, feed = cold_card(monkeypatch)
    card._rate_hz = rate_hz
    feed(1100, (.1, .001, 0.), fresh=True)
    message = card.next_command()
    deadline = message["stamp_ms"] + message["ttl_ms"]
    assert deadline > 1110
    feed(1110, (.1, -.001, 0.))
    card._stage_command(message, card._output_epoch)
    card._dispatch_command()
    assert packets[-1]["values"] == message["values"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= deadline


@pytest.mark.parametrize("change", ["cancel", "expiry"])
def test_first_send_drops_cancelled_or_expired_motion(monkeypatch, change):
    card, packets, clock, _, feed = cold_card(monkeypatch)
    feed(1100, fresh=True)
    message = card.next_command()
    assert any(message["values"])
    epoch = card._output_epoch
    if change == "expiry":
        clock[0] = message["stamp_ms"] + message["ttl_ms"]
    else:
        card._halt(True)
    card._stage_command(message, epoch)
    card._dispatch_command()
    assert not any(any(p["values"]) for p in packets)
