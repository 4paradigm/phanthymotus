"""Planner proposals and timer renewals share one measured-check duration hint."""
import pytest

from test_navi_dwa_publish import acquired_scene, tracked_route_card


@pytest.mark.parametrize("noisy", [False, True], ids=["steady", "lateral-readout-noise"])
def test_fresh_plans_handoff_before_the_incumbent_route_ends(monkeypatch, noisy):
    card, packets, clock, snapshot, raw_feed = tracked_route_card(monkeypatch)
    original = card._scheduled_command
    route_end = original.repeat_until[0]
    original_map = snapshot[0][1]["map"].copy()
    recheck = card._recheck_dwa_motion
    noise = .001 if noisy else 0.

    def feed(stamp, *, fresh=False):
        # Absolute pose and scene follow the same .1 m/s physical motion.
        # Only the reported lateral velocity crosses zero during a check.
        image = original_map - .1 * (stamp - 1000) / 1000 if fresh else None
        raw_feed(stamp, .1, frame=image)
        objects, depth, odom, receipt = snapshot[0]
        history = odom["velocity_history"]
        odom.update(vy=noise, velocity_history=(*history[:-1], (stamp, stamp, (.1, noise, 0.))))
        if fresh:
            snapshot[0] = acquired_scene(dict(objects, timestamp=stamp / 1000), depth, odom, stamp)

    def feedback_during_check(*args, **kwargs):
        nonlocal noise
        result = recheck(*args, **kwargs)
        noise *= -1
        feed(clock[0] + 10)
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", feedback_during_check)
    for stamp in range(1100, 3201, 100):
        noise = .001 if noisy else 0.
        feed(stamp, fresh=True)
        message = card.next_command()
        if message is not None:
            card._stage_command(message, card._output_epoch)
        card._dispatch_command()
        assert clock[0] - packets[-1]["stamp_ms"] < card._config.watchdog_ms
        assert all(any(packet["values"]) for packet in packets)
        assert card._wire_forward_check.motion_guard.trace.stopped

    assert clock[0] > route_end + card._config.watchdog_ms
    assert card._scheduled_command is not None and card._scheduled_command is not original
    assert packets[-1]["stamp_ms"] >= 3100
    assert all(packet["stamp_ms"] + packet["ttl_ms"]
               <= packet["obs_stamp_ms"] + card._config.max_obs_age_ms for packet in packets)
