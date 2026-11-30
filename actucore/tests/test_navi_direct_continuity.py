"""A direct plan keeps its receipt and expiry while input callbacks continue."""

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
@pytest.mark.parametrize("noisy", [False, True], ids=["steady", "readout-noise"])
def test_direct_approach_keeps_publishing_across_feedback_callbacks(monkeypatch, body, noisy):
    card, packets, _, _, feed, _ = direct_feedback_stream(monkeypatch, body=body)
    for stamp in range(1000, 1901, 100):
        noise = .001 if noisy else 0.
        feed(stamp, noise, fresh=True)
        message = card.next_command()
        assert message["values"][0] > 0. and card._last_decision.dwa_acceptance is None
        feed(stamp + 10, -noise)
        card._stage_command(message, card._output_epoch)
        card._dispatch_command()
        packet = packets[-1]
        assert packet["stamp_ms"] == stamp + 10
        assert packet["obs_stamp_ms"] == stamp
        assert packet["values"] == message["values"]
        assert packet["stamp_ms"] + packet["ttl_ms"] <= message["stamp_ms"] + message["ttl_ms"]


def test_direct_timer_keeps_its_window_until_another_plan_selects_motion(monkeypatch):
    card, packets, _, _, feed, plan = direct_feedback_stream(monkeypatch)
    feed(1000, fresh=True)
    plan()
    first = packets[-1]
    end = first["stamp_ms"] + first["ttl_ms"]
    feed(end - 1, .001, fresh=True)
    card._dispatch_command()
    assert packets[-1]["obs_stamp_ms"] == first["obs_stamp_ms"]
    assert packets[-1]["values"] == first["values"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= end
    feed(end + 1, fresh=True)
    card._dispatch_command()
    assert not any(any(p["values"]) for p in packets if p["stamp_ms"] >= end)
    plan()
    assert packets[-1]["obs_stamp_ms"] == end + 1
    assert packets[-1]["values"][0] > 0.


def test_new_obstacle_is_consumed_by_the_next_direct_plan(monkeypatch):
    card, packets, _, snapshot, feed, _ = direct_feedback_stream(monkeypatch)
    feed(1000, fresh=True)
    first = card.next_command()
    assert first["values"][0] > 0.
    feed(1010, fresh=True)
    objects, scene, odom, receipt = snapshot[0]
    image = scene["map"].copy()
    image[:] = .06
    snapshot[0] = acquired_scene(objects, dict(scene, map=image), odom, receipt)
    card._stage_command(first, card._output_epoch)
    assert packets[-1]["values"] == first["values"] and packets[-1]["obs_stamp_ms"] == 1000
    next_plan = card.next_command()
    assert next_plan is None or next_plan["values"][0] == 0.
