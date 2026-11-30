"""Capture metadata must not revoke the legacy receipt-time execution window."""

import pytest

from plugins.navi import policy
from test_navi_compensated_motion import delayed_card, tick


@pytest.mark.parametrize("delay_ms", [0, 400, 450, 500, 800, 1200])
@pytest.mark.parametrize("feedback", [True, False])
def test_fresh_receipts_start_with_delayed_capture_and_normal_camera(monkeypatch, delay_ms, feedback):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    if not feedback:
        card._adopt_odom_interface(None)
        card._state.motion_source = "command"
    for stamp in range(500, 1800, 100):
        tick(card, clock, floor, stamp, speed=0., feedback=feedback)
    for stamp in range(1800, 2300, 100):
        before = len(packets)
        tick(card, clock, floor, stamp, stamp - delay_ms, speed=0., feedback=feedback)
        emitted = packets[before:]
        assert emitted and all(packet["values"][0] > 0. for packet in emitted)
        assert all(packet["obs_stamp_ms"] == stamp for packet in emitted)
        assert all(packet["ttl_ms"] == 200 for packet in emitted)


def test_delayed_capture_keeps_delivery_time_after_planning(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=0.)
    real_step = policy.step

    def elapsed_step(**kwargs):
        decision = real_step(**kwargs)
        clock[0] += 60
        return decision

    monkeypatch.setattr(policy, "step", elapsed_step)
    tick(card, clock, floor, 1800, 1350, speed=0.)
    assert packets and packets[-1]["values"][0] > 0.
    packet = packets[-1]
    # The same 60 ms transport/receiver queue delay was accepted by 8c2d8fb2.
    # The source capture clock must not turn it into an expired 50 ms packet.
    arrival_ms = 1920
    assert packet["stamp_ms"] < arrival_ms < packet["stamp_ms"] + packet["ttl_ms"]
    assert arrival_ms - packet["obs_stamp_ms"] < 500


def test_delayed_capture_timer_keeps_original_receipt_lease(monkeypatch):
    card, packets, clock, floor = delayed_card(monkeypatch, wide=False)
    for stamp in range(900, 1800, 100):
        tick(card, clock, floor, stamp, speed=0.)
    tick(card, clock, floor, 1800, 1000, speed=0.)
    assert packets and packets[-1]["values"][0] > 0.
    for stamp in (1850, 1900, 1950, 2000):
        tick(card, clock, floor, stamp, speed=0.)
        card._dispatch_command()
    moving = [packet for packet in packets if any(packet["values"])]
    assert [packet["stamp_ms"] for packet in moving] == [1800, 1850, 1900, 1950]
    assert all(packet["obs_stamp_ms"] == 1800 for packet in moving)
    assert all(packet["stamp_ms"] + packet["ttl_ms"] == 2000 for packet in moving)
