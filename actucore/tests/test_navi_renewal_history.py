"""An unknown source time cannot refresh a planned packet or poison later input."""
import pytest

from test_navi_dwa_publish import acquired_scene, tracked_route_card


@pytest.mark.parametrize("missing_clock", ["packet_stamp", "speed_component"])
def test_unknown_feedback_source_time_preserves_current_window_and_later_plans(monkeypatch, missing_clock):
    card, packets, clock, snapshot, feed = tracked_route_card(monkeypatch)
    work = card._scheduled_command
    original_deadline = work.expires_ms
    card._velocity_history.clear()
    for received, source in ((1000, 1000), (1050, None), (1100, 1100)):
        payload = dict(schema="motus.odom/1", frame="body", stamp_ms=source,
                       twist=[.1, 0., None, None, None, 0.])
        if missing_clock == "speed_component":
            payload.update(stamp_ms=received, vendor={"sample_timestamps_ms": {"speed": source}})
        card._ingest_receipt_odom(payload, None, received, "received")
    history = tuple(card._velocity_history)
    assert history[1] == (1050, None, (.1, 0., 0.))
    feed(1100, .1, frame=snapshot[0][1]["map"])
    snapshot[0][2]["velocity_history"] = history
    original = packets[-1]
    card._dispatch_command()
    assert packets[-1]["stamp_ms"] == 1100
    assert packets[-1]["values"] == original["values"]
    assert packets[-1]["obs_stamp_ms"] == original["obs_stamp_ms"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= original_deadline
    assert work.expires_ms == original_deadline

    for stamp in range(1150, 1401, 50):
        feed(stamp, .1, frame=snapshot[0][1]["map"])
    assert history[1] in snapshot[0][2]["velocity_history"]
    objects, scene, odom, _ = snapshot[0]
    snapshot[0] = acquired_scene(dict(objects, timestamp=1.4), scene, odom, 1400)
    message = card.next_command()
    assert message is not None and message["values"][0] > 0.
    assert message["obs_stamp_ms"] == 1400
