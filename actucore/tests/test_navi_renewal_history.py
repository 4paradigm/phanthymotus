"""Unknown speed dates interrupt renewal evidence without crashing its timer."""
import pytest

from test_navi_dwa_publish import tracked_route_card


@pytest.mark.parametrize("missing_clock", ["packet_stamp", "speed_component"])
def test_receipt_feedback_with_unknown_date_rejects_then_recovers(monkeypatch, missing_clock):
    card, packets, clock, snapshot, feed = tracked_route_card(monkeypatch)
    work = card._scheduled_command
    original_deadline = work.expires_ms
    work.feedback_window_ms = 10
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
    count = len(packets)
    reasons = []
    recheck = card._recheck_dwa_motion

    def capture_rejection(*args, **kwargs):
        result = recheck(*args, **kwargs)
        reasons.append(kwargs["diagnostics"].get("reason"))
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", capture_rejection)
    card._dispatch_command()
    assert "no_feedback" in reasons
    assert len(packets) == count
    assert work.expires_ms == original_deadline

    # A later complete feedback window establishes a new proof. The unknown
    # record is still retained for history; it must not poison future windows.
    for stamp in range(1150, 1401, 50):
        feed(stamp, .1, frame=snapshot[0][1]["map"])
    assert history[1] in snapshot[0][2]["velocity_history"]
    card._dispatch_command()
    assert len(packets) == count + 1 and packets[-1]["values"][0] > 0.
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= original_deadline
    assert card._wire_dwa_origin.forward_check.motion_guard.trace.stopped
