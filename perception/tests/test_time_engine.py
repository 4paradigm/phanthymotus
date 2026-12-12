import json
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins import time_engine


def _timestamp(value):
    return datetime.fromisoformat(value).timestamp()


def test_daily_dst_gap_and_repeated_hour():
    zone = time_engine._zone("America/New_York")
    # March 10 had no 02:30. November 3 had two 01:30s, use the first.
    assert time_engine._next_daily("02:30", zone, _timestamp("2024-03-10T00:00:00-05:00")) == (
        _timestamp("2024-03-11T02:30:00-04:00")
    )
    assert time_engine._next_daily("01:30", zone, _timestamp("2024-11-03T00:00:00-04:00")) == (
        _timestamp("2024-11-03T01:30:00-04:00")
    )
    assert time_engine._next_daily("01:30", zone, _timestamp("2024-11-03T01:45:00-04:00")) == (
        _timestamp("2024-11-04T01:30:00-05:00")
    )


def test_interval_uses_monotonic_time_and_skips_missed_periods():
    card = time_engine.TimeEnginePlugin({})
    events = []
    card._publish = lambda payload: events.append(json.loads(payload))
    card._timers["interval-id"] = time_engine._Timer("interval", "sample", 100, interval=10)
    card._fire_due(wall=99999, monotonic=99)
    assert events == []
    card._fire_due(wall=400, monotonic=132)
    assert len(events) == 1
    assert events[0]["scheduled_at_unix_s"] == 368
    assert card._timers["interval-id"].deadline == 140
    card._fire_due(wall=410, monotonic=140)
    assert len(events) == 2


def test_once_event_start_cancel_stop_and_restart(monkeypatch):
    events = []
    received = threading.Event()
    destroyed = []

    def publish(message):
        events.append(json.loads(message.data))
        received.set()

    def create_publisher(message_type, topic, depth):
        assert topic == time_engine.TOPIC
        return SimpleNamespace(publish=publish)

    def create_node(name):
        return SimpleNamespace(create_publisher=create_publisher,
                               destroy_node=lambda: destroyed.append(name))

    monkeypatch.setattr(time_engine, "_dependencies", lambda: (create_node, SimpleNamespace))
    card = time_engine.TimeEnginePlugin({})
    assert card.dispatch("now", {})["local_time"].endswith("+08:00")
    assert not card.dispatch("now", {"timezone": "unknown/zone"})["ok"]
    assert not card.dispatch("schedule_interval", {"interval_s": 10})["ok"]
    try:
        assert card.dispatch("start", {})["state"] == "running"
        assert not card.dispatch("schedule_once", {"at": "2099-01-01T00:00:00"})["ok"]
        interval = card.dispatch("schedule_interval", {"interval_s": 3600})
        assert card.dispatch("cancel_timer", {"timer_id": interval["timer_id"]})["removed"]
        assert not card.dispatch("cancel_timer", {"timer_id": interval["timer_id"]})["removed"]

        at = datetime.now(timezone.utc) + timedelta(seconds=0.15)
        once = card.dispatch("schedule_once", {"at": at.isoformat(), "label": "remind"})
        assert received.wait(timeout=3)
        assert events[0]["event"] == "timer_due"
        assert events[0]["timer_id"] == once["timer_id"]
        assert events[0]["label"] == "remind"
        assert card.dispatch("list_timers", {})["timers"] == []

        assert card.dispatch("schedule_daily", {"local_time": "08:00"})["ok"]
        assert card.dispatch("stop", {})["state"] == "idle"
        assert destroyed == ["time_engine"]
        card.dispatch("start", {})
        assert card.dispatch("list_timers", {})["timers"] == []
    finally:
        card.shutdown()
    assert destroyed == ["time_engine", "time_engine"]
