import queue
from threading import Event

import pytest
import vision_stubs  # noqa: F401
from plugins.frame_pacing import LatestFrame, paced_rgb


def test_opt_in(monkeypatch):
    topic = "/agibot_a3/camera_chest_front_d457_rgb"
    monkeypatch.delenv("MOTUS_A3_PACED_RGB", raising=False)
    assert not paced_rgb(topic, 24)
    monkeypatch.setenv("MOTUS_A3_PACED_RGB", "1")
    assert paced_rgb(topic, 24) and paced_rgb(topic, 16)
    assert not paced_rgb(topic, 3) and not paced_rgb("/cam", 24)


def test_cooldown_keeps_only_newest_and_preserves_timestamp():
    clock = [1.]
    slot = LatestFrame(.05, clock=lambda: clock[0])
    stop = Event()
    def wake(left):
        slot.offer((b"new", 29), clock[0]+left/2)
        clock[0] += left
    stop.wait = wake
    slot.offer((b"first", 11), 1.)
    assert slot.take(stop) == (b"first", 11)
    clock[0] += .03
    slot.offer((b"early", 21), clock[0])
    assert slot.take(stop) == (b"new", 29)
    assert slot.replaced == 1 and clock[0] >= 1.05
    assert slot.pending.empty()


def test_stop_and_stale():
    slot = LatestFrame(.05, clock=lambda: 1.)
    stop = Event()
    slot.offer("old", .9)
    with pytest.raises(queue.Empty):
        slot.take(stop)
    assert slot.expired == 1
    slot.offer("fresh", 1.)
    stop.set()
    with pytest.raises(queue.Empty):
        slot.take(stop)
