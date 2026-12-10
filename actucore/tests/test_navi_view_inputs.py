"""RGB wiring and freshness of the Navi view across source and card restarts."""
import queue
from types import SimpleNamespace

import pytest

from test_navi_card import _FakeNode, _card
from plugins.navi import plugin as navi


@pytest.mark.parametrize("metadata,camera", [
    ({"input_bindings": [{"topic": "/studio/colour", "format": "image/jpeg"}]},
     "/studio/colour"),
    ({"camera_info": {"/studio/colour": {"format": "image/jpeg"}}},
     "/studio/colour"),
    ({}, "/rig/head"),
])
def test_view_binds_the_wired_camera_before_dds_discovery(metadata, camera):
    card = _card()
    node = _FakeNode()
    card._open_publisher = lambda: setattr(card, "_node", node)
    args = {"action": "start", "input_topics": [
        "/rig/head/objects", "/rig/head/depth", camera], **metadata}
    started = card.dispatch("navi", args)
    assert started["state"] == "running"
    assert started["inputs"]["image"] == camera
    assert not started["inputs"]["unknown"]

    [(msg_type, _, callback, qos)] = [
        sub for sub in node.subscription_details if sub[1] == camera]
    assert msg_type.__name__ == "CompressedImage"
    assert qos.reliability == "best_effort"
    card._view_queue = queue.Queue(maxsize=1)
    for data in (b"first jpeg", b"next jpeg"):
        callback(SimpleNamespace(data=data))
        card._view_next_at = 0.
        card._publish_view()
        assert card._view_queue.get_nowait()["jpeg"] == data


def test_interrupted_camera_drops_the_old_base_and_resumes(monkeypatch):
    card = _card()
    now = [100.]
    monkeypatch.setattr(navi.time, "time", lambda: now[0])
    card._view_queue = queue.Queue(maxsize=1)
    card._on_image(SimpleNamespace(data=b"first jpeg"))
    now[0] += (card._config.max_obs_age_ms + 1) / 1000
    card._publish_view()
    assert card._view_queue.get_nowait()["jpeg"] is None
    card._on_image(SimpleNamespace(data=b"next jpeg"))
    card._view_next_at = 0.
    card._publish_view()
    assert card._view_queue.get_nowait()["jpeg"] == b"next jpeg"


def test_restart_does_not_reuse_the_previous_camera_image():
    card = _card()
    card._open_publisher = lambda: setattr(card, "_node", _FakeNode())
    args = {"action": "start", "input_topics": ["/rig/head/objects", "/rig/head/depth"]}
    card.dispatch("navi", args)
    card._on_image(SimpleNamespace(data=b"previous session"))
    card.dispatch("navi", {"action": "stop"})
    card.dispatch("navi", args)
    assert card.dispatch("navi", {"action": "info"})["image_age_ms"] is None
    card._view_queue = queue.Queue(maxsize=1)
    card._publish_view()
    assert card._view_queue.get_nowait()["jpeg"] is None
