"""A valid Driver may need several accepted packets to cross its gait deadband."""
import json
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from plugins.navi import motion, plugin, policy
from test_navi_card import _FakeNode, _descriptor


def ramp_descriptor(floor=.1):
    return _descriptor(limits={
        "lower": [-.3, 0., 0., 0., 0., -1.],
        "upper": [.3, 0., 0., 0., 0., 1.],
        "min_magnitude": [floor, 0., 0., 0., 0., 0.],
        "max_delta_per_step": [.03, 1e-6, 1e-6, 1e-6, 1e-6, .2],
        "zero_immediate": True,
    })


@pytest.mark.parametrize("refresh", [False, True], ids=["start", "live-floor-update"])
def test_legacy_driver_ramp_keeps_receiving_nonzero_targets(monkeypatch, refresh):
    clock = [1000]
    monkeypatch.setattr(plugin.time, "time", lambda: (clock[0] + .01) / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + .01) / 1000)
    packets = []
    card = plugin.NaviPlugin({}, executor=None)

    def open_publisher():
        card._node = _FakeNode({"/front/jpeg/visual_depth": ["sensor_msgs/msg/CompressedImage"]})
        card._publisher = SimpleNamespace(publish=lambda msg: packets.append(json.loads(msg.data)))

    monkeypatch.setattr(card, "_open_publisher", open_publisher)
    initial = ramp_descriptor(.02 if refresh else .1)
    try:
        result = card.dispatch("navi", {"action": "start", "control_interface": initial,
                                      "input_topics": ["/front/jpeg/objects", "/front/jpeg/visual_depth"]})
        assert result["state"] == "running", result
        assert card.dispatch("navi", {"action": "navigate_to", "target": "chair"})["state"] == "running"
        if refresh:
            result = card.dispatch("navi", {"action": "config", "control_interface": ramp_descriptor()})
            assert result.get("status") == "configured", result
        pixels = zlib.compress(np.full((480, 640), 3000, dtype="<u2").tobytes())
        for stamp in range(1000, 1800, 100):
            clock[0] = stamp
            card._on_depth_map(SimpleNamespace(data=pixels, header=SimpleNamespace(
                stamp=SimpleNamespace(sec=0, nanosec=0), frame_id="")))
            card._on_string("objects", SimpleNamespace(data=json.dumps({
                "timestamp": stamp / 1000, "objects": [{"name": "chair", "confidence": .99,
                "position": [0., 0.], "bbox": [220, 120, 420, 360]}]})))
            card._tick()
            card._dispatch_command()
        assert len(packets) == 8
        assert all(.1 <= packet["values"][0] <= .3 for packet in packets)
        assert all(not any(packet["values"][1:]) for packet in packets)
        assert not card._last_error
    finally:
        card._stop()


def transition_descriptor(*, zero_immediate=True):
    return _descriptor(limits={
        "lower": [-.6, 0., 0., 0., 0., -1.],
        "upper": [.6, 0., 0., 0., 0., 1.],
        "min_magnitude": [.1, 0., 0., 0., 0., .1],
        "max_delta_per_step": [.15, 1e-6, 1e-6, 1e-6, 1e-6, .1],
        "zero_immediate": zero_immediate,
    })


@pytest.mark.parametrize("next_bearing", [0., .2], ids=["straighten", "reverse-yaw"])
@pytest.mark.parametrize("zero_immediate", [True, False], ids=["immediate-zero", "ramped-zero"])
def test_moving_yaw_transition_keeps_forward_publication(monkeypatch, next_bearing, zero_immediate):
    clock = [1000]
    monkeypatch.setattr(plugin.time, "time", lambda: (clock[0] + .01) / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + .01) / 1000)
    packets = []
    card = plugin.NaviPlugin({}, executor=None)
    monkeypatch.setattr(card, "_post_acp", lambda *args: None)

    def open_publisher():
        card._node = _FakeNode({"/front/jpeg/visual_depth": ["sensor_msgs/msg/CompressedImage"]})
        card._publisher = SimpleNamespace(publish=lambda msg: packets.append(json.loads(msg.data)))

    monkeypatch.setattr(card, "_open_publisher", open_publisher)
    try:
        result = card.dispatch("navi", {"action": "start", "control_interface": transition_descriptor(
            zero_immediate=zero_immediate), "input_topics": ["/front/jpeg/objects", "/front/jpeg/visual_depth"]})
        assert result["state"] == "running", result
        assert card.dispatch("navi", {"action": "navigate_to", "target": "chair"})["state"] == "running"
        pixels = zlib.compress(np.full((480, 640), 3000, dtype="<u2").tobytes())
        for index, bearing in enumerate([-.2] * 8 + [next_bearing] * 8):
            stamp = clock[0] = 1000 + index * 100
            card._on_depth_map(SimpleNamespace(data=pixels, header=SimpleNamespace(
                stamp=SimpleNamespace(sec=0, nanosec=0), frame_id="")))
            card._on_string("objects", SimpleNamespace(data=json.dumps({
                "timestamp": stamp / 1000, "objects": [{"name": "chair", "confidence": .99,
                "position": [bearing, 0.], "bbox": [int(220 + bearing * 320), 120,
                                                    int(420 + bearing * 320), 360]}]})))
            card._tick()
            card._dispatch_command()
        # A true zero yaw belongs to that axis. For a nonzero reversal the
        # Driver may cross its deadband internally without cancelling vx.
        assert len(packets) == 16
        assert all(packet["values"][0] > 0. for packet in packets)
        assert packets[7]["values"][5] > 0.
        if next_bearing == 0.:
            assert packets[-1]["values"][5] == 0.
        else:
            assert packets[-1]["values"][5] < 0.
        assert not card._last_error
    finally:
        card._stop()


def test_explicit_axis_zero_does_not_become_a_residual_command():
    # Keep the same target meaning as an all-zero packet. The sink decides
    # whether each requested zero is immediate or follows its own step ramp.
    assert motion.packet_command((.5, 0., 0.), (.3, .2, -.4), (.15, .1, .1)) == pytest.approx((.45, 0., 0.))


@pytest.mark.parametrize("blocked", [False, True], ids=["clear", "occupied"])
def test_planner_and_publication_keep_the_same_executable_transition(blocked):
    from test_navi_dwa import _grid, _run

    card = plugin.NaviPlugin({}, executor=None)
    card._descriptor = transition_descriptor()
    policy.adopt_limits(card._config, card._descriptor)
    previous = (.3, 0., .15)
    choice = _run(((0., 0.), (1.6, 0.)), grid=_grid(obstacles=[(.3, 0.)] if blocked else ()),
                  measured=previous, previous=previous, floors=(.1, 0., .1, .1),
                  command_step=card._config.command_step, follow_published=True)
    if blocked:
        assert choice is None
        return
    assert choice is not None and choice.check.accepted
    vx, vy, yaw = choice.command
    assert vx > 0. and vy == yaw == 0.
    assert card._shape_command([vx, vy, 0., 0., 0., yaw], previous) == [vx, vy, 0., 0., 0., yaw]
