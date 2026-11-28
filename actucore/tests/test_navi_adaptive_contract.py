"""Exercise adaptive P gains through the card's emitted velocity contract."""

import time

import pytest

from navi_acquisition import acquisition
from test_navi_card import _card, _running_generic_card
from test_navi_policy import _detections, _obj, _solid_depth


def feed(card, distance, bearing=0.0):
    now = time.time()
    centre = 0.5 + bearing / 2.0
    card._objects = _detections(_obj(x=bearing,
                                    bbox=(centre - 0.1, 0.4, centre + 0.1, 0.6)))
    card._depth_map = _solid_depth(distance)
    card._depth_bands = {name: distance for name in ("left", "center", "right")}
    card._objects_ms = card._depth_ms = int(now * 1000)
    pair = acquisition(card._objects, {"map": card._depth_map, "frame_id": card._depth_ms},
                       card._objects_ms)
    card._objects, card._target_observation = pair.detections, pair
    card._last_tick = time.monotonic() - 0.1
    return card.next_command()


def test_enabled_adaptive_gain_is_reflected_in_emitted_commands_and_actual_readback():
    card = _card(adaptive_k_fwd=True, k_fwd=0.2, vx_max=0.3,
                 use_lateral=False, stop_distance_m=0.8, stop_tolerance_m=0.05)
    card._running = True
    card._state.target = "chair"
    for _ in range(18):
        command = feed(card, 1.0)
        if command is not None:
            assert command["schema"] == "motus.control/1"
            assert 0 <= command["values"][0] <= 0.3
            assert command["values"][1] == 0
    info = card.dispatch("navi", {"action": "info"})
    gain = info["last"]["k_fwd_effective"]
    assert info["config"]["adaptive_k_fwd"] is True
    assert info["config"]["k_fwd"] == 0.2
    assert 0.2 < gain <= 0.6
    assert gain == pytest.approx(card._last_decision.k_fwd_effective)
    assert command is not None and command["values"][0] > 0


def test_adaptive_mode_does_not_hide_the_reported_depth_bias_or_override_obstacle_stop():
    card = _card(adaptive_k_fwd=True, k_fwd=0.4, vx_max=0.3,
                 use_lateral=False, stop_distance_m=0.4, stop_tolerance_m=0.05,
                 obstacle_stop_m=0.6)
    card._running = True
    card._state.target = "chair"
    for _ in range(18):
        command = feed(card, 0.6)
        if command is not None:
            assert command["values"][:2] == [0.0, 0.0]
    info = card.dispatch("navi", {"action": "info"})
    assert info["config"]["obstacle_stop_m"] == 0.6
    assert info["config"]["arrival_distance_m"] == pytest.approx(0.45)
    assert info["last"]["distance_m"] == pytest.approx(0.6, abs=0.001)
    assert info["last"]["status"] != "arrived"
    assert any("0.6" in note and "0.45" in note for note in info["degraded"])


@pytest.mark.parametrize("legacy_adaptive_yaw", [None, False, True])
def test_default_gains_and_retired_canvas_values_reach_the_actual_command(legacy_adaptive_yaw):
    cfg = {"use_lateral": False, "vx_max": 0.3, "wz_max": 0.5}
    if legacy_adaptive_yaw is not None:
        cfg["adaptive_k_yaw"] = legacy_adaptive_yaw
    card = _card(**cfg)
    result = card.dispatch("navi", {
        "action": "config", "k_fwd": 0.1, "k_yaw": 10.0,
        "adaptive_k_fwd": True, "adaptive_k_yaw": True,
    })
    assert result["status"] == "configured"
    card._running = True
    card._state.target = "chair"
    for _ in range(15):
        command = feed(card, 2.0, bearing=0.1)
    info = card.dispatch("navi", {"action": "info"})
    assert info["config"]["k_fwd"] == 0.6
    assert info["config"]["adaptive_k_fwd"] is False
    assert info["last"]["k_fwd_effective"] == 0.6
    assert command is not None and command["values"][0] > 0
    assert -0.5 <= command["values"][5] < 0
    gain = info["last"]["k_yaw_effective"]
    assert gain == 0.6
    assert command["values"][5] == pytest.approx(-gain * info["last"]["bearing"])


def test_saved_legacy_yaw_flag_cannot_restore_scheduling_on_start():
    card = _running_generic_card(adaptive_k_yaw=True)
    try:
        card._state.target = "chair"
        for _ in range(15):
            command = feed(card, 2.0, bearing=0.1)
        assert command is not None
        assert card._last_decision.k_yaw_effective == 0.6
        assert command["values"][5] == pytest.approx(-0.6 * card._last_decision.bearing)
    finally:
        card._stop()


def test_default_forward_gain_stops_at_the_configured_arrival_threshold(monkeypatch):
    card = _card(use_lateral=False, stop_distance_m=0.8, stop_tolerance_m=0.05)
    card._running = True
    card._state.target = "chair"
    now = [123.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    emitted = []
    for _ in range(12):
        emitted.append(feed(card, 0.84))
        now[0] += 0.1
    zeros = [message for message in emitted
             if message is not None and message["values"] == [0.0] * 6]
    assert len(zeros) == 1
    assert card._last_decision.status == "arrived"
    assert emitted[-1] is None


def test_partial_device_geometry_combines_with_a_survey_in_the_same_body_frame():
    from plugins.navi import policy
    cfg = policy.Config(footprint={"front": 0., "rear": .58, "left": .20, "right": .24,
                                  "rotation_center": [-.12, .03], "source": "measured"})
    policy.adopt_limits(cfg, {"footprint": {"half_width": .18, "source": "estimate"}})
    assert cfg.body_extents == (0., .58)
    assert cfg.half_width_m == .24
    assert cfg.rotation_center == (-.12, -.03)
    assert cfg.footprint_source == "measured"
    assert cfg.body_sources["extents"] == "measured"


def test_driver_response_keeps_known_axes_and_unknown_measurements_visible(monkeypatch):
    from test_navi_card import _descriptor, _FakeNode
    card = _card(motion_braking=[.18, .15, .35])
    monkeypatch.setattr(card, "_open_publisher", lambda: setattr(card, "_node", _FakeNode({})))
    desc = _descriptor(response={"source": "vendor-spec", "acceleration": [.6, .4, .9],
                                 "startup_delay_s": .25})
    try:
        assert card._start({"control_interface": desc, "input_topics": ["/cam/objects", "/cam/depth"]})["state"] == "running"
        readback = card._info()["motion_response"]
        assert readback["acceleration"] == (.6, .4, .9)
        assert readback["braking"] == (.18, .15, .35)
        assert readback["sources"] == {"acceleration": "vendor-spec", "braking": "configuration",
                                        "startup_delay_s": "vendor-spec"}
        assert readback["tracking_residual"] is None
    finally:
        card._stop()
