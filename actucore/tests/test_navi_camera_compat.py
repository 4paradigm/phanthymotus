"""Existing aligned camera outputs remain usable without extra timing metadata."""

from copy import deepcopy

import pytest

from test_navi_timing import card_and_clock, depth_input, detector_input, scene


def registered_camera(card, detector_vendor, depth_vendor, *, distortion=(), change=None):
    objects, depth = card._binding["objects"], card._binding["depth_map"]
    calibration = dict(schema="motus.camera/1", id="front", width=640, height=480,
                       K=[420, 0, 320, 0, 420, 240, 0, 0, 1],
                       distortion_model="pinhole", D=list(distortion) if distortion is not None else None)
    declarations = {
        objects: dict(deepcopy(calibration), topic=objects, vendor=detector_vendor),
        depth: dict(deepcopy(calibration), topic=depth, vendor=depth_vendor),
    }
    if change:
        declarations[depth].update(change)
    card._adopt_camera(declarations, card._binding)


@pytest.mark.parametrize("detector_vendor,depth_vendor", [
    ({}, {}),
    ({"frame_id": "front_optical"}, {"frame_id": "front_optical"}),
    ({"frame_id": "front_optical", "timestamp_source": "driver_receive"},
     {"frame_id": "front_optical", "timestamp_source": "driver_receive"}),
    ({"frame_id": "front_optical", "clock_id": "rgb_driver"},
     {"frame_id": "front_optical", "clock_id": "depth_driver"}),
])
def test_aligned_hardware_depth_ranges_without_capture_clock(monkeypatch, detector_vendor, depth_vendor):
    card, _ = card_and_clock(monkeypatch, mapped=False, depth_topic="/front/hardware_depth")
    registered_camera(card, detector_vendor, depth_vendor)
    depth_input(card, 1_000_000_000, 3000)
    detector_input(card, 1_000_000_000)

    pair = scene(card).get("target_observation")
    assert pair is not None
    assert pair.capture_ms is None
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.)


@pytest.mark.parametrize("detector_distortion,depth_distortion", [
    (None, None), (None, []), ([], [0., 0., 0., 0., 0.]),
])
def test_rectified_hardware_depth_accepts_optional_zero_distortion(
        monkeypatch, detector_distortion, depth_distortion):
    card, _ = card_and_clock(monkeypatch, mapped=False, depth_topic="/front/hardware_depth")
    registered_camera(card, {}, {}, distortion=detector_distortion, change={"D": depth_distortion})
    depth_input(card, 1_000_000_000, 3000)
    detector_input(card, 1_000_000_000)

    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.)


@pytest.mark.parametrize("change", [
    {"id": "another_camera"},
    {"K": [420, 0, 240, 0, 420, 240, 0, 0, 1]},
    {"D": [.1, 0., 0., 0., 0.]},
    {"vendor": {"frame_id": "different_optical"}},
    {"roi": {"x": 20, "y": 0, "width": 600, "height": 480}},
])
def test_timing_compatibility_does_not_pair_conflicting_optics(monkeypatch, change):
    card, _ = card_and_clock(monkeypatch, mapped=False, depth_topic="/front/hardware_depth")
    registered_camera(card, {"frame_id": "front_optical"}, {"frame_id": "front_optical"}, change=change)
    depth_input(card, 1_000_000_000, 3000)
    detector_input(card, 1_000_000_000)

    assert card._list_visible_objects()["objects"][0]["distance_m"] is None
