"""Full-frame camera resizing preserves registered target range."""

import json
from types import SimpleNamespace

import pytest

from test_navi_timing import card_and_clock, depth_input


def resized_camera(card, *, pixel_centers, conflict=None):
    objects, depth = card._binding["objects"], card._binding["depth_map"]
    small = dict(schema="motus.camera/1", id="front", width=640, height=480,
                 K=[420, 0, 320, 0, 420, 240, 0, 0, 1], distortion_model="pinhole", D=[],
                 vendor={"frame_id": "front_optical"})
    # Both full-frame conventions already occur in camera declarations. The
    # second is the same pixel-centre transform as HorizontalIntrinsics.for_width.
    principal = (640.5, 480.5) if pixel_centers else (640., 480.)
    large = dict(small, width=1280, height=960,
                 K=[840, 0, principal[0], 0, 840, principal[1], 0, 0, 1])
    if conflict == "horizontal_principal":
        large["K"][2] += 1.
    elif conflict == "vertical_principal":
        large["K"][5] += 1.
    elif conflict == "crop":
        large["crop"] = {"x": 20, "y": 0, "width": 1260, "height": 960}
    elif conflict == "frame":
        large["vendor"] = {"frame_id": "different_optical"}
    card._adopt_camera({objects: dict(large, topic=objects), depth: dict(small, topic=depth)}, card._binding)


def resized_observation(card):
    depth_input(card, 1_000_000_000, 3000)
    card._on_string("objects", SimpleNamespace(data=json.dumps({
        "timestamp": 1., "source_stamp_ns": 1_000_000_000, "source_frame_id": "front_optical",
        "objects": [{"name": "chair", "confidence": .99, "position": [0., 0.],
                     "bbox": [440, 240, 840, 720]}]})))
    return card._list_visible_objects()["objects"][0]["distance_m"]


@pytest.mark.parametrize("depth_topic", ["/front/hardware_depth", "/front/jpeg/visual_depth"],
                         ids=["hardware", "jpeg"])
@pytest.mark.parametrize("pixel_centers", [False, True], ids=["direct-scale", "pixel-centres"])
def test_full_frame_resize_keeps_registered_target_range(monkeypatch, depth_topic, pixel_centers):
    card, _ = card_and_clock(monkeypatch, mapped=False, depth_topic=depth_topic)
    resized_camera(card, pixel_centers=pixel_centers)

    assert resized_observation(card) == pytest.approx(3.)


@pytest.mark.parametrize("conflict", ["horizontal_principal", "vertical_principal", "crop", "frame"])
def test_pixel_center_resize_still_rejects_optical_conflicts(monkeypatch, conflict):
    card, _ = card_and_clock(monkeypatch, mapped=False, depth_topic="/front/hardware_depth")
    resized_camera(card, pixel_centers=True, conflict=conflict)

    assert resized_observation(card) is None
