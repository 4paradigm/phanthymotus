"""Exercise on-demand localisation through the same calls the canvas sends."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from plugins import button_locator as locator
from vision_stubs import _FakeCompressedImage, _FakeExecutor


@pytest.fixture
def card(tmp_path):
    cfg = {"template_dir": str(tmp_path / "templates"), "image_roots": [str(tmp_path)]}
    executor = _FakeExecutor()
    plugin = locator.ButtonLocatorPlugin(cfg, executor)

    def call(action, **params):
        args = {"action": action, "_trace_id": "probe", "instance_id": "wrist",
                "camera_info": {}, "input_bindings": [], "input_topics": [], **params}
        result = plugin.dispatch("button_locator", args)
        json.dumps(result, allow_nan=False)
        return result

    yield call, executor
    plugin.shutdown()


def _photo(root, image):
    path = str(root / "frame.png")
    assert cv2.imwrite(path, image)
    return path


W, H = 360, 280
OFFSET = (42, 68)
KEY = (39, 54)


def _remote(symmetric=False):
    pattern = np.full((129, 79), 155, np.uint8)
    cv2.rectangle(pattern, (7, 27), (71, 123), 33, -1)
    cv2.rectangle(pattern, (12, 32), (66, 118), 85, 2)
    cv2.circle(pattern, (39, 16), 13, 26, 5)
    for ch, y in (("A", KEY[1]), ("B", 96)):
        cv2.circle(pattern, (39, y), 16, 235, -1)
        cv2.putText(pattern, ch, (31, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 10, 2)
    if symmetric:
        pattern[65:] = pattern[:64][::-1, ::-1]
    return pattern


def _scene(pattern, angle, scale, centre=(238, 130)):
    h, w = pattern.shape
    origin = ((w - 1) / 2, (h - 1) / 2)
    transform = cv2.getRotationMatrix2D(origin, angle, scale)
    transform[:, 2] += np.subtract(centre, origin)
    image = cv2.warpAffine(pattern, transform, (W, H), borderValue=155)
    return image, transform @ [*KEY, 1]


def _reference(symmetric=False):
    pattern = _remote(symmetric)
    image = np.full((H, W), 155, np.uint8)
    x, y = OFFSET
    h, w = pattern.shape
    image[y:y + h, x:x + w] = pattern
    return image, {"template_name": "fob_A-1", "roi": [x / W, y / H, (x + w) / W, (y + h) / H],
                   "target_point": [(x + KEY[0]) / W, (y + KEY[1]) / H], "button_radius_px": 16}


def _enroll(call, root, symmetric=False):
    image, params = _reference(symmetric)
    enrolled = call("enroll_by_photo", image_path=_photo(root, image), **params)
    assert enrolled["ok"] and enrolled["target_rel_xy"] == list(KEY)
    return enrolled["template_name"]


@pytest.mark.parametrize("angle", [0, 37, 125, 215, 310])
@pytest.mark.parametrize("scale", [0.95, 1.05])
def test_rotated_key_fob_maps_a_not_b(card, tmp_path, angle, scale):
    call, _ = card
    name = _enroll(call, tmp_path)
    image, target = _scene(_remote(), angle, scale)
    result = call("locate_by_photo", image_path=_photo(tmp_path, image), template_name=name)
    assert result["ok"] and result["found"], result
    assert result["template_name"] == name and result["method"] == "template"
    assert result["ambiguity_margin"] >= 0.05 and result["confidence"] >= 0.55
    assert abs((result["angle_deg"] - angle + 180) % 360 - 180) <= 2
    assert result["radius_px"] == pytest.approx(16 * result["scale"])
    assert result["image_size"] == [W, H]
    assert math.dist(result["pixel"], target) < 2.5
    # Exact inverse used in TRON2 pick_place/geometry.py, including the last pixel clamp.
    restored = [min(round((p + 1) * n / 2), n - 1)
                for p, n in zip(result["point_norm_pm1"], (W, H))]
    assert math.dist(restored, target) < 2.5
    # pixel has only two decimals: e.g. 246.5044 displays as 246.50. Do not round it twice.
    unrounded = [(p + 1) * n / 2 for p, n in zip(result["point_norm_pm1"], (W, H))]
    assert unrounded == pytest.approx(result["pixel"], abs=0.0051)
    x, y = result["point_norm_01"]
    assert (x * W, y * H) == pytest.approx(result["pixel"], abs=0.006)
    left, top, right, bottom = result["bbox_norm_01"]
    assert 0 <= left < x < right <= 1 and 0 <= top < y < bottom <= 1


def test_driver_rounding_uses_the_subpixel_position_not_the_display_value():
    result = locator._point(246.5044, 279.8, 12, 0.9, W, H)
    assert result["pixel"] == [246.5, 279.8]
    assert result["point_norm_pm1"] == [round(2 * p / n - 1, 6)
                                       for p, n in ((246.5044, W), (279.8, H))]
    assert [min(round((p + 1) * n / 2), n - 1)
            for p, n in zip(result["point_norm_pm1"], (W, H))] == [247, 279]


@pytest.mark.parametrize("scale", [0.92, 1.08])
def test_tight_search_roi_at_scale_limits(card, tmp_path, scale):
    call, _ = card
    name = _enroll(call, tmp_path)
    image = np.full((H, W), 155, np.uint8)
    resized = cv2.resize(_remote(), None, fx=scale, fy=scale)
    h, w = resized.shape
    image[50:50 + h, 90:90 + w] = resized
    result = call("locate_by_photo", image_path=_photo(tmp_path, image), template_name=name,
                  roi=[90 / W, 50 / H, (90 + w) / W, (50 + h) / H])
    assert result["found"] and result["scale"] == scale
    assert math.dist(result["pixel"], [90 + scale * KEY[0], 50 + scale * KEY[1]]) < 2.5


def test_symmetric_fob_abstains_instead_of_selecting_the_opposite_key(card, tmp_path):
    call, _ = card
    name = _enroll(call, tmp_path, symmetric=True)
    image, _ = _scene(_remote(symmetric=True), 37, 1.0)
    path = _photo(tmp_path, image)
    result = call("locate_by_photo", template_name=name, image_path=path)
    assert result["ok"] and not result["found"] and result["reason"] == "ambiguous_orientation"
    assert result["ambiguity_margin"] < 0.05 and "point_norm_pm1" not in result
    assert call("locate_by_photo", template_name=name, image_path=path,
                require_unambiguous=False)["found"]


def test_template_rejects_blank_and_unrelated_background(card, tmp_path):
    call, _ = card
    name = _enroll(call, tmp_path)
    noise = np.random.default_rng(42).integers(0, 256, (H, W), np.uint8)
    for image in (np.zeros_like(noise), noise):
        result = call("locate_by_photo", image_path=_photo(tmp_path, image), template_name=name)
        assert result["ok"] and not result["found"] and result["reason"] == "low_confidence"
        assert result["best_score"] < 0.55 and "pixel" not in result


CENTRES = {"top_left": (100, 70), "top_right": (250, 70), "center": (175, 140),
           "brightest": (100, 210), "darkest": (250, 210)}


def _buttons_scene():
    image = np.full((H, W), 115, np.uint8)
    for centre, value in zip(CENTRES.values(), (213, 31, 192, 251, 5)):
        cv2.circle(image, centre, 16, value, -1, cv2.LINE_AA)
    cv2.circle(image, (19, 19), 14, 255, -1)  # outside ROI
    cv2.line(image, (130, 100), (220, 100), 255, 4)
    cv2.circle(image, (175, 119), 2, 255, -1)
    return image


@pytest.mark.parametrize("hint, target", CENTRES.items())
def test_both_polarities_and_hints_use_full_image_coordinates(card, tmp_path, hint, target):
    call, _ = card
    result = call("locate_by_photo", image_path=_photo(tmp_path, _buttons_scene()),
                  button_hint=hint, roi=[60 / W, 30 / H, 290 / W, 250 / H])
    assert result["ok"] and result["found"] and result["method"] == "zeroshot"
    assert result["button_hint"] == hint and result["image_size"] == [W, H]
    assert math.dist(result["pixel"], target) < 1.5
    assert result["candidates"][0]["pixel"] == result["pixel"]
    assert len(result["candidates"]) == len(CENTRES)
    assert result["radius_px"] == pytest.approx(16, abs=2)


def test_no_button_and_candidate_limit(card, tmp_path):
    call, _ = card
    image = np.zeros((H, W), np.uint8)
    cv2.line(image, (10, 10), (300, 10), 240, 6)
    cv2.circle(image, (120, 50), 2, 255, -1)
    result = call("locate_by_photo", image_path=_photo(tmp_path, image))
    assert result["ok"] and not result["found"] and result["reason"] == "no_candidate"
    assert result["candidates"] == []
    for x in range(35, 350, 70):
        for y in range(80, 250, 70):
            cv2.circle(image, (x, y), 12, 250, -1)
    result = call("locate_by_photo", image_path=_photo(tmp_path, image))
    assert result["button_hint"] == "center" and len(result["candidates"]) == 8


@pytest.mark.parametrize("changes", [
    {"template_name": "../escape"}, {"template_name": "a" * 65}, {"template_name": "a.png"},
    {"roi": [0, 0, 0.01, 0.01]}, {"roi": [-1, 0, 1, 1]}, {"roi": [0, 0, 1]},
    {"roi": [0.6, 0, 0.5, 1]}, {"target_point": [OFFSET[0] / W, 0.5]},
    {"target_point": [0.8, 0.5]}, {"target_point": [0.2, float("nan")]},
    {"button_radius_px": -5},
])
def test_invalid_enrollment_never_writes(card, tmp_path, changes):
    call, _ = card
    image, params = _reference()
    result = call("enroll_by_photo", image_path=_photo(tmp_path, image), **{**params, **changes})
    assert not result["ok"] and result["reason"] == "bad_input"
    assert not (tmp_path / "templates").exists()


@pytest.mark.parametrize("changes", [
    {"template_name": "../escape"}, {"min_radius_px": 2}, {"max_radius_px": 401},
    {"min_radius_px": 12, "max_radius_px": 9}, {"min_confidence": 1}, {"button_hint": "near"},
    {"require_unambiguous": "false"}, {"roi": [0, 0, True, 1]}, {"image_base64": "unused"},
])
def test_invalid_locate_arguments_are_not_misses(card, tmp_path, changes):
    call, _ = card
    result = call("locate_by_photo", image_path=_photo(tmp_path, _remote()), **changes)
    assert not result["ok"] and result["reason"] == "bad_input"


def test_confined_paths_byte_and_pixel_limits(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    outside = _photo(tmp_path, _remote())
    link = root / "outside.png"
    link.symlink_to(outside)
    local = _photo(root, _remote())
    for path, cfg in [(outside, {}), (str(link), {}), (local, {"max_image_bytes": 50}),
                      (local, {"max_image_pixels": 100})]:
        plugin = locator.ButtonLocatorPlugin({"image_roots": [str(root)], **cfg}, _FakeExecutor())
        result = plugin.dispatch("locate_by_photo", {"image_path": path})
        assert not result["ok"] and result["reason"] == "bad_input"
        assert not plugin.dispatch("config", {"image_roots": ["/"]})["ok"]


@pytest.mark.parametrize("extension", [".jpg", ".webp", ".tiff", ".bmp", ".png"])
def test_oversize_header_stops_before_opencv_decodes(monkeypatch, extension):
    image = _remote()
    data = cv2.imencode(extension, image)[1].tobytes()
    monkeypatch.setattr(cv2, "imdecode", lambda *_: pytest.fail("decoded oversized image"))
    with pytest.raises(locator.BadInput, match="max_image_pixels"):
        locator._decode(data, image.size - 1)


def test_pillow_bomb_guard_returns_bad_input(card, tmp_path, monkeypatch):
    call, _ = card
    monkeypatch.setattr(locator.Image, "MAX_IMAGE_PIXELS", 100)
    result = call("locate_by_photo", image_path=_photo(tmp_path, _remote()))
    assert not result["ok"] and result["reason"] == "bad_input"


def test_search_limit_applies_to_cropped_area_in_both_modes(card, tmp_path):
    call, _ = card
    name = _enroll(call, tmp_path)
    path = _photo(tmp_path, np.zeros((2000, 2001), np.uint8))
    for params in ({}, {"template_name": name}):
        result = call("locate_by_photo", image_path=path, **params)
        assert not result["ok"] and "max_search_pixels" in result["detail"]
        assert "roi" in result["detail"]
        clipped = call("locate_by_photo", image_path=path, roi=[0, 0, 2000 / 2001, 1], **params)
        assert clipped["ok"] and not clipped["found"]


def test_locate_requests_share_one_lock_across_cameras(card, tmp_path, monkeypatch):
    call, _ = card
    path = _photo(tmp_path, _remote())
    entered, release, second = Event(), Event(), Event()

    def locate(*args):
        if entered.is_set():
            second.set()
        else:
            entered.set()
            assert release.wait(5)
        return {"ok": True}

    monkeypatch.setattr(locator, "_locate", locate)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(call, "locate_by_photo", image_path=path)
        try:
            assert entered.wait(5)
            other = pool.submit(call, "locate_by_photo", image_path=path, instance_id="other")
            assert not second.wait(0.1)
        finally:
            release.set()
        assert first.result()["ok"] and other.result()["ok"] and second.is_set()


@pytest.mark.parametrize("blank", [None, ""])
def test_blank_canvas_fields_use_defaults(card, tmp_path, blank):
    call, _ = card
    path = _photo(tmp_path, _buttons_scene())
    result = call("locate_by_photo", image_path=path, template_name=blank, roi=None,
                  button_hint=blank, min_confidence=None, require_unambiguous=None)
    assert result["found"] and result["method"] == "zeroshot" and result["button_hint"] == "center"
    image, params = _reference()
    params["button_radius_px"] = None
    assert call("enroll_by_photo", image_path=_photo(tmp_path, image), **params)["ok"]


@pytest.mark.parametrize("topics", [["/wrist", "/other"], ["/other"], [None], "/wrist"])
def test_conflicting_or_invalid_camera_topics_do_not_start(card, topics):
    call, executor = card
    result = call("start", input_topic="/wrist", input_topics=topics)
    assert not result["ok"] and "input_topics" in result["detail"]
    assert not executor.nodes


def test_template_files_limit_overwrite_and_removal(card, tmp_path):
    call, _ = card
    image, args = _reference()
    args["image_path"] = _photo(tmp_path, image)
    for i in range(32):
        args["template_name"] = f"key_{i}"
        assert call("enroll_by_photo", **args)["ok"]
    assert call("enroll_by_photo", **args)["ok"]  # replacing a key uses no new slot
    assert not call("enroll_by_photo", **{**args, "template_name": "extra"})["ok"]
    assert call("list_templates")["count"] == 32
    directory = tmp_path / "templates"
    assert len(list(directory.iterdir())) == 64
    assert (directory / "key_0.png").is_file() and (directory / "key_0.json").is_file()
    assert not call("delete_template", template_name="../key_0")["ok"]
    assert call("delete_template", template_name="key_0")["deleted"]
    assert "key_0" not in call("list_templates")["templates"]
    assert not list(directory.glob("key_0.*"))


def test_inconsistent_template_pair_cannot_return_a_position(card, tmp_path):
    call, _ = card
    name = _enroll(call, tmp_path)
    (tmp_path / "templates" / (name + ".png")).write_bytes(b"interrupted replacement")
    result = call("locate_by_photo", template_name=name, image_path=_photo(tmp_path, _remote()))
    assert not result["ok"] and "pixel" not in result


def test_camera_enroll_locate_expiry_and_independent_lifecycle(card, monkeypatch):
    call, executor = card
    now = 1.0
    monkeypatch.setattr(locator, "time", SimpleNamespace(monotonic=lambda: now))
    cfg = call("config", input_topic="/wrist", window_s=0.75)
    assert cfg["status"] == "configured" and cfg["config"] == {"window_s": 0.75}
    assert not executor.nodes
    started = call("start", input_topics=["/wrist"])
    assert started["state"] == "running" and started["topic_in"][0]["topic"] == "/wrist"
    call("start", input_topic="/wrist", input_topics=["/wrist", "/wrist"])
    node, = executor.nodes
    sub, = node.subscriptions
    assert sub.topic == "/wrist" and sub.qos is locator.CAMERA_QOS
    assert not node.publishers and call("locate_by_stream")["reason"] == "no_frames"
    assert call("start", instance_id="photo")["state"] == "running"
    assert call("locate_by_stream", instance_id="photo")["reason"] == "no_input_topic"
    assert set(call("info")["instances"]) == {"wrist", "photo"}
    assert call("info")["config"] == {"window_s": 0.75}

    def push(image):
        data = cv2.imencode(".jpg", image)[1].tobytes()
        sub.callback(_FakeCompressedImage(data))
        return data

    reference, args = _reference()
    push(reference)
    assert call("enroll_by_stream", **args)["ok"]
    push(np.zeros((H, W), np.uint8))
    image, target = _scene(_remote(), 215, 1.05)
    newest = push(image)
    assert node._frame == (now, newest)
    result = call("locate_by_stream", template_name=args["template_name"],
                  window_s=0.5, roi=[0.3, 0.05, 0.98, 0.95])
    assert result["found"] and math.dist(result["pixel"], target) < 2.5
    now += 0.6
    assert call("locate_by_stream", window_s=0.5)["reason"] == "no_frames"
    assert node.latest(0.75) == newest  # A shorter per-call window does not discard a fresh frame.
    now += 0.2
    assert call("locate_by_stream", window_s=None)["reason"] == "no_frames"
    assert node._frame is None
    push(image)
    assert call("stop")["state"] == call("stop")["state"] == "idle"
    assert node.destroyed and node._frame is None and len(executor.nodes) == 1
    assert call("info", instance_id="photo")["state"] == "running"
