"""Verify the JPEG and the coordinates a model actually reads from its rulers."""

import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from vision_stubs import _FakeCompressedImage, _FakeExecutor
from plugins import visual_grid as grid


@pytest.fixture
def card(tmp_path):
    executor = _FakeExecutor()
    plugin = grid.VisualGridPlugin({"image_roots": [str(tmp_path)]}, executor)

    def call(action, **params):
        return plugin.dispatch("visual_grid", {"action": action, "_trace_id": "grid",
                                               "input_bindings": [], "camera_info": {}, **params})

    yield call, executor
    plugin.shutdown()


def _photo(root, w=848, h=480):
    path = str(root / "scene.png")
    scene = np.zeros((h, w, 3), np.uint8)
    scene[:, w // 2:] = 255
    assert cv2.imwrite(path, scene)
    return path


def _jpeg(result):
    assert result["ok"], result.get("detail")
    item, = result["_mcp_images"]
    assert item["mimeType"] == "image/jpeg"
    raw = base64.b64decode(item["data"], validate=True)
    assert raw[:2].hex() == "ffd8" and raw[-2:].hex() == "ffd9"
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert list(image.shape[1::-1]) == result["rendered_size"]
    return image


def test_full_frame_default_rulers_and_contrast(card, tmp_path):
    call, executor = card
    result = call("capture_by_photo", image_path=_photo(tmp_path), roi=None, coord_mode="")
    image = _jpeg(result)
    assert not executor.nodes
    assert result["image_size"] == [848, 480] and result["crop_pixels"] == [0, 0, 848, 480]
    assert result["roi_norm_01"] == [0, 0, 1, 1] and result["roi_pm1"] == [-1, -1, 1, 1]
    assert result["coord_mode"] == "pm1" and result["step"] == 0.25 and result["scale"] == 1
    assert "point_x" in result["usage_hint"] and "point_y" in result["usage_hint"]
    h, w = image.shape[:2]
    top, left = h - 480, w - 848
    assert top > 0 and left > 0
    assert image[:top, left:].max() > 150 and image[top:, :left].max() > 150
    # At -0.75 and 0.5 the light core and dark stroke survive JPEG on opposite backgrounds.
    row = image[top + 30, left:]
    assert row[106].mean() > row[116].mean() + 70
    assert row[635].mean() < row[645].mean() - 70


@pytest.mark.parametrize("mode", ["pm1", "norm01", "pixel"])
def test_drawn_ticks_project_back_to_full_image(card, tmp_path, monkeypatch, mode):
    call, _ = card
    labels, positions = [[], []], [[], []]
    put_text, line = cv2.putText, cv2.line

    def record_label(image, text, origin, font, size, colour, *args):
        if text not in ("X", "Y"):
            axis = 0 if origin[1] < grid._TOP else 1
            (tw, th), _ = cv2.getTextSize(text, font, size, 1)
            start, end = ((origin[0], origin[0] + tw) if axis == 0 else (origin[1] - th, origin[1]))
            assert not labels[axis] or start > labels[axis][-1][1]
            labels[axis].append((text, end))
        return put_text(image, text, origin, font, size, colour, *args)

    def record_line(image, start, end, colour, thickness):
        if colour != grid._DARK:
            axis = 0 if start[0] == end[0] else 1
            zero_axis = mode == "pm1" and labels[axis][-1][0] == "0"
            assert thickness == (2 if zero_axis else 1)
            positions[axis].append(end[axis])
        return line(image, start, end, colour, thickness)

    monkeypatch.setattr(cv2, "putText", record_label)
    monkeypatch.setattr(cv2, "line", record_line)
    roi = [0.193, 0.317, 0.551, 0.76]
    result = call("capture_by_photo", image_path=_photo(tmp_path, 643, 479), roi=roi,
                  coord_mode=mode, grid_lines=16)
    _jpeg(result)
    if mode == "pm1":
        assert {"-0.1", "0", "+0.1"} <= {text for text, _ in labels[1]}
    crop = [124, 152, 354, 364]
    assert result["crop_pixels"] == crop and result["coord_mode"] == mode
    norm = [u / n for u, n in zip(crop, (643, 479, 643, 479))]
    assert result["roi_norm_01"] == pytest.approx(norm, abs=1e-6)
    assert result["roi_pm1"] == pytest.approx([2 * x - 1 for x in norm], abs=1e-6)
    assert result["scale"] == pytest.approx(768 / 230)
    for axis, (n, border) in enumerate(((643, grid._LEFT), (479, grid._TOP))):
        assert len(labels[axis]) == len(positions[axis]) >= 3
        scale = (result["rendered_size"][axis] - border) / (crop[axis + 2] - crop[axis])
        for (text, _), pos in zip(labels[axis], positions[axis]):
            value = float(text)
            original = {"pixel": value, "norm01": value * n, "pm1": (value + 1) * n / 2}[mode]
            expected = (original - crop[axis] + 0.5) * scale - 0.5
            assert pos - border == pytest.approx(expected, abs=0.500001)
            assert value / result["step"] == pytest.approx(round(value / result["step"]))


@pytest.mark.parametrize("mode,count,step", [("pm1", 4, 0.5), ("pm1", 8, 0.25),
                                              ("norm01", 8, 0.1), ("pixel", 8, 100)])
def test_readable_step_follows_density(card, tmp_path, mode, count, step):
    call, _ = card
    result = call("capture_by_photo", image_path=_photo(tmp_path),
                  coord_mode=mode, grid_lines=count)
    assert result["step"] == step


def test_small_roi_zoom_cap_and_large_frame_bound(card, tmp_path):
    call, _ = card
    path = _photo(tmp_path, 2000, 1000)
    result = call("capture_by_photo", image_path=path, roi=[0.35, 0.18, 0.37, 0.20])
    assert result["crop_pixels"] == [700, 180, 740, 200] and result["scale"] == 4
    assert _jpeg(result).shape[:2] == (80 + grid._TOP, 160 + grid._LEFT)
    large = call("capture_by_photo", image_path=path)
    assert _jpeg(large).shape[:2] == (640 + grid._TOP, 1280 + grid._LEFT)
    zoom = call("capture_by_photo", image_path=path, roi=[0, 0, 0.1, 0.1], upscale_max_px=320)
    assert zoom["scale"] == 1.6 and _jpeg(zoom).shape[1] == 320 + grid._LEFT


@pytest.mark.parametrize("params", [
    {"roi": [0, 0, 1]}, {"roi": [0, 0, 0.019, 1]}, {"roi": [0, 0.5, 1, 0.51]},
    {"roi": [0.6, 0, 0.5, 1]}, {"roi": [-0.1, 0, 1, 1]}, {"roi": [0, False, 1, 1]},
    {"roi": [0, 0, 1, float("nan")]}, {"coord_mode": "relative"}, {"coord_mode": []},
    {"grid_lines": 3}, {"grid_lines": 17}, {"grid_lines": 8.0}, {"upscale_max_px": 319},
    {"upscale_max_px": 1281}, {"upscale_max_px": True}, {"window_s": 0.5},
    {"image_roots": ["/"]}, {"image_base64": "not accepted"},
])
def test_invalid_capture_controls_are_rejected(card, tmp_path, params):
    call, _ = card
    result = call("capture_by_photo", image_path=_photo(tmp_path), **params)
    assert result["reason"] == "bad_input" and "_mcp_images" not in result


def test_photo_confined_to_roots_and_checked_before_decode(tmp_path, monkeypatch):
    root = tmp_path / "images"
    root.mkdir()
    outside = _photo(tmp_path)
    link = root / "link.png"
    link.symlink_to(outside)
    local = _photo(root)
    monkeypatch.setattr(cv2, "imdecode", lambda *_: pytest.fail("unsafe image decoded"))
    for path, limits in [(None, {}), (outside, {}), (str(link), {}),
                         (local, {"max_image_bytes": 5}),
                         (local, {"max_image_pixels": 400_000})]:
        card = grid.VisualGridPlugin({"image_roots": [str(root)], **limits}, _FakeExecutor())
        result = card.dispatch("capture_by_photo", {"image_path": path})
        assert not result["ok"] and result["reason"] == "bad_input"


def test_stream_latest_only_per_instance_window_and_cleanup(card, monkeypatch):
    call, executor = card
    now = 100.0
    monkeypatch.setattr(grid, "time", SimpleNamespace(monotonic=lambda: now))
    assert call("capture_by_stream")["reason"] == "no_frames"
    assert call("config", window_s=0.09)["reason"] == "bad_input"
    assert call("config", max_image_pixels=1)["reason"] == "bad_input"
    assert call("config", instance_id="a", window_s=0.7)["config"] == {"window_s": 0.7}
    assert call("start", input_topics=["/a", "/b"])["reason"] == "bad_input"
    assert not executor.nodes
    call("start", instance_id="a", input_topics=["/a"])
    call("start", instance_id="a", input_topic="/a")
    node, = executor.nodes
    sub, = node.subscriptions
    assert sub.topic == "/a" and sub.qos is grid.CAMERA_QOS
    assert call("capture_by_stream")["reason"] == "no_frames"
    assert call("capture_by_stream", window_s=11)["reason"] == "bad_input"
    assert call("capture_by_stream", image_path="wrong")["reason"] == "bad_input"
    call("start", instance_id="b")
    assert call("info", instance_id="b")["config"] == {"window_s": 1.0}
    assert call("capture_by_stream", instance_id="b")["reason"] == "no_input_topic"
    assert call("capture_by_stream")["reason"] == "bad_input"
    for width in (200, 300):
        data = cv2.imencode(".jpg", np.zeros((120, width, 3), np.uint8))[1].tobytes()
        sub.callback(_FakeCompressedImage(data))
    now += 0.6
    assert call("capture_by_stream", instance_id="a", window_s=0.5)["reason"] == "no_frames"
    fresh = call("capture_by_stream", instance_id="a", window_s=None)
    assert fresh["image_size"] == [300, 120]
    _jpeg(fresh)
    now += 0.2
    assert call("capture_by_stream", instance_id="a", window_s=5)["reason"] == "no_frames"
    assert node._frame is None
    call("start", instance_id="a", input_topic="/new")
    assert node.destroyed and node not in executor.nodes
    assert call("stop", instance_id="a")["state"] == "idle"
    assert call("info", instance_id="b")["state"] == "running"
    call("stop")
    assert not executor.nodes
