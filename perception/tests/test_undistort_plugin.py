"""Offline tests for the zero-config perception `undistort` card."""

from __future__ import annotations

import math
import time
import types
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from plugins import camera_info as ci
from plugins import undistort as mod

real_opencv = pytest.mark.skipif(
    getattr(cv2, "__motus_fake__", False) or not hasattr(cv2, "getOptimalNewCameraMatrix"),
    reason="needs real OpenCV",
)


class _FakeExecutor:
    def __init__(self):
        self.nodes = []

    def add_node(self, node):
        self.nodes.append(node)

    def remove_node(self, node):
        if node in self.nodes:
            self.nodes.remove(node)


def _jpeg_bytes(image: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".jpg", image)
    assert ok
    return enc.tobytes()


def _make_camera(model="plumb_bob", width=320, height=240, D=None, K=None, cam_id="cam0"):
    if K is None:
        K = [260.0, 0.0, width / 2.0, 0.0, 260.0, height / 2.0, 0.0, 0.0, 1.0]
    if D is None:
        D = [-0.35, 0.12, 0.0, 0.0, 0.0]
    return {
        "schema": ci.SCHEMA,
        "topic": "/cam/rgb",
        "format": "image/jpeg",
        "id": cam_id,
        "width": width,
        "height": height,
        "distortion_model": model,
        "K": K,
        "D": D,
        "half_fov_rad": math.atan((width / 2.0) / K[0]) if K[0] > 0 else None,
        "half_fov_v_rad": math.atan((height / 2.0) / K[4]) if K[4] > 0 else None,
        "source": "calibrated",
        "measured_on": "test",
        "pipeline": ["camera_rgb"],
        "vendor": {},
    }


def _make_msg(data: bytes, frame_id: str = "cam_optical_frame"):
    msg = types.SimpleNamespace()
    msg.header = types.SimpleNamespace(
        stamp=types.SimpleNamespace(sec=1, nanosec=2),
        frame_id=frame_id,
    )
    msg.format = "jpeg"
    msg.data = data
    return msg


def test_tool_contract_has_no_settings_or_options():
    plugin = mod.UndistortPlugin({}, _FakeExecutor())
    tools = plugin.get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "undistort"
    assert tool["type"] == "processor"
    assert tool["multiInstance"] is True
    assert "configSchema" not in tool
    assert tool["inputSchema"]["properties"]["action"]["enum"] == ["start", "stop", "info"]
    assert set(tool["inputSchema"]["properties"].keys()) == {"action", "input_topic"}
    assert plugin.dispatch("config", {"action": "config"}) is None


def test_parse_intrinsics_passthrough_reasons():
    assert mod.parse_intrinsics({}, 320, 240)[3] == "no_camera_info"
    assert mod.parse_intrinsics(_make_camera(model="none", D=[]), 320, 240)[3] == "no_distortion"
    assert mod.parse_intrinsics(_make_camera(D=[0.0, 0.0, 0.0, 0.0, 0.0]), 320, 240)[3] == "no_distortion"
    assert mod.parse_intrinsics(_make_camera(model="kannala_custom"), 320, 240)[3] == "unsupported_model"
    assert mod.parse_intrinsics(_make_camera(K=[0, 0, 160, 0, 260, 120, 0, 0, 1]), 320, 240)[3] == "invalid_intrinsics"
    assert mod.parse_intrinsics(_make_camera(model="equidistant", D=[0.05, -0.01]), 320, 240)[3] == "invalid_distortion"
    assert mod.parse_intrinsics(_make_camera(D=np.array([-0.2, 0.05, 0.0, 0.0, 0.0])), 320, 240)[3] == "ok"
    # Valid 12- and 14-coefficient rational_polynomial vectors are accepted.
    assert mod.parse_intrinsics(_make_camera(model="rational_polynomial", D=[-0.1] + [0.0] * 11), 320, 240)[3] == "ok"
    assert mod.parse_intrinsics(_make_camera(model="rational_polynomial", D=[-0.1] + [0.0] * 13), 320, 240)[3] == "ok"
    # Fallback to vendor.ros_distortion_model when top-level model is "unknown".
    kuavo_cam = _make_camera(model="unknown", D=[-0.2, 0.05, 0.0, 0.0, 0.0])
    kuavo_cam["vendor"] = {"ros_distortion_model": "plumb_bob"}
    assert mod.parse_intrinsics(kuavo_cam, 320, 240)[2:] == ("plumb_bob", "ok")


def test_parse_intrinsics_rescales_K_to_frame_size():
    cam = _make_camera(width=1280, height=720, K=[1000.0, 0.0, 640.0, 0.0, 900.0, 360.0, 0.0, 0.0, 1.0])
    k, d, model, reason = mod.parse_intrinsics(cam, 640, 360)
    assert reason == "ok" and model == "plumb_bob"
    assert np.isclose(k[0, 0], 500.0) and np.isclose(k[0, 2], 320.0)
    assert np.isclose(k[1, 1], 450.0) and np.isclose(k[1, 2], 180.0)
    assert d.size == 5


def test_rectified_camera_info_zeroes_distortion_and_updates_pipeline():
    cam = _make_camera(model="plumb_bob", D=[-0.3, 0.1, 0.0, 0.0, 0.0])
    new_K = np.array([[240.0, 0.0, 160.0], [0.0, 240.0, 120.0], [0.0, 0.0, 1.0]])
    emitted = mod.rectified_camera_info(cam, "/cam/rgb/undistort", 320, 240, new_K)
    assert len(emitted) == 1
    assert emitted[0]["distortion_model"] == "none"
    assert emitted[0]["D"] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert emitted[0]["pipeline"] == ["camera_rgb", "undistort"]
    assert emitted[0]["K"] == new_K.ravel().tolist()
    assert math.isclose(emitted[0]["half_fov_rad"], math.atan(160.0 / 240.0))


@real_opencv
def test_build_maps_for_pinhole_and_fisheye():
    pinhole = _make_camera(model="plumb_bob", D=[-0.3, 0.1, 0.0, 0.0, 0.0])
    m1, m2, new_K, reason = mod.build_undistort_maps(pinhole, 320, 240)
    assert reason == "ok" and m1.shape == (240, 320, 2) and new_K.shape == (3, 3)

    fisheye = _make_camera(model="equidistant", D=[0.05, -0.02, 0.005, -0.001])
    fm1, fm2, fK, freason = mod.build_undistort_maps(fisheye, 320, 240)
    assert freason == "ok" and fm1.shape == (240, 320, 2) and fK.shape == (3, 3)


def test_node_rectifies_frame_caches_maps_and_passes_through_without_info():
    cam = _make_camera()
    ex = _FakeExecutor()
    plugin = mod.UndistortPlugin({}, ex)
    img = np.full((240, 320, 3), 240, dtype=np.uint8)
    frame = _jpeg_bytes(img)
    fake_K = np.array([[240.0, 0.0, 160.0], [0.0, 240.0, 120.0], [0.0, 0.0, 1.0]])

    # Eager map build on start() ensures downstream receives rectified K/D=0 before frame 1.
    with patch.object(mod, "build_undistort_maps", return_value=("m1", "m2", fake_K, "ok")) as spy, \
         patch.object(mod.cv2, "imdecode", return_value=img), \
         patch.object(mod.cv2, "remap", return_value=img, create=True) as remap_spy, \
         patch.object(mod.cv2, "INTER_LINEAR", 1, create=True), \
         patch.object(mod.cv2, "imencode", return_value=(True, np.frombuffer(b"rectified-jpeg", dtype=np.uint8))):
        start_res = plugin.dispatch("start", {
            "action": "start",
            "instance_id": "u1",
            "input_topic": "/cam/rgb",
            "camera_info": {"/cam/rgb": cam},
        })
        assert start_res["state"] == "running"
        assert start_res["mode"] == "rectified" and start_res["reason"] == "ok"
        assert start_res["camera_info"][0]["distortion_model"] == "none"
        assert start_res["camera_info"][0]["D"] == [0.0, 0.0, 0.0, 0.0, 0.0]
        assert start_res["camera_info"][0]["K"] == fake_K.ravel().tolist()
        assert spy.call_count == 1
        node = plugin._nodes["u1"]
        out1 = node._process(_make_msg(frame))
        out2 = node._process(_make_msg(frame))
        assert spy.call_count == 1
        assert remap_spy.call_count == 2
        # Resolution change rebuilds maps once for the new dimensions.
        small_img = np.full((120, 160, 3), 240, dtype=np.uint8)
        with patch.object(mod.cv2, "imdecode", return_value=small_img):
            node._process(_make_msg(frame))
        assert spy.call_count == 2
    assert out1.format == "jpeg" and out1.data == b"rectified-jpeg"
    assert out2.data == b"rectified-jpeg"
    assert plugin.dispatch("stop", {"action": "stop", "instance_id": "u1"}) == {"state": "idle"}

    # Without camera_info: passes original JPEG bytes straight through.
    plugin.dispatch("start", {
        "action": "start",
        "instance_id": "u2",
        "input_topic": "/cam/rgb",
        "camera_info": {},
    })
    node2 = plugin._nodes["u2"]
    assert node2.info()["mode"] == "passthrough"
    assert node2.info()["reason"] == "no_camera_info"
    raw_out = node2._process(_make_msg(frame))
    assert raw_out.data == frame
    # Restarting the same instance_id removes the previous node.
    plugin.dispatch("start", {
        "action": "start",
        "instance_id": "u2",
        "input_topic": "/cam/rgb",
        "camera_info": {},
    })
    assert len(ex.nodes) == 1
    plugin.shutdown()
    assert ex.nodes == []


def test_corrupt_jpeg_records_error_without_counting_published():
    ex = _FakeExecutor()
    plugin = mod.UndistortPlugin({}, ex)
    plugin.dispatch("start", {
        "action": "start",
        "instance_id": "u_bad",
        "input_topic": "/cam/rgb",
        "camera_info": {"/cam/rgb": _make_camera(model="none", D=[])},
    })
    node = plugin._nodes["u_bad"]
    with patch.object(mod.cv2, "imdecode", return_value=None):
        node._frames.push(_make_msg(b"not-a-jpeg"))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not node.info()["last_error"]:
            time.sleep(0.02)
    info = node.info()
    assert "not a decodable JPEG" in info["last_error"]
    assert info["frames_published"] == 0
    assert info["state"] == "running"
    plugin.shutdown()


def test_start_rejects_relative_input_topic():
    plugin = mod.UndistortPlugin({}, _FakeExecutor())
    res = plugin.dispatch("start", {"action": "start", "input_topic": "cam/rgb"})
    assert res["state"] == "error"


def test_end_to_end_worker_publishes_frame():
    ex = _FakeExecutor()
    plugin = mod.UndistortPlugin({}, ex)
    plugin.dispatch("start", {
        "action": "start",
        "instance_id": "u3",
        "input_topic": "/cam/rgb",
        "camera_info": {},
    })
    node = plugin._nodes["u3"]
    node._frames.push(_make_msg(b"raw-jpeg"))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and node.info()["frames_published"] < 1:
        time.sleep(0.02)
    assert node.info()["frames_published"] >= 1
    assert node._pub.messages == [b"raw-jpeg"]
    plugin.shutdown()
