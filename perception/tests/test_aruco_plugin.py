"""ArucoPlugin: intrinsics, options and lifecycle against the ROS stubs; geometry against real OpenCV."""

import json
import math

import cv2
import numpy as np
import pytest

import plugins.aruco as aruco
from plugins.aruco import ArucoPlugin, camera_matrix, normalize_options
from vision_stubs import _FakeCompressedImage, _FakeExecutor, _wait_until, frame_bytes

TOPIC = "/camera/color"
K = [800.0, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0]
CAMERA = {"schema": "motus.camera/1", "topic": TOPIC, "id": "head", "width": 640, "height": 480,
          "K": K, "distortion_model": "plumb_bob", "D": [0.0] * 5}
real_aruco = pytest.mark.skipif(getattr(cv2, "__motus_fake__", False) or not hasattr(cv2, "aruco"),
                                reason="needs OpenCV with the aruco module")


def test_k_follows_a_resize_and_fov_is_the_fallback():
    k, d, source = camera_matrix(CAMERA, 320, 240)
    assert source == "camera_info" and d is not None
    assert k.tolist() == [[400, 0, 160], [0, 400, 120], [0, 0, 1]]

    k, d, source = camera_matrix({"half_fov_rad": math.atan(0.5)}, 640, 480)
    assert source == "half_fov" and d is None
    assert k[0, 0] == pytest.approx(640) and k[1, 1] == pytest.approx(640)

    for unusable in ({}, {"K": [math.nan] * 9, "width": 640, "height": 480}, {"half_fov_rad": 2.0}):
        assert camera_matrix(unusable, 640, 480) == (None, None, "none")


def test_options_are_validated_and_coerced():
    options = normalize_options({**aruco.DEFAULTS, "marker_size_m": "0.05", "publish_overlay": "false"})
    assert options["marker_size_m"] == 0.05 and options["publish_overlay"] is False
    for bad in ({"dictionary": "DICT_ARUCO_ORIGINAL"}, {"marker_size_m": 0}, {"marker_size_m": "nan"},
                {"rate_hz": 31}):
        with pytest.raises(ValueError):
            normalize_options({**aruco.DEFAULTS, **bad})


def test_ports_before_start_and_lifecycle(monkeypatch):
    monkeypatch.setattr(aruco, "make_detector", lambda dictionary: lambda gray: ((), None, ()))
    executor = _FakeExecutor()
    plugin = ArucoPlugin({}, executor)
    idle = plugin.dispatch("aruco", {"action": "info", "instance_id": "a", "input_topic": TOPIC})
    assert idle["state"] == "idle"
    assert [p["topic"] for p in idle["topic_out"]] == [f"{TOPIC}/aruco", f"{TOPIC}/aruco/overlay"]

    with pytest.raises(ValueError):
        plugin.dispatch("aruco", {"action": "config", "instance_id": "a", "rate_hz": 0})
    assert plugin.dispatch("aruco", {"action": "start", "instance_id": "a"})["state"] == "error"

    first = plugin.dispatch("aruco", {"action": "start", "instance_id": "a", "input_topic": TOPIC})
    assert first["state"] == "running" and first["intrinsics"] == "none"
    [node] = executor.nodes
    node.subscriptions[0].callback(_FakeCompressedImage(frame_bytes(64, 48)))
    assert _wait_until(lambda: node.publishers[0].messages)
    frame = json.loads(node.publishers[0].messages[0])
    assert frame["markers"] == [] and "error" not in frame

    # A restart replaces the node instead of leaving the first one subscribed.
    camera_info = {TOPIC: CAMERA}
    second = plugin.dispatch("aruco", {"action": "start", "instance_id": "a", "input_topic": TOPIC,
                                       "camera_info": camera_info})
    assert second["intrinsics"] == "camera_info"
    assert node.destroyed and executor.nodes == [plugin._nodes["a"]]
    plugin.dispatch("aruco", {"action": "stop", "instance_id": "a"})
    assert executor.nodes == [] and plugin._nodes == {}


def render(rotation, translation, marker_id):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    marker = draw(dictionary, marker_id, 240)
    half = 0.05
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    points, _ = cv2.projectPoints(square, np.array(rotation, float), np.array(translation, float),
                                  np.array(K).reshape(3, 3), None)
    source = np.array([[0, 0], [239, 0], [239, 239], [0, 239]], dtype=np.float32)
    warp = cv2.getPerspectiveTransform(source, points.reshape(4, 2).astype(np.float32))
    gray = cv2.warpPerspective(marker, warp, (640, 480), flags=cv2.INTER_NEAREST, borderValue=255)
    return cv2.imencode(".jpg", gray)[1].tobytes()


@real_aruco
@pytest.mark.parametrize(("rotation", "translation"), [
    ([math.pi, 0, 0], [0, 0, 0.4]),
    ([2.7, -0.19, 0.28], [0.035, -0.022, 0.4]),
])
def test_metric_pose_from_a_real_jpeg(rotation, translation):
    executor = _FakeExecutor()
    plugin = ArucoPlugin({}, executor)
    try:
        plugin.dispatch("aruco", {"action": "start", "input_topic": TOPIC, "camera_info": [CAMERA]})
        [node] = executor.nodes
        node.subscriptions[0].callback(_FakeCompressedImage(render(rotation, translation, 23)))
        assert _wait_until(lambda: node.publishers[0].messages and node.publishers[1].messages)
        frame = json.loads(node.publishers[0].messages[0])
        [marker] = frame["markers"]
        assert frame["intrinsics"] == "camera_info" and frame["camera_id"] == "head"
        assert marker["id"] == 23 and marker["reprojection_px"] < 1.5
        assert np.linalg.norm(np.subtract(marker["translation_m"], translation)) < 0.006
        actual, _ = cv2.Rodrigues(np.array(marker["rotation_rvec_rad"]))
        expected, _ = cv2.Rodrigues(np.array(rotation, float))
        assert np.linalg.norm(actual - expected) < 0.23
        overlay = cv2.imdecode(np.frombuffer(node.publishers[1].messages[0], np.uint8), cv2.IMREAD_COLOR)
        assert overlay.shape == (480, 640, 3)
    finally:
        plugin.shutdown()


@real_aruco
def test_no_intrinsics_reports_ids_without_inventing_a_pose():
    executor = _FakeExecutor()
    plugin = ArucoPlugin({"publish_overlay": False}, executor)
    try:
        plugin.dispatch("aruco", {"action": "start", "input_topic": TOPIC})
        [node] = executor.nodes
        assert len(node.publishers) == 1
        node.subscriptions[0].callback(_FakeCompressedImage(render([math.pi, 0, 0], [0, 0, 0.4], 7)))
        assert _wait_until(lambda: node.publishers[0].messages)
        frame = json.loads(node.publishers[0].messages[0])
        [marker] = frame["markers"]
        assert frame["intrinsics"] == "none"
        assert marker["id"] == 7 and len(marker["corners_px"]) == 4 and "translation_m" not in marker
    finally:
        plugin.shutdown()
