"""
tests/test_vop_plugin.py — vop lifecycle, model-name aliasing, and the
frozen-vocabulary rejection paths (host-side, no GPU).

ROS stubs come from vision_stubs (installed by conftest before collection).
Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vision_stubs import (  # noqa: F401
    _FakeCompressedImage,
    _FakeExecutor,
    _FakeNode,
    _wait_until,
    frame_bytes,
)

import plugins.vop as vop_plugin  # noqa: E402
from plugins.vop_tracking import _Track  # noqa: E402
from plugins.vision_runtime import LetterboxMeta  # noqa: E402


class _FakeModel:
    """Stands in for VisionEngineSession: infer(frame) -> (outputs, meta)."""

    def __init__(self, rows=()):
        self.calls = 0
        # (1, N, 6) of [x1, y1, x2, y2, score, class], the NMS-free head layout.
        self._output = np.array(list(rows), dtype=np.float32).reshape(1, -1, 6)

    @property
    def input_size(self):
        return (640, 640)

    def infer(self, frame):
        self.calls += 1
        h, w = frame.shape[:2]
        # Identity letterbox keeps the coordinate assertions readable.
        return [self._output], LetterboxMeta(1.0, 0, 0, w, h)


def _plugin(cfg=None, model=None):
    executor = _FakeExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin(cfg or {}, "testns", executor)
    if model is not None:
        plugin._model = model
    plugin._vocabulary = ["person", "door", "forklift"]
    return plugin, executor


# ── model name aliasing ──────────────────────────────────────────────────────

@pytest.mark.parametrize("configured,expected", [
    ("yolov8s-worldv2", "yoloe-26s-seg"),
    ("yolov8s-worldv2.pt", "yoloe-26s-seg"),
    ("yolov8s-world", "yoloe-26s-seg"),
    ("yoloe-26s", "yoloe-26s-seg"),
    ("yoloe-26s-seg", "yoloe-26s-seg"),
    ("", "yoloe-26s-seg"),
])
def test_legacy_model_names_still_resolve(configured, expected):
    """A card saved before the model switch must not become state: error."""
    assert vop_plugin.canonical_model_name(configured) == expected


def test_unknown_model_name_is_left_alone():
    """An explicit engine path is a dev-box escape hatch, not an alias miss."""
    assert vop_plugin.canonical_model_name("/models/custom.engine") == "/models/custom"


# ── frozen vocabulary ────────────────────────────────────────────────────────

def test_set_classes_is_refused_with_the_vocabulary_named():
    plugin, _ = _plugin()
    with pytest.raises(ValueError) as excinfo:
        plugin.dispatch("vop", {"action": "set_classes", "classes": ["zebra crossing"]})
    message = str(excinfo.value)
    assert "zebra crossing" in message          # what was asked for
    assert "frozen" in message                  # why it failed
    assert "person" in message                  # what it can do instead


def test_config_with_classes_is_refused_wholesale():
    """Half-applying a config is the silent failure this guards against."""
    plugin, _ = _plugin()
    with pytest.raises(ValueError):
        plugin.dispatch("vop", {"action": "config", "classes": ["forklift"], "fps": 9})
    # fps must NOT have been applied — the call was rejected, not partially done.
    assert plugin._fps == 5


def test_config_without_classes_still_works():
    plugin, _ = _plugin()
    result = plugin.dispatch("vop", {"action": "config", "fps": 9, "confidence": 0.7})
    assert result["status"] == "configured"
    assert plugin._fps == 9
    assert plugin._confidence == 0.7


def test_yaml_configured_classes_surface_in_info():
    """Config that cannot be honoured has to be visible, not swallowed."""
    plugin, _ = _plugin(cfg={"classes": ["forklift", "pallet"]})
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["ignored_config_classes"] == ["forklift", "pallet"]
    assert "frozen" in info["warning"]
    assert info["vocabulary_frozen"] is True


def test_info_reports_the_engine_vocabulary():
    plugin, _ = _plugin()
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["total_classes"] == 3
    assert info["classes"] == ["person", "door", "forklift"]
    assert info["classes_loaded"] is True
    assert "warning" not in info          # nothing was rejected in this one


def test_info_before_the_vocabulary_is_known_does_not_claim_zero():
    """A freshly deployed robot must not show a vop card reading "0 classes".

    The engine loads lazily on first start, so until then the list is unknown —
    which is not the same as empty, and an operator reads 0 as "detects
    nothing" and files a bug.
    """
    plugin, _ = _plugin()
    plugin._vocabulary = []
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["total_classes"] is None
    assert info["classes_loaded"] is False


def test_rejection_message_does_not_say_zero_classes():
    plugin, _ = _plugin()
    plugin._vocabulary = []
    message = plugin._frozen_vocab_error(["forklift"])
    assert "0 classes" not in message
    assert "not loaded yet" in message


# ── vocab.json reading ───────────────────────────────────────────────────────

def test_vocab_json_is_read_from_the_bundle(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"classes": ["a", "b"]}), encoding="utf-8")
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(str(path)) == ["a", "b"]


def test_vocab_json_accepts_a_bare_list(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(str(path)) == ["a", "b"]


@pytest.mark.parametrize("content", ["not json at all", json.dumps({"nope": 1})])
def test_unreadable_vocab_is_not_fatal(tmp_path, content):
    """The engine still detects what it detects; only the labels are lost."""
    path = tmp_path / "vocab.json"
    path.write_text(content, encoding="utf-8")
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(str(path)) == []


def test_missing_vocab_is_not_fatal():
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(None) == []
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab("/nope/vocab.json") == []


# ── lifecycle / concurrency ──────────────────────────────────────────────────

def test_start_then_stop_retires_the_node():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 1
    node = executor.nodes[0]

    plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})
    assert executor.nodes == []
    # destroy_node(), not just remove_node() — otherwise the publisher and the
    # ROS node name leak and the next start trips "already registered".
    assert node.destroyed is True
    assert plugin._nodes == {}


def test_concurrent_starts_create_exactly_one_node():
    """Two HTTP threads racing on start must not orphan a live node."""
    plugin, executor = _plugin(model=_FakeModel())
    barrier = threading.Barrier(8)

    def _start():
        barrier.wait()
        plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})

    threads = [threading.Thread(target=_start) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert len(executor.nodes) == 1
    assert len(plugin._nodes) == 1


def test_stop_all_retires_every_instance():
    plugin, executor = _plugin(model=_FakeModel())
    for topic in ("/cam/a", "/cam/b", "/cam/c"):
        plugin.dispatch("vop", {"action": "start", "input_topic": topic})
    assert len(executor.nodes) == 3

    result = plugin.dispatch("vop", {"action": "stop"})
    assert sorted(result["stopped_instances"]) == ["/cam/a", "/cam/b", "/cam/c"]
    assert executor.nodes == []


def test_stop_of_an_unknown_instance_is_idle_not_an_error():
    plugin, _ = _plugin(model=_FakeModel())
    assert plugin.dispatch("vop", {"action": "stop", "instance_id": "/nope"}) == {"state": "idle"}


def test_repeated_start_stop_cycles_leave_nothing_behind():
    """The canvas really does config→start→stop→start within seconds."""
    plugin, executor = _plugin(model=_FakeModel())
    for _ in range(10):
        plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
        plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})
    assert executor.nodes == []
    assert plugin._nodes == {}


# ── detection output ─────────────────────────────────────────────────────────

def _node_with(plugin, executor):
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    return executor.nodes[0]


@pytest.mark.parametrize("class_filter, expected", [
    ("box", ["box"]),
    ("", ["box", "person"]),
])
def test_stream_class_filter(class_filter, expected):
    plugin, executor = _plugin(model=_FakeModel(rows=[
        [10, 10, 60, 60, 0.9, 0],
        [100, 10, 150, 60, 0.85, 1],
    ]))
    plugin._vocabulary = ["box", "person"]
    instance = {"instance_id": "test-card"}
    plugin.dispatch("vop", {
        **instance, "action": "config", "stream_class_filter": class_filter,
        "publish_overlay": True,
    })
    plugin.dispatch("vop", {**instance, "action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    json_pub, image_pub = node.publishers
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    assert _wait_until(lambda: bool(image_pub.messages))
    objects = json.loads(json_pub.messages[0])["objects"]
    assert [obj["name"] for obj in objects] == expected
    assert len({obj["track_id"] for obj in objects}) == len(expected)


def test_stream_suppresses_duplicate_geometry_and_overlapping_box_aliases():
    plugin, executor = _plugin({"confidence": 0.2}, model=_FakeModel(rows=[
        [11, 10, 61, 60, 0.26, 0],
        [10, 10, 60, 60, 0.43, 1],
        [10, 10, 60, 60, 0.25, 2],
        [12, 10, 59, 60, 0.32, 2],
        [100, 10, 150, 60, 0.65, 0],
    ]))
    plugin._vocabulary = ["box", "cardboard box", "book"]
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    json_pub = node.publishers[0]
    assert _wait_until(lambda: bool(json_pub.messages))
    objects = json.loads(json_pub.messages[0])["objects"]
    assert [obj["name"] for obj in objects] == ["box", "book", "box"]
    assert objects[0]["confidence"] == 0.43
    assert len({obj["track_id"] for obj in objects}) == 3


def test_box_whitelist_keeps_id_across_label_changes():
    model = _FakeModel(rows=[[10, 10, 60, 60, 0.43, 1], [100, 10, 150, 60, 0.85, 2]])
    plugin, executor = _plugin(model=model)
    plugin._vocabulary = ["box", "cardboard box", "book"]
    instance = {"instance_id": "test-card"}
    plugin.dispatch("vop", {
        **instance, "action": "config", "stream_class_filter": "box",
        "confidence": 0.3, "fps": 10,
    })
    plugin.dispatch("vop", {**instance, "action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    messages = node.publishers[0].messages
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))
    assert _wait_until(lambda: len(messages) == 1)
    first, = json.loads(messages[0])["objects"]
    assert first["name"] == "box"
    assert first["track_id"] == 1

    model._output[0, 0, 5] = 0
    time.sleep(0.11)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))
    assert _wait_until(lambda: len(messages) == 2)
    second, = json.loads(messages[1])["objects"]
    assert second["name"] == "box"
    assert second["track_id"] == first["track_id"]


def test_stream_resolution_selection_keeps_default_model(tmp_path, monkeypatch):
    from plugins import vision_runtime

    default = _FakeModel()
    alternate = SimpleNamespace(input_size=(960, 960), class_names=lambda: ["box"])
    engine = tmp_path / "test.engine"
    engine.touch()
    monkeypatch.setenv("VOP_ENGINE_960", str(engine))
    load = []
    def open_engine(path):
        load.append(path)
        return alternate
    monkeypatch.setattr(vision_runtime, "VisionEngineSession", open_engine)
    plugin, executor = _plugin(model=default)
    for instance_id in ("detail", "detail2"):
        plugin.dispatch("vop", {"action": "config", "instance_id": instance_id,
                                "stream_input_size": "960"})
        plugin.dispatch("vop", {"action": "start", "instance_id": instance_id,
                                "input_topic": f"/cam/{instance_id}"})
    _node_with(plugin, executor)
    assert [node._model for node in executor.nodes] == [alternate, alternate, default]
    assert executor.nodes[0]._vocabulary == ["box"]
    assert load == [str(engine)]


def test_stream_resolution_downloads_verified_jp511_bundle(tmp_path, monkeypatch):
    from plugins import vision_runtime
    from utils import model_downloader, tensorrt_runtime

    monkeypatch.delenv("VOP_ENGINE_960", raising=False)
    monkeypatch.setattr(tensorrt_runtime, "tensorrt_family", lambda: "jp511")
    monkeypatch.setattr(model_downloader, "require_models_subpath", lambda path: path)
    files = {"yoloe-26s-seg.engine": str(tmp_path / "engine"),
             "vocab.json": str(tmp_path / "vocab.json")}
    downloads = []
    def download(key, directory, url, manifest, **kwargs):
        downloads.append((key, directory, url, manifest))
        return files
    monkeypatch.setattr(model_downloader, "ensure_verified_bundle", download)
    model = SimpleNamespace(input_size=(960, 960), class_names=lambda: ["box"])
    monkeypatch.setattr(vision_runtime, "VisionEngineSession", lambda path: model)
    plugin, executor = _plugin()
    downloads.clear()
    plugin.dispatch("vop", {"action": "config", "instance_id": "detail",
                            "stream_input_size": "960"})
    reply = plugin.dispatch("vop", {"action": "start", "instance_id": "detail",
                                    "input_topic": "/cam/detail"})
    assert reply["state"] == "running"
    assert executor.nodes[0]._model is model
    key, directory, url, manifest = downloads[0]
    assert key == "vop-960/jp511"
    assert directory == "/models/vop-960"
    assert url.endswith("tensorrt-jp511-trt8.5-orin-960")
    assert manifest["yoloe-26s-seg.engine"]["size"] == 23635797
    assert all(len(info["sha256"]) == 64 for info in manifest.values())


def test_stream_resolution_missing_engine_reports_error(tmp_path, monkeypatch):
    monkeypatch.setenv("VOP_ENGINE_960", str(tmp_path / "missing.engine"))
    plugin, executor = _plugin()
    plugin.dispatch("vop", {"action": "config", "instance_id": "detail",
                            "stream_input_size": "960"})
    reply = plugin.dispatch("vop", {"action": "start", "instance_id": "detail",
                                    "input_topic": "/cam/detail"})
    assert reply["state"] == "error"
    assert "960" in reply["message"]
    assert not executor.nodes


def test_stream_suppresses_nearly_identical_person_boxes():
    model = _FakeModel(rows=[
        [10, 10, 60, 80, 0.60, 0],
        [11, 10, 61, 80, 0.80, 0],
        [25, 10, 75, 80, 0.75, 0],
    ])
    plugin, executor = _plugin(model=model)
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))
    messages = node.publishers[0].messages
    assert _wait_until(lambda: bool(messages))
    objects = json.loads(messages[0])["objects"]
    assert [obj["confidence"] for obj in objects] == [0.80, 0.75]
    assert len({obj["track_id"] for obj in objects}) == 2


def test_objects_are_published_with_center_relative_coordinates():
    # 200x100 frame, box centered at (150, 25) → x_norm=+0.5, y_norm=-0.5
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)

    boxes = np.array([[100.0, 0.0, 200.0, 50.0]], dtype=np.float32)
    objects = node._extract_objects(boxes, np.array([0.9]), np.array([0]), (100, 200, 3))
    # `bbox` rides along because publish_bbox defaults to on. No colour: this
    # path is given a bare shape tuple rather than pixels.
    assert objects == [{"name": "person", "position": [0.5, -0.5],
                        "confidence": 0.9, "bbox": [100.0, 0.0, 200.0, 50.0]}]


def test_bbox_can_be_switched_off():
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    node._publish_bbox = False

    boxes = np.array([[100.0, 0.0, 200.0, 50.0]], dtype=np.float32)
    objects = node._extract_objects(boxes, np.array([0.9]), np.array([0]), (100, 200, 3))
    assert objects == [{"name": "person", "position": [0.5, -0.5], "confidence": 0.9}]


def test_the_streamed_bbox_matches_the_one_shot_bbox():
    """The two paths must not disagree about where the object is.

    They compute the box from the same decode and round it the same way; this
    pins that, because a consumer that samples a depth map by box has no way to
    notice a half-pixel divergence and every way to be quietly wrong about it.
    """
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    boxes = np.array([[100.4, 0.0, 200.6, 50.0]], dtype=np.float32)
    streamed = node._extract_objects(boxes, np.array([0.9]), np.array([0]), (100, 200, 3))
    assert streamed[0]["bbox"] == [round(float(v), 1) for v in (100.4, 0.0, 200.6, 50.0)]


def test_publish_settings_are_reported_by_info():
    """An operator has to be able to see which level a card is actually on —
    a trimmed payload and a broken detector look identical from downstream."""
    plugin, executor = _plugin(model=_FakeModel())
    _node_with(plugin, executor)
    info = plugin.dispatch("vop", {"action": "info"})
    instance = next(iter(info["instances"].values()))
    assert instance["publish_bbox"] is True
    assert instance["publish_color"] == "name"


def test_class_ids_resolve_through_the_frozen_vocabulary():
    plugin, executor = _plugin(model=_FakeModel())   # vocab: person, door, forklift
    node = _node_with(plugin, executor)
    assert node._class_name(1) == "door"
    assert node._class_name(2) == "forklift"


def test_an_unresolvable_class_id_stays_numeric():
    """Better a useless label than a confidently wrong one."""
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    assert node._class_name(99) == "99"


def test_the_full_frame_path_publishes_decoded_objects():
    """End to end through infer → decode_detections → publish."""
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    )
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    # The whole object, not a subset: `publish_bbox` and `publish_color`
    # default to on, so bbox/colour/brightness are part of the streamed
    # contract. Asserting only the three original keys let them be added
    # without anything pinning their shape.
    assert payload["objects"] == [
        {"name": "door", "position": [0.5, -0.5], "confidence": 0.9,
         "bbox": [100.0, 0.0, 200.0, 50.0],
         "color": "black gray neutral", "brightness": 0.0, "track_id": 1}
    ]


def test_vop_track_ids_follow_boxes_and_expire_after_missed_detections():
    tracker = vop_plugin.VOPTracker()
    left, right = (0, 0, 20, 20), (50, 0, 70, 20)

    def update(now, boxes, scores, classes):
        return tracker.update(np.array(boxes), np.array(scores), np.array(classes), now, 0.3)

    assert update(0.0, [left, right], [0.9, 0.9], [1, 1]) == {0: 1, 1: 2}
    assert update(0.2, [right, left], [0.9, 0.9], [1, 1]) == {0: 2, 1: 1}
    for now in (0.4, 0.8, 1.2):
        assert update(now, [right, left], [0.9, 0.2], [1, 1]) == {0: 2}
    assert update(1.4, [right, left], [0.9, 0.9], [1, 1]) == {0: 2, 1: 1}
    for frame in range(30):
        assert update(2.0 + frame / 10, [right], [0.9], [1]) == {0: 2}
    assert update(5.0, [right, left], [0.9, 0.9], [1, 1]) == {0: 2, 1: 1}
    for frame in range(31):
        assert update(5.1 + frame / 10, [right], [0.9], [1]) == {0: 2}
    assert update(8.2, [right, left], [0.9, 0.9], [1, 1]) == {0: 2, 1: 3}
    assert update(8.3, [right], [0.9], [2]) == {0: 4}


def test_vop_reacquires_moving_object_at_predicted_position():
    tracker = vop_plugin.VOPTracker()

    def update(now, *positions):
        boxes = np.array([(x, 0, x + 20, 20) for x in positions]).reshape(-1, 4)
        return tracker.update(boxes, np.full(len(positions), 0.9),
                              np.ones(len(positions)), now, 0.3)

    for step in range(5):
        assert update(step / 5, step * 8) == {0: 1}
    assert update(1.0) == {}
    assert update(1.2) == {}
    assert update(1.4, 56) == {0: 1}  # No overlap with the last observed box at x=32.


def test_vop_low_confidence_box_cannot_create_or_reactivate_a_track():
    tracker = vop_plugin.VOPTracker()
    box = np.array([[0, 0, 20, 20]])
    classes = np.array([1])
    assert tracker.update(box, np.array([0.2]), classes, 0.0, 0.3) == {}
    assert tracker.update(box, np.array([0.9]), classes, 0.2, 0.3) == {0: 1}
    assert tracker.update(box[:0], np.array([]), classes[:0], 0.4, 0.3) == {}
    assert tracker.update(box, np.array([0.2]), classes, 1.0, 0.3) == {}
    assert tracker.update(box, np.array([0.9]), classes, 1.4, 0.3) == {0: 1}


def test_low_output_threshold_does_not_create_weak_tracks():
    tracker = vop_plugin.VOPTracker()
    boxes = np.array([[0, 0, 20, 20], [60, 0, 80, 20]])
    classes = np.array([0, 0])
    assert tracker.update(boxes, np.array([0.16, 0.27]), classes, 0.0, 0.1) == {}
    assert tracker.update(boxes, np.array([0.70, 0.16]), classes, 0.1, 0.1) == {0: 1}
    assert tracker.update(boxes, np.array([0.16, 0.16]), classes, 0.2, 0.1) == {0: 1}
    assert tracker.update(boxes, np.array([0.70, 0.70]), classes, 0.3, 0.1) == {0: 1, 1: 2}


def test_stream_omits_untracked_boxes_from_json_and_preview(monkeypatch):
    model = _FakeModel(rows=[
        [10, 10, 30, 30, 0.08, 0],
        [40, 10, 60, 30, 0.18, 0],
        [70, 10, 90, 30, 0.7, 0],
    ])
    plugin, executor = _plugin({"confidence": 0.05, "publish_overlay": True}, model)
    node = _node_with(plugin, executor)
    preview = []
    monkeypatch.setattr(node, "_publish_overlay_frame",
                        lambda frame, boxes, objects, header: preview.append((boxes.tolist(), objects)))
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))
    assert _wait_until(lambda: bool(preview))
    boxes, objects = preview[0]
    assert boxes == [[70.0, 10.0, 90.0, 30.0]]
    assert json.loads(node.publishers[0].messages[0])["objects"] == objects
    assert [obj["track_id"] for obj in objects] == [1]


def test_locked_track_rejects_other_appearance_and_recovers_after_occlusion():
    tracker = vop_plugin.VOPTracker()
    target_box = [10, 10, 70, 90]
    displaced_box = [25, 10, 85, 90]
    target = np.array([1., 0.])
    other = np.array([0., 1.])

    def step(now, boxes, features):
        boxes = np.array(boxes, dtype=float).reshape(-1, 4)
        by_box = {tuple(box): vector for box, vector in zip(boxes, features)}
        return tracker.update(boxes, np.full(len(boxes), .9), np.zeros(len(boxes), dtype=int),
                              now, .3, feature=lambda box: by_box[tuple(box)])

    assert step(0., [target_box], [target]) == {0: 1}
    tracker.lock(1)
    assert step(.1, [target_box], [target]) == {0: 1}
    assert 1 not in step(.2, [target_box, displaced_box], [target, target]).values()
    for frame in range(3, 23):
        assert 1 not in step(frame / 10, [target_box], [other]).values()
    assert 1 not in step(2.3, [target_box, displaced_box], [other, target]).values()
    recovered = step(2.4, [target_box, displaced_box], [other, target])
    assert recovered[1] == 1
    assert recovered[0] != 1


def test_switching_lock_preserves_existing_id_while_reference_is_pending():
    tracker = vop_plugin.VOPTracker()
    boxes = np.array([[10, 10, 70, 90], [45, 10, 105, 90]])
    scores = np.array([.9, .9])
    classes = np.array([0, 0])
    feature = lambda box: np.array([1., 0.]) if box[0] == 10 else np.array([0., 1.])

    assert tracker.update(boxes, scores, classes, 0., .3) == {0: 1, 1: 2}
    tracker.lock(1)
    assert tracker.update(boxes[:1], scores[:1], classes[:1], .1, .3, feature) == {0: 1}
    assert tracker.lock_state == "locked"
    first_match = tracker.update(boxes, scores, classes, .2, .3, feature)
    assert first_match[1] == 2
    assert 1 not in first_match.values()
    assert tracker.update(boxes, scores, classes, .3, .3, feature) == {0: 1, 1: 2}

    tracker.lock(2)
    assert tracker.update(boxes, scores, classes, .4, .3, feature) == {0: 1, 1: 2}
    assert tracker.lock_state == "pending"
    assert tracker.update(boxes[1:], scores[1:], classes[1:], .5, .3, feature) == {0: 2}
    assert tracker.lock_state == "locked"


def test_visible_locked_track_keeps_id_with_similar_distant_candidate():
    tracker = vop_plugin.VOPTracker()
    boxes = np.array([[10, 10, 70, 90], [80, 10, 140, 90]])
    scores = np.array([.9, .9])
    classes = np.array([0, 0])
    same_appearance = lambda box: np.array([1., 0.])
    assert tracker.update(boxes, scores, classes, 0., .3) == {0: 1, 1: 2}
    tracker.lock(1)
    assert tracker.update(boxes, scores, classes, .1, .3, same_appearance) == {0: 1, 1: 2}
    assert tracker.lock_state == "locked"
    for frame in range(2, 7):
        assert tracker.update(boxes, scores, classes, frame / 10, .3,
                              same_appearance) == {0: 1, 1: 2}
    assert tracker.update(boxes[:0], scores[:0], classes[:0], .7, .3) == {}
    assert 1 not in tracker.update(boxes, scores, classes, .8, .3, same_appearance).values()


def test_first_locked_frame_preserves_id_when_the_detection_box_moves():
    tracker = vop_plugin.VOPTracker()
    initial_box = np.array([[0, 0, 100, 200]])
    shifted_box = np.array([[45, 0, 145, 200]])
    scores = np.array([.91])
    classes = np.array([0])
    reference = lambda box: np.array([1., 0.])
    current = lambda box: np.array([.60, .80])

    assert tracker.update(initial_box, scores, classes, 0., .3) == {0: 1}
    tracker.lock(1)
    assert tracker.update(initial_box, scores, classes, .1, .3, reference) == {0: 1}
    assert tracker.lock_state == "locked"
    assert tracker.update(shifted_box, scores, classes, .2, .3, current) == {0: 1}


@pytest.mark.parametrize("return_time, keeps_id", [(4.0, True), (19.0, True), (21.0, False)])
def test_lock_memory_outlives_ordinary_track_and_expires(return_time, keeps_id):
    tracker = vop_plugin.VOPTracker()
    boxes = np.array([[10, 10, 70, 90], [600, 10, 660, 90], [800, 10, 860, 90]])
    scores = np.full(3, .9)
    classes = np.zeros(3, dtype=int)

    def feature(box):
        return np.array([0., 1.]) if box[0] == 600 else np.array([1., 0.])

    assert tracker.update(boxes[:1], scores[:1], classes[:1], 0., .3, feature) == {0: 1}
    tracker.lock(1)
    assert tracker.update(boxes[:1], scores[:1], classes[:1], .1, .3, feature) == {0: 1}
    for frame in range(2, 35):
        assert tracker.update(boxes[:0], scores[:0], classes[:0], frame / 10, .3, feature) == {}
    distractor = tracker.update(boxes[1:2], scores[1:2], classes[1:2], 3.5, .3, feature)
    assert distractor[0] != 1
    assert tracker.lock_state == "locked"
    first = tracker.update(boxes[1:], scores[1:], classes[1:], return_time, .3, feature)
    assert 1 not in first.values()
    result = tracker.update(boxes[1:], scores[1:], classes[1:], return_time + .1, .3, feature)
    assert result[0] != 1
    assert (result[1] == 1) is keeps_id
    assert tracker.lock_state == ("locked" if keeps_id else "unlocked")


@pytest.mark.parametrize("left, fragment, keeps_id", [(0, True, True), (100, True, False), (0, False, False)])
def test_edge_lock_keeps_body_id_when_detector_adds_nested_partial_box(left, fragment, keeps_id):
    tracker = vop_plugin.VOPTracker()
    initial = np.array([[left, 0, left + 374, 1080]], dtype=float)
    detections = np.array([[left, 3, left + 356, 1079],
                           [left, 347, left + (354 if fragment else 450), 1079]], dtype=float)
    scores = np.array([.67, .48])
    classes = np.zeros(2, dtype=int)
    reference = lambda box: np.array([1., 0.])
    current = lambda box: np.array([.837, np.sqrt(1 - .837 ** 2)])

    assert tracker.update(initial, scores[:1], classes[:1], 0., .3) == {0: 1}
    tracker.lock(1)
    assert tracker.update(initial, scores[:1], classes[:1], .1, .3, reference) == {0: 1}
    result = tracker.update(detections, scores, classes, .2, .3, current, frame_width=1920)
    assert (result[0] == 1) is keeps_id
    assert result[1] != 1


@pytest.mark.parametrize("count", [6, 10])
@pytest.mark.parametrize("best, second, recovers", [(.91, .80, True), (.84, .70, False), (.91, .87, False)])
def test_lock_recovery_scores_all_candidates(count, best, second, recovers):
    tracker = vop_plugin.VOPTracker(max_lost_frames=1)
    boxes = np.array([[x, 10, x + 40, 90] for x in range(0, count * 60, 60)], dtype=float)
    scores = np.full(count, .9)
    classes = np.zeros(count, dtype=int)

    assert tracker.update(boxes[:1], scores[:1], classes[:1], 0., .3) == {0: 1}
    tracker.lock(1)
    assert tracker.update(boxes[:1], scores[:1], classes[:1], .1, .3,
                          lambda box: np.array([1., 0.])) == {0: 1}
    for now in (.2, .3):
        assert tracker.update(boxes[:0], scores[:0], classes[:0], now, .3) == {}

    similarities = [.50] * (count - 2) + [second, best]

    def feature(box):
        similarity = similarities[int(box[0]) // 60]
        return np.array([similarity, np.sqrt(1 - similarity ** 2)])

    assert 1 not in tracker.update(boxes, scores, classes, .4, .3, feature).values()
    result = tracker.update(boxes, scores, classes, .5, .3, feature)
    assert (result[count - 1] == 1) is recovers
    assert (1 in result.values()) is recovers


def test_lock_recovery_requires_the_same_candidate_on_consecutive_frames():
    tracker = vop_plugin.VOPTracker()
    boxes = np.array([[0, 0, 60, 100], [35, 0, 95, 100]])
    scores = np.array([.9, .9])
    classes = np.array([0, 0])
    target, other = np.array([1., 0.]), np.array([0., 1.])

    def step(now, candidates, matching_x):
        count = len(candidates)
        return tracker.update(candidates, scores[:count], classes[:count], now, .3,
                              lambda box: target if box[0] == matching_x else other)

    assert step(0., boxes[:1], 0) == {0: 1}
    tracker.lock(1)
    assert step(.1, boxes[:1], 0) == {0: 1}
    assert 1 not in step(.2, boxes, 35).values()
    assert 1 not in step(.3, boxes, 0).values()
    assert step(.4, boxes[:0], 0) == {}
    assert 1 not in step(.5, boxes, 0).values()
    assert step(.6, boxes[::-1], 0)[1] == 1


def test_low_confidence_detections_are_dropped():
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[10.0, 10.0, 20.0, 20.0, 0.05, 0]])
    )
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    assert json.loads(pub.messages[0])["objects"] == []


@pytest.mark.parametrize("source_fps,target_fps,expected", [
    (9, 10, 90), (15, 10, 100), (16, 10, 100),
    (15, 15, 150), (16, 15, 150), (30, 15, 150),
])
def test_frame_throttle_keeps_its_rate_with_camera_jitter(
        monkeypatch, source_fps, target_fps, expected):
    import math

    now = 10.0
    monkeypatch.setattr(
        vop_plugin, "time", SimpleNamespace(time=time.time, monotonic=lambda: now)
    )
    node = vop_plugin._VOPNode(
        "/cam/rgb", _FakeModel(), confidence=0.3, fps=target_fps, node_suffix="frame_throttle"
    )
    message = _FakeCompressedImage()
    accepted = 0
    for index in range(source_fps * 10):
        now = 10 + index / source_fps + 0.0015 * math.sin(index * 2.4)
        node._image_cb(message)
        if not node._frame_queue.empty():
            assert node._frame_queue.get_nowait() is message
            accepted += 1
    assert expected - 1 <= accepted <= expected + 1


@pytest.mark.parametrize("width,height,preview_width,preview_height", [
    (200, 100, 200, 100),
    (1600, 800, 960, 480),
])
def test_stream_can_publish_tracking_preview_with_bboxes_disabled(
        width, height, preview_width, preview_height):
    import cv2

    plugin, executor = _plugin(
        {"publish_overlay": True, "publish_bbox": False},
        model=_FakeModel(rows=[[40, 40, 100, 90, 0.9, 1]]),
    )
    node = _node_with(plugin, executor)
    source = _FakeCompressedImage(frame_bytes(width, height))
    source.header.stamp = SimpleNamespace(sec=1_795_749_942, nanosec=123456)
    source.header.frame_id = "camera_rgb_optical_frame"
    node._image_cb(source)
    json_pub, image_pub = node.publishers
    assert _wait_until(lambda: bool(image_pub.raw_messages))
    assert image_pub.raw_messages[0].header.stamp == source.header.stamp
    assert image_pub.raw_messages[0].header.frame_id == "camera_rgb_optical_frame"
    result = json.loads(json_pub.messages[0])
    assert result["source_stamp_ns"] == "1795749942000123456"
    assert result["source_frame_id"] == "camera_rgb_optical_frame"
    detected = result["objects"][0]
    assert detected["track_id"] == 1
    assert "bbox" not in detected
    assert image_pub.topic == json_pub.topic + "/overlay_img"
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["topic_out"][1] == {"topic": image_pub.topic, "format": "image/jpeg"}
    jpeg = image_pub.messages[0]
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (preview_height, preview_width, 3)
    # The label touches the top edge. Its text rasterization and JPEG
    # artifacts differ across OpenCV builds, so check the unobstructed edge.
    y = round(90 * preview_height / height)
    x0, x1 = (round(x * preview_width / width) for x in (48, 93))
    bottom_edge = image[y - 2:y + 3, x0:x1]
    assert np.count_nonzero(bottom_edge.max(axis=2) > 100) >= x1 - x0


def test_independent_track_filter_matches_the_dense_kalman_update():
    box = np.array([10., 20., 60., 100.])
    track = _Track(box, class_id=0, now=0.0)
    mean = np.array([35., 60., 50., 80., 0., 0., 0., 0.])
    covariance = np.diag([8. ** 2] * 4 + [80. ** 2] * 4)
    identity = np.eye(8)
    observe = identity[:4]
    previous = 0.0
    for now, offsets in [(0.15, [4, 3, 7, 1]), (0.5, [11, -2, 8, 4]), (1.0, [21, 1, 19, 7])]:
        dt = now - previous
        transition = identity.copy()
        transition[:4, 4:] = np.eye(4) * dt
        acceleration = np.vstack((np.eye(4) * (dt ** 2 / 2), np.eye(4) * dt))
        covariance = transition @ covariance @ transition.T + mean[3] ** 2 * (
            acceleration @ acceleration.T
        )
        mean = transition @ mean
        track.predict(now)
        np.testing.assert_allclose(track.mean, mean, atol=1e-10)

        observed_box = box + offsets
        measurement = np.r_[(observed_box[:2] + observed_box[2:]) / 2,
                            observed_box[2:] - observed_box[:2]]
        noise = np.eye(4) * (0.05 * measurement[3]) ** 2
        cross = covariance @ observe.T
        gain = np.linalg.solve(observe @ cross + noise, cross.T).T
        mean += gain @ (measurement - observe @ mean)
        residual = identity - gain @ observe
        covariance = residual @ covariance @ residual.T + gain @ noise @ gain.T
        track.correct(observed_box, now)
        np.testing.assert_allclose(track.mean, mean, atol=1e-10)
        np.testing.assert_allclose(track._position_variance, covariance.diagonal()[:4])
        np.testing.assert_allclose(track._velocity_variance, covariance.diagonal()[4:])
        np.testing.assert_allclose(track._position_velocity_covariance, covariance[:4, 4:].diagonal())
        previous = now


def test_info_declares_overlay_for_configured_instance_before_start():
    plugin, _ = _plugin()
    plugin.dispatch("vop", {
        "action": "config", "instance_id": "preview-card", "publish_overlay": True,
    })
    base = {"action": "info", "input_topic": "/cam/rgb"}
    preview = plugin.dispatch("vop", dict(base, instance_id="preview-card"))
    plain = plugin.dispatch("vop", dict(base, instance_id="other-card"))
    assert preview["state"] == "idle"
    assert preview["instances"] == {}
    assert plain["topic_out"] == [{"topic": "/cam/rgb/objects", "format": "data/json"}]
    assert preview["topic_out"] == plain["topic_out"] + [
        {"topic": "/cam/rgb/objects/overlay_img", "format": "image/jpeg"},
    ]


def test_stream_uses_weak_boxes_without_publishing_them(monkeypatch):
    frame_time = 10.0
    monkeypatch.setattr(
        vop_plugin, "time", SimpleNamespace(time=time.time, monotonic=lambda: frame_time)
    )
    model = _FakeModel(rows=[[0, 0, 20, 20, 0.9, 1]])
    plugin, executor = _plugin(model=model)
    node = _node_with(plugin, executor)
    pub = node.publishers[0]
    frame = _FakeCompressedImage(frame_bytes(200, 100))

    def publish_frame(x, score):
        nonlocal frame_time
        frame_time += 0.25
        model._output[0, 0] = [x, 0, x + 20, 20, score, 1]
        expected = len(pub.messages) + 1
        node._image_cb(frame)
        assert _wait_until(lambda: len(pub.messages) >= expected)
        return json.loads(pub.messages[-1])["objects"]

    assert publish_frame(0, 0.9)[0]["track_id"] == 1
    for x in range(4, 25, 4):
        assert publish_frame(x, 0.2) == []
    assert publish_frame(28, 0.9)[0]["track_id"] == 1


# ── discoverability ──────────────────────────────────────────────────────────

def test_description_names_the_vocabulary_once_it_is_known():
    """The dashboard renders `description` and drops the rest of info.

    canvas.js keeps only `topic_out` from an info payload, so the `classes`
    list never reaches the card. Removing the `classes` config field took away
    the last thing the UI showed about what vop detects — the description is
    the one channel left.
    """
    plugin, _ = _plugin()          # vocabulary: person, door, forklift
    description = plugin.get_tools()[0]["description"]
    assert "3 classes" in description
    assert "person" in description
    assert "cannot be changed at runtime" in description


def test_description_falls_back_before_the_vocabulary_arrives():
    plugin, _ = _plugin()
    plugin._vocabulary = []
    assert plugin.get_tools() is vop_plugin.TOOLS


def test_get_tools_does_not_mutate_the_module_level_TOOLS():
    """A per-call rewrite must not leave the shared dict edited."""
    original = vop_plugin.TOOLS[0]["description"]
    plugin, _ = _plugin()
    plugin.get_tools()
    assert vop_plugin.TOOLS[0]["description"] == original


# ── one-shot recognition ─────────────────────────────────────────────────────

def _photo_plugin(tmp_path, rows=(), **cfg):
    """A plugin whose image roots are tmp_path and whose engine is already up."""
    base = {"image_roots": [str(tmp_path)], "max_image_bytes": 1 << 20}
    base.update(cfg)
    plugin, executor = _plugin(cfg=base, model=_FakeModel(rows=rows))
    return plugin, executor


def _write_frame(tmp_path, name="scene.jpg", marker=frame_bytes(200, 100)):
    path = tmp_path / name
    path.write_bytes(marker)
    return str(path)


def test_recognize_by_photo_reports_objects_without_any_instance(tmp_path):
    """The point of the action: answer about a picture with no camera running."""
    plugin, executor = _photo_plugin(
        tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    result = plugin.dispatch("vop", {
        "action": "recognize_by_photo", "image_path": _write_frame(tmp_path)})

    assert executor.nodes == []          # nothing was started
    assert result["ok"] is True
    assert result["count"] == 1
    obj = result["objects"][0]
    assert obj["name"] == "door"         # vocab index 1
    assert obj["position"] == [0.5, -0.5]
    assert obj["confidence"] == 0.9
    # The caller cannot see the frame, so the pixel box is the only way back
    # to where in the image this was.
    assert obj["bbox"] == [100.0, 0.0, 200.0, 50.0]
    assert result["image_size"] == [200, 100]


def test_recognize_by_photo_honours_a_per_call_confidence(tmp_path):
    plugin, _ = _photo_plugin(tmp_path, rows=[[10.0, 10.0, 20.0, 20.0, 0.4, 0]])
    photo = _write_frame(tmp_path)

    loose = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                    "image_path": photo, "confidence": 0.2})
    strict = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": photo, "confidence": 0.8})
    assert loose["count"] == 1
    assert strict["count"] == 0
    assert strict["confidence_threshold"] == 0.8


def test_recognize_by_photo_falls_back_to_the_card_confidence(tmp_path):
    plugin, _ = _photo_plugin(tmp_path, rows=[], confidence=0.55)
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["confidence_threshold"] == 0.55


def test_recognize_by_photo_refuses_a_path_outside_the_roots(tmp_path):
    plugin, _ = _photo_plugin(tmp_path)
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": "/etc/passwd"})
    assert result["ok"] is False
    assert result["reason"] == "bad_input"
    # Must name vop's own action, not "the _by_url action".
    assert "recognize_by_url" in result["detail"]


def test_recognize_by_photo_on_an_undecodable_file(tmp_path):
    plugin, _ = _photo_plugin(tmp_path)
    path = _write_frame(tmp_path, "junk.jpg", b"this is not an image")
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": path})
    assert result["ok"] is False
    assert "decode" in result["detail"]


def test_recognize_by_url_shares_the_photo_path(tmp_path, monkeypatch):
    import plugins.image_input as image_input
    monkeypatch.setattr(image_input, "fetch_url", lambda url, max_bytes: frame_bytes(200, 100))
    plugin, _ = _photo_plugin(tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]])
    result = plugin.dispatch("vop", {"action": "recognize_by_url",
                                     "url": "https://example.com/a.jpg"})
    assert result["ok"] is True
    assert result["source"] == "https://example.com/a.jpg"
    assert result["objects"][0]["name"] == "person"


# ── list_recognizable_objects ────────────────────────────────────────────────

def test_list_recognizable_objects_returns_the_frozen_vocabulary():
    plugin, _ = _plugin()
    result = plugin.dispatch("vop", {"action": "list_recognizable_objects"})
    assert result["ok"] is True
    assert result["count"] == 3
    assert result["objects"] == ["person", "door", "forklift"]
    assert result["frozen"] is True
    # The note is the actionable half: an agent that reads "not listed here
    # will never be detected" stops rephrasing and reports the limit.
    assert "cannot be changed at runtime" in result["note"]


def test_list_recognizable_objects_needs_no_engine():
    """It answers from the prefetched vocab.json, not from a loaded engine."""
    plugin, executor = _plugin()      # no model installed
    assert plugin._model is None
    assert plugin.dispatch("vop", {"action": "list_recognizable_objects"})["ok"] is True
    assert executor.nodes == []


def test_list_recognizable_objects_says_so_when_it_does_not_know_yet():
    plugin, _ = _plugin()
    plugin._vocabulary = []
    result = plugin.dispatch("vop", {"action": "list_recognizable_objects"})
    assert result["ok"] is False
    assert result["reason"] == "vocabulary_unavailable"


def test_the_new_actions_are_advertised_with_their_params():
    schema = vop_plugin.TOOLS[0]["inputSchema"]
    actions = set(schema["properties"]["action"]["enum"])
    assert {"recognize_by_photo", "recognize_by_url",
            "list_recognizable_objects"} <= actions
    params = schema["x-action-params"]
    assert params["recognize_by_photo"]["params"] == ["image_path", "confidence"]
    assert params["recognize_by_url"]["params"] == ["url", "confidence"]
    # The card renders a file picker only for format=file + uploadTo=mcp.
    image_path = schema["properties"]["image_path"]
    assert image_path["format"] == "file"
    assert image_path["uploadTo"] == "mcp"


def test_start_without_a_topic_comes_up_on_demand():
    """A card with no camera still starts, as tts's does.

    It loads the engine and owns a publisher; it just has nothing to subscribe
    to. Before this it raised, so a photo-only card could never show `running`.
    """
    plugin, executor = _plugin(model=_FakeModel())
    result = plugin.dispatch("vop", {"action": "start"})

    assert result["state"] == "running"
    assert result["mode"] == "on_demand"
    assert result["input"] == ""
    assert result["output"] == vop_plugin.DEFAULT_OUTPUT_TOPIC
    assert len(executor.nodes) == 1
    # No topic means no subscription and no frame worker to feed.
    assert executor.nodes[0].subscriptions == []


def test_start_with_a_topic_still_subscribes():
    plugin, executor = _plugin(model=_FakeModel())
    result = plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert result["mode"] == "stream"
    assert result["output"] == "/cam/rgb/objects"
    assert len(executor.nodes[0].subscriptions) == 1


def test_the_topic_less_instance_is_keyed_apart_from_a_stream_one():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start"})
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 2
    assert set(plugin._nodes) == {"_default", "/cam/rgb"}


def test_a_one_shot_result_is_echoed_onto_a_running_cards_topic(tmp_path):
    """The reason a topic-less card is startable: the canvas shows flow."""
    plugin, executor = _photo_plugin(
        tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]])
    plugin.dispatch("vop", {"action": "start"})
    node = executor.nodes[0]

    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    # Asserted on the bus, not on a field in the reply: where the echo went is
    # plumbing, not an answer, so it is no longer reported back.
    assert "published_to" not in result
    published = json.loads(node.publishers[0].messages[-1])
    assert published["objects"] == result["objects"]
    assert node.publishers[0].topic == vop_plugin.DEFAULT_OUTPUT_TOPIC


def test_a_one_shot_result_without_any_running_card_publishes_nothing(tmp_path):
    plugin, executor = _photo_plugin(tmp_path, rows=[[1.0, 1.0, 2.0, 2.0, 0.9, 0]])
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["ok"] is True
    # Checked on the executor, not by the absence of a reply field — that
    # field is gone now, so asserting on it would pass vacuously.
    assert executor.nodes == []


def test_the_loading_reply_names_the_right_output_topic():
    """It built "None/objects" — the topic was derived inline from a None."""
    executor = _FakeExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", executor)
    plugin._vocabulary = ["person"]
    result = plugin.dispatch("vop", {"action": "start"})   # engine not loaded
    assert result["state"] == "loading"
    assert result["output"] == vop_plugin.DEFAULT_OUTPUT_TOPIC
    assert result["input"] == ""


@pytest.mark.parametrize("topic,expected", [
    ("/cam/rgb", "/cam/rgb/objects"),
    ("", "/perception/vop"),
    (None, "/perception/vop"),
])
def test_output_topic_derivation_is_one_function(topic, expected):
    assert vop_plugin.output_topic_for(topic) == expected


def test_retire_leaves_the_executor_before_destroying_anything():
    """Order matters: destroying a handle the executor still holds kills spin.

    rclpy raises `InvalidHandle: cannot use Destroyable because destruction was
    requested` from the executor's own thread, which took down every
    subscription in the process — ASR, OCR and vop — while the MCP server kept
    answering, so the service looked healthy and simply stopped perceiving.
    """
    order = []

    class _RecordingExecutor(_FakeExecutor):
        def remove_node(self, node):
            order.append("remove_node")
            super().remove_node(node)

    executor = _RecordingExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", executor)
    plugin._vocabulary = ["person", "door", "forklift"]
    plugin._model = _FakeModel()
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})

    node = executor.nodes[0]
    original_destroy = node.destroy_node
    def _tracking_destroy():
        order.append("destroy_node")
        original_destroy()
    node.destroy_node = _tracking_destroy
    node.destroy_subscription = lambda sub: order.append("destroy_subscription")

    plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})

    assert "destroy_subscription" not in order, (
        "stop() must not destroy the subscription — destroy_node does it after "
        "the node has left the executor"
    )
    assert order == ["remove_node", "destroy_node"]


# ── payload fields ───────────────────────────────────────────────────────────

def test_published_payload_carries_count_and_latency():
    """Mirrors plugins/face.py: a consumer should not have to len() the list,
    and latency is the number an operator actually watches."""
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]]))
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 1
    assert payload["count"] == len(payload["objects"])
    assert isinstance(payload["latency_ms"], int)
    assert payload["latency_ms"] >= 0
    # `timestamp` keeps its name — face calls it `ts`, but renaming vop's would
    # break every existing reader of {topic}/objects.
    assert "timestamp" in payload


def test_an_empty_detection_still_reports_count_zero():
    plugin, executor = _plugin(model=_FakeModel(rows=[]))
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 0
    assert payload["objects"] == []
    assert "latency_ms" in payload


def test_the_one_shot_reply_reports_the_same_two_numbers(tmp_path):
    """The MCP reply and {topic}/objects must not disagree about a frame."""
    plugin, executor = _photo_plugin(
        tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]])
    plugin.dispatch("vop", {"action": "start"})
    node = executor.nodes[0]

    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["count"] == 1
    assert isinstance(result["latency_ms"], int)

    published = json.loads(node.publishers[0].messages[-1])
    assert published["count"] == result["count"]
    assert "latency_ms" in published
