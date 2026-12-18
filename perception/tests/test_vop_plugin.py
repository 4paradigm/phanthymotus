"""
tests/test_vop_plugin.py — vop lifecycle, model-name aliasing, and the
frozen-vocabulary rejection paths (host-side, no GPU).

ROS stubs come from vision_stubs (installed by conftest before collection).
Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
import os
import threading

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


def test_an_engine_path_keeps_its_suffix():
    """An explicit engine path is a dev-box escape hatch, not an alias miss.

    `_resolve_engine` only loads a configured path that ends in `.engine`, so
    stripping the suffix here made the escape hatch unreachable.
    """
    assert (vop_plugin.canonical_model_name("/models/custom.engine")
            == "/models/custom.engine")


def test_explicit_engine_loads_its_local_vocabulary(tmp_path):
    engine = tmp_path / "custom.engine"
    engine.touch()
    (tmp_path / "vocab.json").write_text(json.dumps({"classes": ["desk", "person"]}))

    plugin, _ = _plugin(cfg={"model": str(engine)})
    assert plugin._resolve_engine() == (str(engine), ["desk", "person"])

    plugin._vocabulary = []
    plugin._prefetch_vocabulary()
    assert plugin._vocabulary == ["desk", "person"]


def test_bundled_model_is_fetched_by_its_canonical_name(monkeypatch):
    """With no engine path configured, the bundle is looked up by model name.

    A regression passed `None` here, so every card failed with
    "Unknown vop model None" on every platform.
    """
    from utils import model_downloader
    asked = []

    def fake_ensure(model_dir, model, progress_cb=None):
        asked.append(model)
        return {"m.engine": "/models/vop/m.engine", "vocab.json": None}

    monkeypatch.setattr(model_downloader, "ensure_vop_model", fake_ensure)
    plugin, _ = _plugin(cfg={"model": "yolov8s-worldv2"})
    engine, _vocab = plugin._resolve_engine()
    assert asked == ["yoloe-26s-seg"] and engine == "/models/vop/m.engine"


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
         "color": "black gray neutral", "brightness": 0.0}
    ]


def test_low_confidence_detections_are_dropped():
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[10.0, 10.0, 20.0, 20.0, 0.05, 0]])
    )
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    assert json.loads(pub.messages[0])["objects"] == []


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
    assert published["timestamp"] > 1e9
    assert not {"source", "source_size", "image_stamp"} & published.keys()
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

def _stamped(width, sec, nanosec=0):
    msg = _FakeCompressedImage(frame_bytes(width, 100))
    msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nanosec
    msg.header.frame_id = f"camera_{width}@capture"
    return msg


@pytest.mark.parametrize("sec,nanosec,image_stamp", [(42, 125_000_000, 42.125), (0, 0, None)])
def test_published_payload_carries_count_latency_and_the_frame_stamp(sec, nanosec, image_stamp):
    """Mirrors plugins/face.py: a consumer should not have to len() the list,
    and latency is the number an operator actually watches."""
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]]))
    node = _node_with(plugin, executor)
    node._image_cb(_stamped(200, sec, nanosec))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 1
    assert payload["count"] == len(payload["objects"])
    assert isinstance(payload["latency_ms"], int)
    assert payload["latency_ms"] >= 0
    # `timestamp` stays the publication time: navi/track.py dedupes on it, and
    # an unstamped camera would make every result equal. The frame's own stamp
    # rides beside it, and only when the camera set one.
    assert payload["timestamp"] > 1e9
    assert payload.get("image_stamp") == image_stamp
    if image_stamp is None:
        assert "image_stamp" not in payload
    assert payload["source"] == {
        "frame_id": "camera_200@capture", "stamp_ns": sec * 1_000_000_000 + nanosec}
    assert payload["source_size"] == [200, 100]
    plugin.dispatch("vop", {"action": "stop"})


def test_the_frame_stamp_stays_with_its_frame_when_the_queue_overwrites():
    model = _FakeModel(rows=[[0.0, 0.0, 50.0, 50.0, 0.9, 0]])
    inferring, release = threading.Event(), threading.Event()
    infer = model.infer

    def slow_first(frame):
        if frame.shape[1] == 100:
            inferring.set()
            release.wait(timeout=5)
        return infer(frame)

    model.infer = slow_first
    plugin, executor = _plugin(model=model)
    node = _node_with(plugin, executor)
    node._frame_interval = 0
    node._image_cb(_stamped(100, 1))
    assert inferring.wait(timeout=2)
    node._image_cb(_stamped(200, 2))
    node._image_cb(_stamped(400, 3))  # Replaces frame 2 in the one-slot queue.
    release.set()

    pub = node.publishers[0]
    assert _wait_until(lambda: len(pub.messages) >= 2)
    # Each result carries its own frame's stamp: the 400 px frame is stamped 3.
    assert [(m["image_stamp"], m["objects"][0]["position"][0],
             m["source"], m["source_size"])
            for m in map(json.loads, pub.messages)] == [
        (1.0, -0.5, {"frame_id": "camera_100@capture", "stamp_ns": 1_000_000_000}, [100, 100]),
        (3.0, -0.875, {"frame_id": "camera_400@capture", "stamp_ns": 3_000_000_000}, [400, 100]),
    ]
    plugin.dispatch("vop", {"action": "stop"})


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


# ── choosing a model ─────────────────────────────────────────────────────────

def test_the_card_offers_every_bundled_model_and_nothing_else():
    from utils.model_downloader import VOP_MODEL_BUNDLES

    field = vop_plugin.TOOLS[0]["configSchema"]["properties"]["model"]
    assert field["enum"] == list(VOP_MODEL_BUNDLES)
    assert field["default"] == "yoloe-26s-seg"
    # Sidebar-only: every card runs the one engine (config-scope.js).
    assert field["scope"] == "tool"
    # Every model has an engine for both JetPack lines. DRIVE OS (dos70) has
    # engines for the default model only so far — picking another one there
    # fails at start with "No model bundle for TensorRT family dos70".
    assert all({"jp61", "jp511"} <= set(rows) for rows in VOP_MODEL_BUNDLES.values())
    assert all(set(rows) <= {"jp61", "jp511", "dos70"} for rows in VOP_MODEL_BUNDLES.values())
    assert "dos70" in VOP_MODEL_BUNDLES["yoloe-26s-seg"]


def test_each_model_downloads_into_its_own_directory(monkeypatch):
    """Every bundle ships a vocab.json, and the vocabularies differ."""
    from utils import model_downloader

    seen = []
    monkeypatch.setattr(model_downloader, "_ensure_vision_bundle",
                        lambda name, bundles, model_dir, family, progress_cb=None:
                        seen.append((name, model_dir)) or {})
    for model in model_downloader.VOP_MODEL_BUNDLES:
        model_downloader.ensure_vop_model("/models/vop", model=model)
    assert seen == [(f"vop/{m}", os.path.join("/models/vop", m))
                    for m in model_downloader.VOP_MODEL_BUNDLES]
    with pytest.raises(ValueError, match="Unknown vop model"):
        model_downloader.ensure_vop_model("/models/vop", model="nope")


def test_switching_model_retires_every_instance_and_drops_the_engine(monkeypatch):
    monkeypatch.setattr(vop_plugin.VideoObjectPerceptionPlugin,
                        "_prefetch_vocabulary", lambda self: None)
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/a"})
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/b"})
    nodes = list(executor.nodes)

    result = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})

    assert result["status"] == "configured" and "model" not in result["config"]
    assert executor.nodes == [] and all(n.destroyed for n in nodes)
    assert plugin._model is None and plugin._vocabulary == []
    assert plugin.dispatch("vop", {"action": "info"})["model"] == "ovdeim-m-768"


def test_switching_to_the_current_model_changes_nothing():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/a"})
    plugin.dispatch("vop", {"action": "config", "model": "yoloe-26s"})  # an alias
    assert len(executor.nodes) == 1 and plugin._model is not None


def test_an_unknown_model_is_refused_and_nothing_is_stopped():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/a"})
    result = plugin.dispatch("vop", {"action": "config", "model": "nope",
                                     "confidence": 0.9})
    assert result["status"] == "error" and "ovdeim-m-768" in result["message"]
    assert len(executor.nodes) == 1 and plugin._confidence == 0.3


def test_a_switch_is_refused_while_an_engine_is_loading():
    """The load holds `_model_lock` and is for the old name."""
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/a"})
    with plugin._model_lock:
        result = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert result["status"] == "error" and "loading" in result["message"]
    assert len(executor.nodes) == 1 and plugin._model_name == "yoloe-26s-seg"


def test_a_start_that_lost_its_engine_to_a_switch_starts_nothing():
    """A background start whose load finished just before a switch."""
    plugin, executor = _plugin()                 # no engine
    plugin._start_node("/cam/a", "/cam/a")
    assert executor.nodes == []


def test_a_switch_mid_recognition_keeps_the_old_engines_names(tmp_path, monkeypatch):
    """The ids came from the old engine, so they are named by its vocabulary."""
    monkeypatch.setattr(vop_plugin.VideoObjectPerceptionPlugin,
                        "_prefetch_vocabulary", lambda self: None)
    plugin, _ = _photo_plugin(tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    infer = plugin._model.infer

    def switch_then_infer(frame):
        assert plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"}
                               )["status"] == "configured"
        plugin._vocabulary = ["cat", "dog"]       # the new model's prefetch
        return infer(frame)

    plugin._model.infer = switch_then_infer
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["objects"][0]["name"] == "door"


# ── publish_overlay ──────────────────────────────────────────────────────────

def _overlay_node(cfg=None):
    plugin, executor = _plugin(cfg=cfg, model=_FakeModel(
        rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]]))
    return plugin, _node_with(plugin, executor)


def test_overlay_is_off_by_default_and_publishes_nothing():
    plugin, node = _overlay_node()
    assert node._pub_overlay is None
    assert [p.topic for p in node.publishers] == ["/cam/rgb/objects"]
    topics = [t["topic"] for t in plugin.dispatch("vop", {"action": "info"})["topic_out"]]
    assert topics == ["/cam/rgb/objects"]
    plugin.dispatch("vop", {"action": "stop"})


def test_overlay_draws_the_boxes_on_the_frame_with_its_own_header():
    import cv2

    plugin, node = _overlay_node({"publish_overlay": True})
    msg = _stamped(200, 7, 5)
    msg.header.frame_id = "cam_rgb"
    node._image_cb(msg)

    overlay = node.publishers[1]
    assert overlay.topic == "/cam/rgb/objects/overlay_img"
    assert _wait_until(lambda: bool(overlay.raw_messages))
    published = overlay.raw_messages[0]
    assert published.format == "jpeg"
    assert published.header is msg.header      # stamp and frame_id of that frame
    frame = cv2.imdecode(np.frombuffer(published.data, np.uint8), cv2.IMREAD_COLOR)
    assert frame.shape[:2] == (100, 200)
    if getattr(cv2, "__motus_fake__", False):
        assert ("door 0.90", (100, 12)) in cv2.__text_calls__
    info = plugin.dispatch("vop", {"action": "info"})
    assert {"topic": "/cam/rgb/objects/overlay_img", "format": "image/jpeg"} in info["topic_out"]
    assert info["instances"]["/cam/rgb"]["overlay_output"] == overlay.topic
    plugin.dispatch("vop", {"action": "stop"})


def test_a_topic_less_card_never_publishes_an_overlay():
    plugin, executor = _plugin(cfg={"publish_overlay": True}, model=_FakeModel())
    plugin.dispatch("vop", {"action": "start"})
    assert executor.nodes[0]._pub_overlay is None


@pytest.mark.parametrize("frame_id,accepted", [
    ("motus.capture/1|broken", False),
    ("motus.capture/1|cam|rgb|" + "a" * 32 + "|0|host_read|" + "b" * 32, False),
    ("motus.capture/1|cam|rgb|" + "a" * 32 + "|1|host_read|" + "b" * 32, True),
    ("legacy_camera", True),
])
def test_invalid_capture_is_filtered_before_queueing(frame_id, accepted):
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    plugin.dispatch("vop", {"action": "stop"})
    message = _stamped(200, 7)
    message.header.frame_id = frame_id
    node._image_cb(message)
    assert (not node._frame_queue.empty()) is accepted
    if accepted:
        data, header = node._frame_queue.get_nowait()
        assert data is message.data
        assert header is message.header
    else:
        assert node._last_inference_time == 0


def test_publish_objects_accepts_image_stamp_header_and_optional_size():
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    header = _stamped(200, 7).header
    node._publish_objects([], image_stamp=7.0, header=header, size=(200, 100))
    payload = json.loads(node.publishers[0].messages[-1])
    assert payload["image_stamp"] == 7.0
    assert payload["source"] == {"frame_id": "camera_200@capture", "stamp_ns": 7_000_000_000}
    assert payload["source_size"] == [200, 100]
    node._publish_objects([], header=header)
    payload = json.loads(node.publishers[0].messages[-1])
    assert payload["source"]["frame_id"] == header.frame_id
    assert "source_size" not in payload
    plugin.dispatch("vop", {"action": "stop"})



def test_one_shot_without_header_publishes_with_an_in_memory_image(monkeypatch):
    # Stub only image loading; exercise recognition and the real publish path.
    monkeypatch.setattr(vop_plugin, "load_image_bytes",
                        lambda args, cfg, url_action:
                        (frame_bytes(200, 100), "memory.jpg"))
    plugin, executor = _plugin(model=_FakeModel(
        rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]]))
    plugin.dispatch("vop", {"action": "start"})
    try:
        result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                         "image_path": "memory.jpg"})
        assert result["ok"] is True
        payload = json.loads(executor.nodes[0].publishers[0].messages[-1])
        assert payload["objects"] == result["objects"]
        assert payload["count"] == 1
        assert payload["timestamp"] > 1e9
        assert not {"source", "source_size", "image_stamp"} & payload.keys()
    finally:
        plugin.dispatch("vop", {"action": "stop"})
