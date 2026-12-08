"""
tests/test_vop_plugin.py — vop lifecycle, model-name aliasing, and the
frozen-vocabulary rejection paths (host-side, no GPU).

ROS stubs come from vision_stubs (installed by conftest before collection).
Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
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
    ("ovdeim-m-768", "ovdeim-m-768"),
    ("", "yoloe-26s-seg"),
])
def test_legacy_model_names_still_resolve(configured, expected):
    """A card saved before the model switch must not become state: error."""
    assert vop_plugin.canonical_model_name(configured) == expected


def test_explicit_engine_path_keeps_its_suffix():
    """An explicit engine path is a dev-box escape hatch, not an alias miss.

    `_resolve_engine` only takes the configured-file branch while the name still
    ends in `.engine`, so stripping the suffix would make every such config
    quietly miss the local file branch.
    """
    assert vop_plugin.canonical_model_name("/models/custom.engine") == "/models/custom.engine"


# ── model registry and switching ─────────────────────────────────────────────

def test_every_bundled_model_is_offered_on_the_card():
    """The card's choice and the downloader's rows are one list."""
    from utils.model_downloader import VOP_MODEL_BUNDLES

    schema = vop_plugin.TOOLS[0]["configSchema"]["properties"]["model"]
    assert schema["enum"] == list(VOP_MODEL_BUNDLES)
    assert {"yoloe-26s-seg", "ovdeim-m-768"} <= set(schema["enum"])
    assert schema["default"] == vop_plugin.DEFAULT_MODEL == "yoloe-26s-seg"
    assert schema["scope"] == "shared"


def test_each_model_downloads_into_its_own_directory(monkeypatch):
    """Every bundle ships a vocab.json; sharing a directory would make two
    models overwrite each other's on every switch."""
    import utils.model_downloader as md

    seen = []
    monkeypatch.setattr(md, "ensure_verified_bundle",
                        lambda name, model_dir, base_url, files, progress_cb=None:
                        seen.append((model_dir, base_url, files)) or {})
    monkeypatch.setattr(md, "require_models_subpath", lambda path: path)
    for model in md.VOP_MODEL_BUNDLES:
        for family in ("jp61", "jp511"):
            md.ensure_vop_model("/models/vop", model=model, family=family)
    assert len(seen) == 2 * len(md.VOP_MODEL_BUNDLES)
    for model_dir, base_url, files in seen:
        model = model_dir.rsplit("/", 1)[1]
        assert model_dir == f"/models/vop/{model}"
        assert base_url.startswith("https://")
        assert "vocab.json" in files
        assert any(name.endswith(".engine") for name in files)
        for meta in files.values():
            assert int(meta["size"]) > 0
            assert len(meta["sha256"]) == 64


def test_an_unknown_model_is_refused_by_the_downloader():
    import utils.model_downloader as md

    with pytest.raises(ValueError, match="Unknown vop model"):
        md.ensure_vop_model("/models/vop", model="nonexistent-detector")


def test_config_switches_the_model_and_stops_running_instances():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 1

    reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})

    assert reply["status"] == "configured"
    assert reply["model"] == "ovdeim-m-768"
    assert reply["stopped_instances"] == ["/cam/rgb"]
    assert "model" not in reply["config"]
    assert executor.nodes == [] and plugin._nodes == {}
    # The old engine is dropped, so the next start loads the new one.
    assert plugin._model is None
    assert plugin._model_name == "ovdeim-m-768"
    assert plugin._vocabulary == []


def test_config_with_an_instance_id_still_switches_the_shared_model():
    plugin, _ = _plugin(model=_FakeModel())
    reply = plugin.dispatch("vop", {"action": "config", "instance_id": "cam",
                                    "model": "ovdeim-m-768", "fps": 3})
    assert plugin._model_name == "ovdeim-m-768"
    assert plugin._instance_configs["cam"] == {"fps": 3}
    assert reply["model"] == "ovdeim-m-768"


def test_config_to_the_current_model_keeps_the_engine():
    model = _FakeModel()
    plugin, executor = _plugin(model=model)
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    plugin.dispatch("vop", {"action": "config", "model": "yoloe-26s-seg"})
    assert plugin._model is model
    assert len(executor.nodes) == 1
    plugin.dispatch("vop", {"action": "stop"})


def test_an_unknown_model_in_config_changes_nothing():
    model = _FakeModel()
    plugin, _ = _plugin(model=model)
    reply = plugin.dispatch("vop", {"action": "config", "model": "nonexistent-detector",
                                    "fps": 2})
    assert reply["status"] == "error"
    assert "ovdeim-m-768" in reply["message"]
    assert plugin._model is model
    assert plugin._model_name == "yoloe-26s-seg"
    assert plugin._fps != 2


def test_a_switch_during_a_load_is_refused():
    plugin, _ = _plugin()
    plugin._model_loading = True
    reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert reply["status"] == "error"
    assert plugin._model_name == "yoloe-26s-seg"


def test_prefetch_vocabulary_ignores_stale_result_after_model_switch(monkeypatch, tmp_path):
    """A slow vocab download started for the old model must not overwrite
    the vocabulary slot after a switch to another model."""
    import utils.model_downloader as md

    old_vocab = tmp_path / "vocab.json"
    old_vocab.write_text(json.dumps({"classes": ["old_only"]}), encoding="utf-8")

    plugin, _ = _plugin()
    plugin._vocabulary = []

    def fake_ensure(name, model_dir, base_url, files, progress_cb=None):
        # Simulate model switch happening while the download was in flight.
        plugin._model_name = "ovdeim-m-768"
        return {"vocab.json": str(old_vocab)}

    monkeypatch.setattr(md, "ensure_verified_bundle", fake_ensure)
    monkeypatch.setattr(md, "require_models_subpath", lambda path: path)
    monkeypatch.setattr(md, "select_bundle_family", lambda bundles, family=None: "jp61")

    plugin._prefetch_vocabulary()
    assert plugin._vocabulary == []


def test_info_while_loading_surfaces_download_progress():
    """Card polling via info() must show live download progress instead of a fixed string."""
    plugin, _ = _plugin()
    plugin._model = None
    plugin._model_name = "ovdeim-m-768"
    plugin._model_loading = True
    plugin._model_load_status = "Downloading ovdeim-m-768: 42% (19 / 45 MB)"
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["state"] == "loading"
    assert "42%" in info["desc"]
    assert "ovdeim-m-768" in info["desc"]

    plugin._model_load_status = None
    fallback = plugin.dispatch("vop", {"action": "info"})
    assert fallback["state"] == "loading"
    assert "ovdeim-m-768" in fallback["desc"]


def test_one_shot_cold_load_exposes_download_progress_in_info(monkeypatch, tmp_path):
    """A cold recognize_by_photo download must report state=loading + live progress in info()."""
    import plugins.vision_runtime as vr

    img_path = tmp_path / "scene.jpg"
    img_path.write_bytes(frame_bytes(64, 64))

    plugin, _ = _plugin(cfg={"model": "ovdeim-m-768", "image_roots": [str(tmp_path)]})
    plugin._model = None

    entered = threading.Event()
    release = threading.Event()

    def slow_resolve():
        plugin._model_load_status = "Downloading ovdeim-m-768: 55% (25 / 45 MB)"
        entered.set()
        assert release.wait(timeout=5.0)
        return "/tmp/fake.engine", ["person", "cup"]

    fake_session = _FakeModel(rows=[(10, 10, 40, 40, 0.9, 0)])
    fake_session.class_names = lambda: ["person", "cup"]

    monkeypatch.setattr(plugin, "_resolve_engine", slow_resolve)
    monkeypatch.setattr(vr, "VisionEngineSession", lambda path: fake_session)

    box = {}

    def run_photo():
        box["reply"] = plugin.dispatch("vop", {
            "action": "recognize_by_photo",
            "image_path": str(img_path),
        })

    worker = threading.Thread(target=run_photo, daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        info = plugin.dispatch("vop", {"action": "info"})
        assert info["state"] == "loading"
        assert "55%" in info["desc"]
        assert "ovdeim-m-768" in info["desc"]

        # A concurrent model switch during the one-shot load must be refused.
        refused = plugin.dispatch("vop", {"action": "config", "model": "yoloe-26s-seg"})
        assert refused["status"] == "error"
        assert plugin._model_name == "ovdeim-m-768"
    finally:
        release.set()
        worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert box["reply"]["ok"] is True
    assert box["reply"]["count"] == 1
    after = plugin.dispatch("vop", {"action": "info"})
    assert after["state"] == "idle"


def test_switch_does_not_retire_nodes_when_refused_and_blocks_concurrent_load(monkeypatch):
    """A rejected switch must leave running instances intact, and a switch that
    claims teardown must not be preempted into a destructive partial failure."""
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 1

    # Case 1: load already in progress -> refused with zero nodes retired.
    plugin._model_loading = True
    refused = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert refused["status"] == "error"
    assert len(executor.nodes) == 1
    assert "/cam/rgb" in plugin._nodes
    plugin._model_loading = False

    # Case 2: a concurrent start/load arrives mid-teardown -> switch still
    # completes cleanly without returning an error after retiring /cam/rgb.
    orig_retire = plugin._retire_node
    concurrent_results = {}

    def retire_with_concurrent_load(key):
        res = orig_retire(key)
        concurrent_results["start"] = plugin.dispatch(
            "vop", {"action": "start", "input_topic": "/cam/other"}
        )
        try:
            plugin._model = None
            plugin._ensure_model()
            concurrent_results["ensure"] = "loaded"
        except RuntimeError as exc:
            concurrent_results["ensure"] = str(exc)
        return res

    monkeypatch.setattr(plugin, "_retire_node", retire_with_concurrent_load)
    reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert reply["status"] == "configured"
    assert reply["model"] == "ovdeim-m-768"
    assert reply["stopped_instances"] == ["/cam/rgb"]
    assert concurrent_results["start"]["state"] == "loading"
    assert "switch in progress" in concurrent_results["ensure"]
    assert plugin._nodes == {}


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

def _stamped(width, sec, nanosec=0, frame_id=""):
    msg = _FakeCompressedImage(frame_bytes(width, 100))
    msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nanosec
    msg.header.frame_id = frame_id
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
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")
    assert overlay_pub is not None
    overlay_pub.subscription_count = 1

    node._image_cb(_stamped(100, 1, 100_000_000, "cam_a"))
    assert inferring.wait(timeout=2)
    node._image_cb(_stamped(200, 2, 200_000_000, "cam_b"))
    node._image_cb(_stamped(400, 3, 300_000_000, "cam_c"))  # Replaces frame B in the one-slot queue.
    release.set()

    pub = node.publishers[0]
    assert _wait_until(lambda: len(pub.messages) >= 2 and len(overlay_pub.raw_messages) >= 2)
    payloads = [json.loads(m) for m in pub.messages]
    assert len(payloads) == 2
    assert all(p["timestamp"] > 1e9 for p in payloads)
    # Each JSON result carries its own frame's stamp: the 400 px frame is stamped 3.3.
    assert [(p["image_stamp"], p["objects"][0]["position"][0])
            for p in payloads] == [(1.1, -0.5), (3.3, -0.875)]
    # Overlay preview messages also carry A and C's exact headers, never dropped frame B.
    assert len(overlay_pub.raw_messages) == 2
    assert all(m.format == "jpeg" and bool(m.data) for m in overlay_pub.raw_messages)
    assert [(m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id)
            for m in overlay_pub.raw_messages] == [
        (1, 100_000_000, "cam_a"),
        (3, 300_000_000, "cam_c"),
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


# ── detection overlay video preview ──────────────────────────────────────────

def _publisher(node, topic):
    for pub in node.publishers:
        if pub.topic == topic:
            return pub
    return None


@pytest.mark.parametrize("topic,expected", [
    ("/cam/rgb", "/cam/rgb/objects/overlay_img"),
    ("", "/perception/vop/overlay_img"),
    (None, "/perception/vop/overlay_img"),
])
def test_overlay_topic_derivation(topic, expected):
    assert vop_plugin.overlay_topic_for(topic) == expected


def test_tools_schema_exposes_publish_overlay_default_true():
    schema = vop_plugin.TOOLS[0]["configSchema"]["properties"]["publish_overlay"]
    assert schema["type"] == "boolean"
    assert schema["default"] is True
    assert schema["scope"] == "instance"
    formats = [t["format"] for t in vop_plugin.TOOLS[0]["topic_out"]]
    assert formats == ["data/json", "image/jpeg"]


def test_stream_publishes_overlay_jpeg_with_drawn_boxes_and_preserved_header():
    import cv2

    plugin, executor = _plugin(
        model=_FakeModel(rows=[[40.0, 30.0, 140.0, 80.0, 0.92, 1]])
    )
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]

    json_pub = node.publishers[0]
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")
    assert overlay_pub is not None
    overlay_pub.subscription_count = 1

    blank = np.zeros((100, 200, 3), dtype=np.uint8)
    ok, raw = cv2.imencode(".jpg", blank)
    assert ok
    msg = _FakeCompressedImage(raw.tobytes())
    msg.header.stamp.sec = 123
    msg.header.stamp.nanosec = 456_000_000
    msg.header.frame_id = "head_cam"
    node._image_cb(msg)

    assert _wait_until(lambda: bool(json_pub.messages) and bool(overlay_pub.raw_messages))
    payload = json.loads(json_pub.messages[0])
    assert payload["timestamp"] > 1e9
    assert payload["image_stamp"] == 123.456

    out_msg = overlay_pub.raw_messages[0]
    assert out_msg.format == "jpeg"
    assert out_msg.header.stamp.sec == 123
    assert out_msg.header.stamp.nanosec == 456_000_000
    assert out_msg.header.frame_id == "head_cam"

    decoded = cv2.imdecode(np.frombuffer(out_msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (100, 200, 3)
    # Drawn border along top/bottom box edge must modify the black frame.
    assert decoded[30, 90].any()
    plugin.dispatch("vop", {"action": "stop"})


def test_unstamped_frame_omits_image_stamp_and_publishes_overlay_with_frame_id():
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[20.0, 20.0, 80.0, 80.0, 0.9, 0]])
    )
    node = _node_with(plugin, executor)
    json_pub = node.publishers[0]
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")
    assert overlay_pub is not None
    overlay_pub.subscription_count = 1

    node._image_cb(_stamped(160, 0, 0, "unstamped_cam"))
    assert _wait_until(lambda: bool(json_pub.messages) and bool(overlay_pub.raw_messages))

    payload = json.loads(json_pub.messages[0])
    assert "image_stamp" not in payload
    assert payload["timestamp"] > 1e9

    out_msg = overlay_pub.raw_messages[0]
    assert out_msg.format == "jpeg" and bool(out_msg.data)
    assert out_msg.header.stamp.sec == 0
    assert out_msg.header.stamp.nanosec == 0
    assert out_msg.header.frame_id == "unstamped_cam"
    plugin.dispatch("vop", {"action": "stop"})


def test_empty_detections_still_publish_clean_overlay_frame():
    import cv2

    plugin, executor = _plugin(model=_FakeModel(rows=[]))
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")
    assert overlay_pub is not None

    node._image_cb(_FakeCompressedImage(frame_bytes(160, 120)))
    assert _wait_until(lambda: bool(overlay_pub.messages))
    decoded = cv2.imdecode(np.frombuffer(overlay_pub.messages[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (120, 160, 3)


def test_overlay_skips_encoding_when_no_subscribers():
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[20.0, 20.0, 80.0, 80.0, 0.9, 0]])
    )
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")
    overlay_pub.subscription_count = 0

    node._image_cb(_FakeCompressedImage(frame_bytes(160, 120)))
    json_pub = node.publishers[0]
    assert _wait_until(lambda: bool(json_pub.messages))
    assert overlay_pub.messages == []


def test_publish_overlay_false_disables_publisher_and_omits_topic_out():
    plugin, executor = _plugin(cfg={"publish_overlay": False}, model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    assert node._pub_overlay is None
    assert _publisher(node, "/cam/rgb/objects/overlay_img") is None

    info = plugin.dispatch("vop", {"action": "info", "input_topic": "/cam/rgb"})
    assert info["topic_out"] == [{"topic": "/cam/rgb/objects", "format": "data/json"}]
    inst = info["instances"]["/cam/rgb"]
    assert inst["publish_overlay"] is False
    assert inst["overlay_output"] is None


def test_config_publish_overlay_global_and_per_instance():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "config", "publish_overlay": False})
    assert plugin._publish_overlay is False
    plugin.dispatch("vop", {"action": "config", "instance_id": "cam1", "publish_overlay": True})
    plugin.dispatch("vop", {"action": "start", "instance_id": "cam1", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    assert node._pub_overlay is not None

    info = plugin.dispatch("vop", {"action": "info", "instance_id": "cam1"})
    assert info["topic_out"] == [
        {"topic": "/cam/rgb/objects", "format": "data/json"},
        {"topic": "/cam/rgb/objects/overlay_img", "format": "image/jpeg"},
    ]
    assert info["instances"]["cam1"]["overlay_output"] == "/cam/rgb/objects/overlay_img"


def test_publish_bbox_false_with_overlay_true_still_draws_boxes():
    import cv2

    plugin, executor = _plugin(
        cfg={"publish_bbox": False, "publish_overlay": True},
        model=_FakeModel(rows=[[40.0, 30.0, 140.0, 80.0, 0.9, 0]]),
    )
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")

    blank = np.zeros((100, 200, 3), dtype=np.uint8)
    ok, raw = cv2.imencode(".jpg", blank)
    assert ok
    node._image_cb(_FakeCompressedImage(raw.tobytes()))

    json_pub = node.publishers[0]
    assert _wait_until(lambda: bool(json_pub.messages) and bool(overlay_pub.messages))
    obj = json.loads(json_pub.messages[0])["objects"][0]
    assert "bbox" not in obj

    decoded = cv2.imdecode(np.frombuffer(overlay_pub.messages[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded[30, 90].any()


def test_on_demand_start_has_no_overlay_publisher():
    plugin, executor = _plugin(model=_FakeModel())
    result = plugin.dispatch("vop", {"action": "start"})
    assert result["overlay_output"] is None
    assert executor.nodes[0]._pub_overlay is None

    info = plugin.dispatch("vop", {"action": "info"})
    assert info["topic_out"] == [{"topic": vop_plugin.DEFAULT_OUTPUT_TOPIC, "format": "data/json"}]


def test_start_reservation_blocks_concurrent_model_switch_until_node_registered(monkeypatch):
    """A model switch arriving after start() passes the initial check must not
    snapshot `_nodes` early and leave an old-engine node alive under the new model."""
    old_model = _FakeModel()
    plugin, executor = _plugin(model=old_model)
    entered = threading.Event()
    release = threading.Event()
    orig_start_node = plugin._start_node

    def gated_start_node(node_key, input_topic, *args, **kwargs):
        entered.set()
        assert release.wait(3.0)
        return orig_start_node(node_key, input_topic, *args, **kwargs)

    monkeypatch.setattr(plugin, "_start_node", gated_start_node)
    start_reply = {}

    def run_start():
        start_reply["result"] = plugin.dispatch(
            "vop", {"action": "start", "input_topic": "/cam/race"}
        )

    t = threading.Thread(target=run_start)
    t.start()
    try:
        assert entered.wait(2.0)
        switch_reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
        assert switch_reply["status"] == "error"
        assert plugin._model_name == "yoloe-26s-seg"
        assert plugin._model is old_model
    finally:
        release.set()
        t.join(timeout=3.0)

    assert start_reply["result"]["state"] == "running"
    assert "/cam/race" in plugin._nodes
    assert plugin._nodes["/cam/race"]._model is old_model
    assert plugin._pending_starts == 0


def test_start_node_aborts_if_model_switching_or_generation_changed():
    """_start_node() must refuse registration if a switch is in progress or its
    model generation has already advanced."""
    plugin, executor = _plugin(model=_FakeModel())
    old_gen = plugin._model_gen

    # Switching in progress -> registration refused.
    plugin._model_switching = True
    assert plugin._start_node("/cam/sw", "/cam/sw", expected_gen=old_gen) is False
    assert plugin._nodes == {}
    assert executor.nodes == []
    plugin._model_switching = False

    # Model switched after start checked -> stale generation refused even if a
    # new model has already been loaded.
    plugin._model_gen = old_gen + 1
    assert plugin._start_node("/cam/stale", "/cam/stale", expected_gen=old_gen) is False
    assert plugin._nodes == {}
    assert executor.nodes == []


def test_bg_start_keeps_loading_guard_until_node_registered(monkeypatch):
    """Cold start must keep `_model_loading` set across `_ensure_model` -> `_start_node`
    so a concurrent model switch cannot drop the engine right before node creation."""
    from plugins import vision_runtime

    plugin, executor = _plugin(model=None)
    entered = threading.Event()
    release = threading.Event()
    orig_start_node = plugin._start_node

    class _FakeSession(_FakeModel):
        input_size = 640

        def __init__(self, _path):
            super().__init__()

        def class_names(self):
            return ["person"]

    def gated_start_node(node_key, input_topic, *args, **kwargs):
        entered.set()
        assert release.wait(3.0)
        return orig_start_node(node_key, input_topic, *args, **kwargs)

    monkeypatch.setattr(plugin, "_resolve_engine", lambda: ("/fake/model.engine", ["person"]))
    monkeypatch.setattr(vision_runtime, "VisionEngineSession", _FakeSession)
    monkeypatch.setattr(plugin, "_start_node", gated_start_node)

    reply = plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/cold"})
    assert reply["state"] == "loading"
    try:
        assert entered.wait(2.0)
        switch_reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
        assert switch_reply["status"] == "error"
        assert plugin._model_name == "yoloe-26s-seg"
    finally:
        release.set()

    assert _wait_until(lambda: not plugin._model_loading and "/cam/cold" in plugin._nodes)
    assert len(executor.nodes) == 1
    assert plugin._nodes["/cam/cold"]._model is plugin._model


def test_overlay_publish_failure_logs_are_throttled_and_reset_on_recovery(caplog):
    """Per-frame overlay publish errors log on 1st failure, error change, and every
    100th failure, then reset cleanly once publishing succeeds again."""
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[20.0, 20.0, 80.0, 80.0, 0.9, 0]])
    )
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    overlay_pub = _publisher(node, "/cam/rgb/objects/overlay_img")
    assert overlay_pub is not None

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    boxes = np.array([[20.0, 20.0, 80.0, 80.0]], dtype=np.float32)
    scores = np.array([0.9], dtype=np.float32)
    classes = np.array([0], dtype=np.int32)

    orig_publish = overlay_pub.publish
    failure_msg = ["disk full"]

    def failing_publish(_msg):
        raise RuntimeError(failure_msg[0])

    overlay_pub.publish = failing_publish
    with caplog.at_level("INFO", logger=vop_plugin.log.name):
        caplog.clear()
        for _ in range(105):
            node._publish_overlay_frame(frame, boxes, scores, classes)
        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "overlay publish failed" in r.message
        ]
        assert len(warnings) == 2
        assert "count=1" in warnings[0].message
        assert "count=100" in warnings[1].message

        # Changing the error message surfaces immediately.
        failure_msg[0] = "broken pipe"
        node._publish_overlay_frame(frame, boxes, scores, classes)
        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "overlay publish failed" in r.message
        ]
        assert len(warnings) == 3
        assert "broken pipe" in warnings[2].message

        # A successful publish resets failure tracking and logs recovery once.
        overlay_pub.publish = orig_publish
        node._publish_overlay_frame(frame, boxes, scores, classes)
        assert node._overlay_fail_count == 0
        assert len(overlay_pub.messages) == 1
        infos = [r for r in caplog.records if "overlay publish recovered" in r.message]
        assert len(infos) == 1

        # Next failure after recovery logs immediately as count=1 again.
        overlay_pub.publish = failing_publish
        node._publish_overlay_frame(frame, boxes, scores, classes)
        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "overlay publish failed" in r.message
        ]
        assert len(warnings) == 4
        assert "count=1" in warnings[3].message


def test_warm_one_shot_blocks_concurrent_model_switch_and_preserves_vocabulary(tmp_path):
    """A concurrent config(model=...) during a warm recognize_by_photo must be
    refused so old-engine class IDs are never resolved through a cleared or
    switched vocabulary and active streaming nodes are not retired."""
    old_model = _FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    plugin, executor = _photo_plugin(tmp_path, rows=[])
    plugin._model = old_model
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 1

    entered = threading.Event()
    release = threading.Event()
    orig_infer = old_model.infer

    def gated_infer(frame):
        entered.set()
        if not release.wait(3.0):
            raise TimeoutError("timed out waiting to release infer")
        return orig_infer(frame)

    old_model.infer = gated_infer
    photo = _write_frame(tmp_path)
    reply_box = {}
    err_box = {}

    def run_photo():
        try:
            reply_box["result"] = plugin.dispatch(
                "vop", {"action": "recognize_by_photo", "image_path": photo}
            )
        except Exception as exc:  # pragma: no cover - surfaced in main thread
            err_box["exc"] = exc

    t = threading.Thread(target=run_photo)
    t.start()
    try:
        assert entered.wait(2.0)
        switch_reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
        assert switch_reply["status"] == "error"
        assert plugin._model_name == "yoloe-26s-seg"
        assert plugin._model is old_model
        assert plugin._vocabulary == ["person", "door", "forklift"]
        assert "/cam/rgb" in plugin._nodes
        assert len(executor.nodes) == 1
    finally:
        release.set()
        t.join(timeout=3.0)

    assert "exc" not in err_box
    result = reply_box["result"]
    assert result["ok"] is True
    assert result["objects"][0]["name"] == "door"
    assert plugin._active_one_shots == 0

    # Once the in-flight one-shot finishes, switching models succeeds normally.
    after = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert after["status"] == "configured"
    assert after["model"] == "ovdeim-m-768"
    assert plugin._nodes == {}


def test_warm_recognize_by_url_shares_one_shot_switch_guard(tmp_path, monkeypatch):
    """recognize_by_url uses the same one-shot reservation as recognize_by_photo."""
    import plugins.image_input as image_input

    monkeypatch.setattr(
        image_input, "fetch_url", lambda url, max_bytes: frame_bytes(200, 100)
    )
    old_model = _FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    plugin, _ = _photo_plugin(tmp_path, rows=[])
    plugin._model = old_model

    entered = threading.Event()
    release = threading.Event()
    orig_infer = old_model.infer

    def gated_infer(frame):
        entered.set()
        if not release.wait(3.0):
            raise TimeoutError("timed out waiting to release infer")
        return orig_infer(frame)

    old_model.infer = gated_infer
    reply_box = {}
    err_box = {}

    def run_url():
        try:
            reply_box["result"] = plugin.dispatch(
                "vop", {"action": "recognize_by_url", "url": "https://example.com/a.jpg"}
            )
        except Exception as exc:  # pragma: no cover - surfaced in main thread
            err_box["exc"] = exc

    t = threading.Thread(target=run_url)
    t.start()
    try:
        assert entered.wait(2.0)
        switch_reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
        assert switch_reply["status"] == "error"
        assert plugin._model_name == "yoloe-26s-seg"
    finally:
        release.set()
        t.join(timeout=3.0)

    assert "exc" not in err_box
    assert reply_box["result"]["ok"] is True
    assert reply_box["result"]["objects"][0]["name"] == "door"
    assert plugin._active_one_shots == 0

    after = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert after["status"] == "configured"
    assert after["model"] == "ovdeim-m-768"


def test_failed_one_shot_infer_releases_reservation_for_subsequent_switch(tmp_path):
    """An exception inside model.infer() must release _active_one_shots so
    subsequent model switches are not permanently blocked."""
    bad_model = _FakeModel()

    def boom(_frame):
        raise RuntimeError("trt boom")

    bad_model.infer = boom
    plugin, _ = _photo_plugin(tmp_path, rows=[])
    plugin._model = bad_model
    photo = _write_frame(tmp_path)

    with pytest.raises(RuntimeError, match="trt boom"):
        plugin.dispatch("vop", {"action": "recognize_by_photo", "image_path": photo})

    assert plugin._active_one_shots == 0
    reply = plugin.dispatch("vop", {"action": "config", "model": "ovdeim-m-768"})
    assert reply["status"] == "configured"
    assert reply["model"] == "ovdeim-m-768"


def test_one_shot_refuses_during_switch_and_skips_retired_node_echo(tmp_path):
    """One-shot requests arriving mid-switch fail cleanly without leaking a
    reservation, and _publish_one_shot never publishes onto a retired node."""
    plugin, executor = _photo_plugin(tmp_path, rows=[[10.0, 10.0, 50.0, 50.0, 0.9, 0]])
    photo = _write_frame(tmp_path)

    plugin._model_switching = True
    busy = plugin.dispatch("vop", {"action": "recognize_by_photo", "image_path": photo})
    plugin._model_switching = False
    assert busy["ok"] is False
    assert busy["reason"] == "engine_unavailable"
    assert "switch in progress" in busy["detail"]
    assert plugin._active_one_shots == 0

    plugin.dispatch("vop", {"action": "start"})
    node = executor.nodes[0]
    pub = node.publishers[0]
    plugin._retire_node("_default")
    assert node._retired is True
    node.publish_objects([{"name": "person", "position": [0.0, 0.0], "confidence": 0.9}])
    assert pub.messages == []
    assert plugin._publish_one_shot("_default", [{"name": "person"}]) is None
