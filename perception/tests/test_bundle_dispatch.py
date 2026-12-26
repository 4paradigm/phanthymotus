"""
tests/test_bundle_dispatch.py — PerceptionBundle tool-name resolution.

`main.py` maps an incoming `tools/call` name onto a plugin by PREFIX. It used
to split on the first underscore, which made any PREFIX containing one
undispatchable: `face_recognition` resolved to a plugin called `face`, matched
nothing, and the tool was reported as unknown. This pins the longest-prefix
behaviour and that `dispatch` and `owns` agree, which `owns`'s docstring
promises.

Importing main.py needs the ROS stubs, hence vision_stubs.
"""

from __future__ import annotations

import io
import json
import sys
import types

import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (installs stubs, sets sys.path)


@pytest.fixture(scope="module")
def bundle_cls():
    """Import main.py without its optional heavy dependencies."""
    for name in ("yaml",):
        if name not in sys.modules:
            pytest.importorskip(name)
    import main
    return main.PerceptionBundle


class _StubPlugin:
    def __init__(self, prefix: str, tools: list[str] | None = None,
                 aliases: tuple[str, ...] = ()):
        self.PREFIX = prefix
        if aliases:
            self.ALIASES = aliases
        self._tools = tools or [prefix]
        self.calls: list[tuple[str, dict]] = []

    def get_tools(self):
        return [{"name": name} for name in self._tools]

    def dispatch(self, name, args):
        self.calls.append((name, args))
        return {"plugin": self.PREFIX, "name": name}


def _bundle(bundle_cls, *plugins):
    """A bundle with no config, wired to stub plugins directly."""
    bundle = bundle_cls.__new__(bundle_cls)
    bundle._plugins = list(plugins)
    return bundle


def test_single_word_prefix_still_resolves(bundle_cls):
    ocr = _StubPlugin("ocr")
    bundle = _bundle(bundle_cls, ocr)
    assert bundle.dispatch("ocr", {"action": "info"}) == {"plugin": "ocr", "name": "ocr"}
    assert ocr.calls[0][0] == "ocr"
    assert bundle.owns("ocr") is True


def test_underscored_prefix_resolves(bundle_cls):
    """The regression this resolver exists for."""
    face = _StubPlugin("face_recognition")
    bundle = _bundle(bundle_cls, face)
    result = bundle.dispatch("face_recognition", {"action": "info"})
    assert result == {"plugin": "face_recognition", "name": "face_recognition"}
    assert face.calls[0][0] == "face_recognition"
    assert bundle.owns("face_recognition") is True


def test_sub_tool_name_is_stripped_of_its_prefix(bundle_cls):
    asr = _StubPlugin("asr", ["asr", "asr_start"])
    bundle = _bundle(bundle_cls, asr)
    bundle.dispatch("asr_start", {})
    assert asr.calls[0][0] == "start"


def test_underscored_prefix_sub_tool(bundle_cls):
    face = _StubPlugin("face_recognition", ["face_recognition", "register"])
    bundle = _bundle(bundle_cls, face)
    bundle.dispatch("face_recognition_register", {})
    assert face.calls[0][0] == "register"


def test_longest_prefix_wins(bundle_cls):
    """A shorter prefix that is a prefix of a longer one must not shadow it."""
    face = _StubPlugin("face")
    face_recognition = _StubPlugin("face_recognition")
    for order in ((face, face_recognition), (face_recognition, face)):
        bundle = _bundle(bundle_cls, *order)
        assert bundle.dispatch("face_recognition", {})["plugin"] == "face_recognition"
        assert bundle.dispatch("face", {})["plugin"] == "face"


def test_unknown_tool_is_not_owned_and_dispatches_to_nothing(bundle_cls):
    bundle = _bundle(bundle_cls, _StubPlugin("ocr"))
    assert bundle.dispatch("lidar_scan", {}) is None
    assert bundle.owns("lidar_scan") is False


def test_partial_prefix_match_is_not_enough(bundle_cls):
    """`facelift` must not be routed to the `face` plugin."""
    bundle = _bundle(bundle_cls, _StubPlugin("face"))
    assert bundle.owns("facelift") is False
    assert bundle.dispatch("facelift", {}) is None


def test_owns_and_dispatch_never_disagree(bundle_cls):
    bundle = _bundle(
        bundle_cls,
        _StubPlugin("asr"), _StubPlugin("tts"), _StubPlugin("ocr"),
        _StubPlugin("vop"), _StubPlugin("face_recognition"),
    )
    names = [
        "asr", "asr_start", "tts", "tts_speak", "ocr", "vop",
        "face_recognition", "face_recognition_register_user_photo",
        "face", "facelift", "unknown_tool", "",
    ]
    for name in names:
        owned = bundle.owns(name)
        dispatched = bundle.dispatch(name, {}) is not None
        assert owned == dispatched, name


# ── aliases: a renamed tool keeps answering to its old name ──────────────────

def test_alias_dispatches_to_the_plugin(bundle_cls):
    """`vdp` was renamed to `visual_depth`; a card saved under the old name
    must keep working rather than come back `state: error` after a restart."""
    depth = _StubPlugin("visual_depth", aliases=("vdp",))
    bundle = _bundle(bundle_cls, depth)
    assert bundle.owns("vdp") is True
    assert bundle.dispatch("vdp", {"action": "info"})["plugin"] == "visual_depth"


def test_alias_sub_tool_resolves_to_the_bare_action(bundle_cls):
    depth = _StubPlugin("visual_depth", ["visual_depth", "start"], aliases=("vdp",))
    bundle = _bundle(bundle_cls, depth)
    bundle.dispatch("vdp_start", {})
    assert depth.calls[0][0] == "start"


def test_alias_is_not_advertised(bundle_cls):
    """The old name dispatches but must not appear in tools/list — otherwise
    the dashboard offers two cards for one plugin."""
    depth = _StubPlugin("visual_depth", ["visual_depth"], aliases=("vdp",))
    bundle = _bundle(bundle_cls, depth)
    assert {t["name"] for t in bundle.get_all_tools()} == {"visual_depth"}


def test_a_real_prefix_beats_another_plugins_alias(bundle_cls):
    """If some plugin ever claims a name another plugin aliases, the plugin
    that actually owns the name wins — longest match, then real prefix."""
    depth = _StubPlugin("visual_depth", aliases=("vdp",))
    legacy = _StubPlugin("vdp")
    for order in ((depth, legacy), (legacy, depth)):
        bundle = _bundle(bundle_cls, *order)
        assert bundle.dispatch("vdp", {})["plugin"] == "vdp"
        assert bundle.dispatch("visual_depth", {})["plugin"] == "visual_depth"


def test_get_all_tools_prefixes_sub_tools_only(bundle_cls):
    """A tool named exactly PREFIX keeps its name; others get PREFIX_ prepended.

    So a plugin declares sub-tools by their bare name (`start`, not
    `asr_start`), and every emitted name must route back to that plugin.
    """
    bundle = _bundle(
        bundle_cls,
        _StubPlugin("face_recognition", ["face_recognition"]),
        _StubPlugin("asr", ["asr", "start"]),
    )
    names = {tool["name"] for tool in bundle.get_all_tools()}
    assert names == {"face_recognition", "asr", "asr_start"}
    for name in names:
        assert bundle.owns(name), name


def test_point_locator_card_registration_and_dispatch(bundle_cls, tmp_path):
    from vision_stubs import _FakeExecutor

    plugins = {"echo_cancellation": {"enabled": False}, "audio_mixer": {"enabled": False}}
    executor = _FakeExecutor()
    assert not bundle_cls({"plugins": plugins}, executor).owns("point_locator")
    plugins["point_locator"] = {"enabled": True, "template_dir": str(tmp_path)}
    bundle = bundle_cls({"plugins": plugins}, executor)
    tool, = bundle.get_all_tools()
    assert (tool["name"], tool["type"], tool["multiInstance"]) == ("point_locator", "actuator", True)
    assert tool["topic_in"][0]["format"] == "image/jpeg" and not tool.get("topic_out")
    actions = tool["inputSchema"]["x-action-params"]
    for action in ("locate_by_stream", "locate_by_photo"):
        assert "template_name" in actions[action]["required"]
    assert bundle.dispatch("point_locator_locate_by_stream", {})["reason"] == "bad_input"
    assert bundle.dispatch("point_locator_list_templates", {})["templates"] == []
    assert not executor.nodes
    args = {"action": "start", "instance_id": "a", "input_topic": "/jpeg", "_trace_id": "test"}
    assert bundle.dispatch("point_locator", args)["state"] == "running"
    assert bundle.dispatch("point_locator_info", {"instance_id": "a"})["state"] == "running"
    bundle.shutdown()
    assert not executor.nodes


def _mcp_call(main, name, args):
    raw = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                      "params": {"name": name, "arguments": args}}).encode()
    responses = []
    handler = main.make_handler()
    request = handler.__new__(handler)
    request.path = "/mcp"
    request.headers = {"Content-Length": str(len(raw))}
    request.rfile = io.BytesIO(raw)
    request._send = lambda status, body: responses.append((status, json.loads(body)))
    request.do_POST()
    (status, reply), = responses
    assert status == 200 and reply["id"] == 7
    return reply["result"]["content"]


def test_visual_grid_registration_and_inline_capture(bundle_cls, tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import main
    from vision_stubs import _FakeExecutor

    executor = _FakeExecutor()
    plugins = {"echo_cancellation": {"enabled": False}, "audio_mixer": {"enabled": False}}
    assert not bundle_cls({"plugins": plugins}, executor).owns("visual_grid")
    monkeypatch.delenv("CONFIG_PATH", raising=False)
    config = main._load_config()["plugins"]["visual_grid"]
    plugins["visual_grid"] = {**config, "image_roots": [str(tmp_path)]}
    bundle = bundle_cls({"plugins": plugins}, executor)
    monkeypatch.setattr(main, "_bundle", bundle)
    tool, = bundle.get_all_tools()
    assert (tool["name"], tool["type"], tool["multiInstance"]) == ("visual_grid", "actuator", True)
    assert tool["topic_in"][0]["format"] == "image/jpeg" and not tool.get("topic_out")
    assert tool["configSchema"]["properties"]["window_s"]["scope"] == "instance"
    path = str(tmp_path / "camera.png")
    assert cv2.imwrite(path, np.zeros((100, 160, 3), np.uint8))
    text, image = _mcp_call(main, "visual_grid_capture_by_photo", {"image_path": path})
    assert text["type"] == "text" and json.loads(text["text"])["image_size"] == [160, 100]
    assert "_mcp_images" not in text["text"]
    assert image["type"] == "image" and image["mimeType"] == "image/jpeg"
    assert image["data"].startswith("/9j/") and not executor.nodes
    state = bundle.dispatch("visual_grid", {"action": "start", "input_topic": "/cam"})
    assert state["state"] == "running"
    bundle.shutdown()
    assert not executor.nodes


def test_mcp_images_never_enter_log_or_text_and_preserve_source(bundle_cls, monkeypatch, caplog):
    import main

    first = {"mimeType": "image/jpeg", "data": "cHJpdmF0ZQ=="}
    last = {"mimeType": "image/png", "data": "c2Vjb25k"}
    result = {"_mcp_images": [first, None, {}, {"data": "bad"}, {**first, "data": ""}, last],
              "ok": True}
    monkeypatch.setattr(main, "_bundle", types.SimpleNamespace(dispatch=lambda *_: result))
    caplog.set_level("INFO", logger=main.log.name)
    text, *images = _mcp_call(main, "visual_grid", {"action": "capture_by_stream"})
    assert json.loads(text["text"]) == {"ok": True}
    assert images == [{"type": "image", **first}, {"type": "image", **last}]
    assert "tools/call result" in caplog.text and "_mcp_images" not in caplog.text
    assert first["data"] not in caplog.text and last["data"] not in caplog.text
    assert "_mcp_images" in result
    result.clear()
    result["ok"] = False
    assert _mcp_call(main, "other", {}) == [{"type": "text", "text": json.dumps(result)}]
