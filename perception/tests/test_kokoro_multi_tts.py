"""Tests for kokoro-multi-trt voicepacks, schema coexistence, and guards."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
import types

import numpy as np
import pytest

from vision_stubs import _FakeExecutor, _FakeString, _wait_until  # noqa: F401

import plugins.kokoro_multi_tts as kmt  # noqa: E402
import plugins.tts as tts  # noqa: E402


# ── resolve_voicepack ────────────────────────────────────────────────────────


@pytest.mark.parametrize("idx,label,slug", [
    (0, "明亮亲和", "01_mingliang"),
    (1, "温润舒缓", "02_wenrun"),
    (2, "阳光活力", "03_yangguang"),
    (3, "温暖从容", "04_wennuan"),
    (4, "睿智轻熟", "05_ruizhi"),
    (5, "沉稳青年", "06_chenwen"),
])
def test_resolve_voicepack_accepts_labels_slugs_prefixes_and_indices(idx, label, slug):
    assert kmt.resolve_voicepack(label) == slug
    assert kmt.resolve_voicepack(slug) == slug
    assert kmt.resolve_voicepack(slug.upper()) == slug
    assert kmt.resolve_voicepack(idx) == slug
    assert kmt.resolve_voicepack(str(idx)) == slug
    num = f"{idx + 1:02d}"
    for sep in ("", "_", "-", " "):
        assert kmt.resolve_voicepack(f"{num}{sep}{label}") == slug


def test_resolve_voicepack_defaults():
    assert kmt.resolve_voicepack(None) == kmt.DEFAULT_VOICEPACK_SLUG
    assert kmt.resolve_voicepack("") == kmt.DEFAULT_VOICEPACK_SLUG
    assert kmt.resolve_voicepack("   ") == kmt.DEFAULT_VOICEPACK_SLUG
    assert kmt.resolve_voicepack(None, available={"03_yangguang": 1}) == "03_yangguang"


@pytest.mark.parametrize("bad", [True, False, -1, 6, "6", "unknown_voice", "张三"])
def test_resolve_voicepack_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        kmt.resolve_voicepack(bad)


def test_resolve_voicepack_rejects_unavailable_slug():
    with pytest.raises(ValueError):
        kmt.resolve_voicepack("沉稳青年", available={"01_mingliang": 1})


# ── KokoroMultiTTSAdapter zero-reload & legacy compatibility ──────────────────


class _StubFrontend:
    def __init__(self, root):
        self.root = Path(root)

    def detect_language(self, text):
        return "en"

    def bilingual_sentence_groups(self, text, inherited):
        return []

    def iter_phonemes(self, text, language):
        yield "hˈI."


class _StubKokoroTRT:
    instances = []

    def __init__(self, encoder_plan, acoustic_plan, *, vocoder_plan, device_id=0):
        self.calls = []
        type(self).instances.append(self)

    def infer(self, tokens, style, speed):
        self.calls.append(np.array(style, copy=True))
        duration = np.ones((tokens.shape[1],), dtype=np.int64)
        audio = np.zeros((1, 600 * int(duration.sum())), dtype=np.float32)
        return audio, duration

    def close(self):
        pass


def _write_vocab(root: Path):
    vocab = {" ": 16, ".": 4, "h": 50, "ˈ": 156, "I": 51}
    (root / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")


def test_adapter_zero_reload_voicepack_switching(tmp_path, monkeypatch):
    _StubKokoroTRT.instances = []
    monkeypatch.setattr(kmt, "Frontend", _StubFrontend)
    monkeypatch.setattr(kmt, "KokoroTRT", _StubKokoroTRT)

    _write_vocab(tmp_path)
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    manifest_voicepacks = {}
    for idx, (label, slug) in enumerate(kmt.VOICEPACKS):
        vec = np.full((1, 256), float(idx + 1), dtype=np.float32)
        rel = f"voices/{slug}.npy"
        np.save(tmp_path / rel, vec)
        manifest_voicepacks[slug] = {"file": rel, "label": label}

    (tmp_path / "manifest.json").write_text(json.dumps({
        "sample_rate": 24000,
        "precision": "float32",
        "jetpack": "6.1",
        "default_voicepack": "01_mingliang",
        "voicepacks": manifest_voicepacks,
    }), encoding="utf-8")

    adapter = kmt.KokoroMultiTTSAdapter(tmp_path)
    assert len(_StubKokoroTRT.instances) == 1
    assert adapter.voicepack == "01_mingliang"
    assert adapter.voicepack_label == "明亮亲和"

    observed = []
    for label, slug in kmt.VOICEPACKS:
        adapter.set_voicepack(label)
        assert adapter.voicepack == slug
        assert adapter.voicepack_label == label
        pcm = adapter.synthesize("Hi.")
        assert pcm
        observed.append(float(_StubKokoroTRT.instances[0].calls[-1][0, 0]))

    assert len(_StubKokoroTRT.instances) == 1, "voicepack change must never reload KokoroTRT"
    assert observed == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_adapter_supports_legacy_per_language_voices(tmp_path, monkeypatch):
    _StubKokoroTRT.instances = []
    monkeypatch.setattr(kmt, "Frontend", _StubFrontend)
    monkeypatch.setattr(kmt, "KokoroTRT", _StubKokoroTRT)

    _write_vocab(tmp_path)
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    manifest_voices = {}
    for idx, lang in enumerate(kmt.LANGUAGES):
        table = np.full((510, 1, 256), float(idx + 10), dtype=np.float32)
        rel = f"voices/{lang}.npy"
        np.save(tmp_path / rel, table)
        manifest_voices[lang] = rel

    (tmp_path / "manifest.json").write_text(json.dumps({
        "sample_rate": 24000,
        "precision": "float32",
        "jetpack": "6.1",
        "voices": manifest_voices,
    }), encoding="utf-8")

    adapter = kmt.KokoroMultiTTSAdapter(tmp_path)
    assert len(_StubKokoroTRT.instances) == 1
    assert adapter.synthesize("Hi.")
    expected_en = float(10 + kmt.LANGUAGES.index("en"))
    assert _StubKokoroTRT.instances[0].calls[-1].shape == (1, 256)
    assert float(_StubKokoroTRT.instances[0].calls[-1][0, 0]) == expected_en


# ── UI schema & upstream coexistence ─────────────────────────────────────────


def test_get_tools_injects_kokoro_trt_without_altering_upstream(monkeypatch):
    monkeypatch.setenv("KOKORO_MULTI_BUILT_FOR_JP", "61")
    monkeypatch.setenv("KOKORO_MULTI_TRT_ENABLED", "1")
    monkeypatch.setattr(tts.TTSPlugin, "_build_vits2", lambda self, cfg: _FakeEngineStub())

    plugin = tts.TTSPlugin({"engine": "vits2-zh-en"}, _FakeExecutor())
    tools = plugin.get_tools()
    props = tools[0]["configSchema"]["properties"]
    keys = list(props.keys())

    # Upstream engines and kokoro-multi options stay intact.
    assert props["tts_engine"]["enum"] == [
        "vits2-zh-en", "matcha-zh-en", "mms-th", "kokoro-multi", "kokoro-multi-trt"
    ]
    assert "kokoro-multi" in props["tts_language"]["x-show-when"]["tts_engine"]
    assert props["speaker_id"]["x-hide-when"] == {"tts_engine": ["kokoro-multi-trt"]}

    # New kokoro_trt_voicepack dropdown immediately follows hidden speaker_id.
    assert keys[keys.index("speaker_id") + 1] == "kokoro_trt_voicepack"
    vp_prop = props["kokoro_trt_voicepack"]
    assert vp_prop["enum"] == [label for label, _ in kmt.VOICEPACKS]
    assert vp_prop["default"] == "明亮亲和"
    assert vp_prop["x-show-when"] == {"tts_engine": ["kokoro-multi-trt"]}
    assert vp_prop["x-keep-when-hidden"] is True


def test_get_tools_omits_kokoro_trt_when_build_flag_disabled(monkeypatch):
    monkeypatch.setenv("KOKORO_MULTI_BUILT_FOR_JP", "61")
    monkeypatch.setenv("KOKORO_MULTI_TRT_ENABLED", "0")
    monkeypatch.setattr(tts.TTSPlugin, "_build_vits2", lambda self, cfg: _FakeEngineStub())

    plugin = tts.TTSPlugin({"engine": "vits2-zh-en"}, _FakeExecutor())
    props = plugin.get_tools()[0]["configSchema"]["properties"]
    assert "kokoro-multi-trt" not in props["tts_engine"]["enum"]
    assert "kokoro_trt_voicepack" not in props


class _FakeEngineStub:
    def dispatch(self, name, args):
        if args.get("action") == "info":
            return {"name": "TTS", "model": "vits2-zh-en", "state": "idle"}
        if args.get("action") == "stop":
            return {"state": "idle"}
        return {"status": "configured"}


class _RecordingTrtAdapter:
    builds = 0
    dry_run_text = "Hi."
    reuse_ros_node = True
    handles_text_chunking = True
    wait_for_audio_subscriber = False

    def __init__(self, cfg):
        type(self).builds += 1
        self.cfg = dict(cfg)
        self.voicepacks = []
        self.voicepack = cfg.get("voicepack", "明亮亲和")

    def warmup(self):
        return 3200

    def synthesize(self, text):
        return b"\x00" * 3200

    def synthesize_stream(self, text):
        yield b"\x00" * 3200

    def synthesize_stream_for_session(self, text, session, reading_language=None):
        yield b"\x00" * 3200

    def new_reading_session(self):
        return None

    def commit_reading_session(self, session):
        pass

    def set_speed(self, speed):
        pass

    def set_language(self, language):
        pass

    def set_voicepack(self, voicepack):
        self.voicepack = voicepack
        self.voicepacks.append(voicepack)


def test_facade_config_switches_voicepack_without_rebuild_and_preserves_speaker_id(monkeypatch):
    monkeypatch.setenv("KOKORO_MULTI_BUILT_FOR_JP", "61")
    monkeypatch.setenv("KOKORO_MULTI_TRT_ENABLED", "1")
    _RecordingTrtAdapter.builds = 0
    holder = {}

    def fake_build(cfg, on_status=None):
        adapter = _RecordingTrtAdapter(cfg)
        holder["adapter"] = adapter
        return adapter

    monkeypatch.setattr(tts, "_build_tts_adapter", fake_build)

    # Start with facade holding a non-zero speaker_id (as when switching from kokoro-multi).
    plugin = tts.TTSPlugin(
        {"engine": "kokoro-multi-trt", "speaker_id": 3, "kokoro_trt_voicepack": "明亮亲和"},
        _FakeExecutor(),
    )
    assert _wait_until(lambda: plugin.dispatch("tts", {"action": "info"}).get("state") != "loading")
    assert _RecordingTrtAdapter.builds == 1
    assert holder["adapter"].cfg["speaker_id"] == 0
    assert plugin._cfg["speaker_id"] == 3

    # Reconfigure voicepack while dashboard resends hidden speaker_id=3.
    res = plugin.dispatch("tts", {
        "action": "config",
        "kokoro_trt_voicepack": "沉稳青年",
        "speaker_id": 3,
    })
    assert res["status"] == "configured"
    assert res["rebuilt"] is False
    assert _RecordingTrtAdapter.builds == 1
    assert holder["adapter"].voicepacks == ["沉稳青年"]
    assert plugin._cfg["speaker_id"] == 3


# ── _TTSNode._text_cb payload type guard ─────────────────────────────────────


def _make_tts_node(monkeypatch, input_topic=None):
    monkeypatch.setitem(
        __import__("sys").modules,
        "audio_msgs",
        types.SimpleNamespace(msg=types.SimpleNamespace(AudioChunk=object)),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "audio_msgs.msg",
        types.SimpleNamespace(AudioChunk=object),
    )
    node = tts._TTSNode(input_topic, adapter=None)
    node.state = "running"
    return node


def test_text_cb_guards_non_string_and_non_dict_payloads(monkeypatch):
    node = _make_tts_node(monkeypatch)

    def send(payload):
        msg = _FakeString()
        msg.data = payload
        node._text_cb(msg)

    send('{"text": "你好"}')
    send("纯文本测试")
    for bad in ('{"text": 123}', '{"text": ["a"]}', '{"text": null}', "[1, 2]", "42", "true"):
        send(bad)
    msg_non_str = _FakeString()
    msg_non_str.data = 12345
    node._text_cb(msg_non_str)

    queued = []
    while not node._text_queue.empty():
        queued.append(node._text_queue.get_nowait()[0])
    assert queued == ["你好", "纯文本测试"]


def test_text_cb_logs_length_only_not_raw_payload(monkeypatch, caplog):
    node = _make_tts_node(monkeypatch, input_topic="/robot/say")
    payload = "secret-token\x00\x1b[31m payload"
    msg = _FakeString()
    msg.data = payload

    with caplog.at_level(logging.INFO, logger="plugins.tts"):
        node._text_cb(msg)

    assert node._text_queue.get_nowait()[0] == payload
    assert "/robot/say" in caplog.text
    assert f"({len(payload)} chars)" in caplog.text
    assert "secret-token" not in caplog.text
    assert "\x00" not in caplog.text
    assert "\x1b" not in caplog.text


def test_main_installs_logsafe_before_startup_work(monkeypatch):
    from utils import logsafe

    events = []
    monkeypatch.setattr(logsafe, "install", lambda *a, **kw: events.append("logsafe.install"))
    monkeypatch.setattr(kmt, "enabled", lambda: events.append("enabled") or False)
    monkeypatch.setattr(kmt.runpy, "run_path", lambda path, run_name=None: events.append("run_path"))

    kmt.main()
    assert events == ["logsafe.install", "enabled", "run_path"]


# ── ModelScope ASSETS pin integrity ──────────────────────────────────────────


def test_modelscope_assets_v20_pins():
    assert kmt.ASSETS["511"][0].endswith("kokoro-multi-jp511-fp32-v20-g1-6voice-20261207.tar.gz")
    assert kmt.ASSETS["61"][0].endswith("kokoro-multi-jp61-fp32-v20-g1-6voice-20261207.tar.gz")
    for jp, expected_cache in (("511", "/models/kokoro-multi-trt-jp511"), ("61", "/models/kokoro-multi-trt")):
        url, sha256, size, cache = kmt.ASSETS[jp]
        assert "lanxijiang/Kokoro-Multi-TRT-JP61" in url
        assert re.search(r"Revision=[0-9a-f]{40}\b", url)
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)
        assert isinstance(size, int) and size > 0
        assert cache == expected_cache
