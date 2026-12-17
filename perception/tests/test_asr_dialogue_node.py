"""
tests/test_asr_dialogue_node.py — `asr_kws_dialogue` through the real ASR worker.

The session rules themselves are covered in test_asr_dialogue.py. This file is
about the wiring: the shapes published on `<asr>`, `<asr>/asr_background` and
`<asr>/asr_session`, the robot_voice / dialogue_control callbacks, the
plugin-level closes (config, stop) — and that `asr_kws` is untouched.

Stubbed ROS (vision_stubs) and a scripted adapter; no model, no VAD process.
Stamps are taken near `time.time()` because the worker's tick runs on the wall
clock.
"""

from __future__ import annotations

import json
import queue
import struct
import threading
import time

import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (ROS stubs + sys.path)

import plugins.asr as asr  # noqa: E402
from plugins import asr_dialogue  # noqa: E402

KEYWORD = "小范小范"
UTTERANCE = struct.pack("<16000h", *([1000] * 16000))      # 1 s


class _ScriptedAdapter:
    """Returns the queued transcripts in order, one per utterance."""

    def __init__(self, texts):
        self._texts = list(texts)

    def transcribe(self, wav_bytes, language):
        return self._texts.pop(0) if self._texts else ""

    def transcribe_rich(self, wav_bytes, language, include_emotion=False):
        return self.transcribe(wav_bytes, language), {}


class _Msg:
    def __init__(self, data):
        self.data = data


def _make_node(texts, mode="asr_kws_dialogue", **dialogue_cfg):
    kws_cfg = {"trigger_mode": mode, "asr_kws_keyword": KEYWORD,
               "asr_kws_threshold": 0.3}
    kws_cfg.update(dialogue_cfg)
    return asr._ASRNode("/mic/audio/clean", adapter=_ScriptedAdapter(texts),
                        language="zh-CN", kws_cfg=kws_cfg, node_suffix="t")


class _Worker:
    """Runs `_worker_inner` on a thread with a plain queue in place of VAD."""

    def __init__(self, node):
        self.node = node
        node._utterance_queue = queue.Queue()
        node._stop_event = threading.Event()
        node._worker_ready = threading.Event()
        self.thread = threading.Thread(target=node._worker_inner, daemon=True)

    def start(self):
        """Separate from construction so a test can queue a backlog first —
        utterances already waiting when the worker gets to them, the way a
        slow transcription leaves them."""
        self.thread.start()
        assert self.node._worker_ready.wait(5), "worker did not come up"
        return self

    def say(self, start_ts, end_ts, pre_roll_bytes=0):
        self.node._utterance_queue.put((UTTERANCE, start_ts, end_ts, pre_roll_bytes))

    def onset(self, t):
        self.node._utterance_queue.put(("speech_start", t, t))

    def stop(self):
        self.node._stop_event.set()
        if self.thread.is_alive():
            self.thread.join(5)


def _asr(node):
    return [json.loads(m) for m in node._pub.messages]


def _bg(node):
    return [json.loads(m) for m in node._background_pub.messages]


def _sessions(node):
    return [json.loads(m) for m in node._session_pub.messages]


def _wait(predicate, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def worker_for():
    started = []

    def make(node, start=True):
        worker = _Worker(node)
        started.append(worker)
        return worker.start() if start else worker

    yield make
    for worker in started:
        worker.stop()


# ── topics ───────────────────────────────────────────────────────────────────

def test_side_topics_follow_the_convention():
    node = _make_node([])
    assert node._session_topic == "/mic/audio/clean/asr/asr_session"
    assert node._control_topic == "/mic/audio/clean/asr/dialogue_control"
    assert node._robot_voice_topic == "/mic/audio/clean/robot_voice", \
        "echo_cancellation publishes it beside the audio ASR subscribes to"
    assert node._session_pub.topic == node._session_topic


def test_the_mode_is_offered_and_its_fields_show_only_for_it():
    props = asr.TOOLS[0]["configSchema"]["properties"]
    assert "asr_kws_dialogue" in props["trigger_mode"]["enum"]
    assert asr.TRIGGER_MODES == tuple(props["trigger_mode"]["enum"])
    for key in ("asr_kws_keyword", "asr_kws_threshold"):
        assert props[key]["x-show-when"] == {"trigger_mode": ["asr_kws", "asr_kws_dialogue"]}
    assert props["dialogue_active_s"]["default"] == 20
    assert (props["dialogue_active_s"]["minimum"], props["dialogue_active_s"]["maximum"]) == (5, 300)
    assert props["dialogue_open_on_robot_speech"]["default"] is True
    assert props["dialogue_wake_grace_ms"]["default"] == 800
    for key in ("dialogue_active_s", "dialogue_open_on_robot_speech", "dialogue_wake_grace_ms"):
        assert props[key]["scope"] == "shared"
        assert props[key]["x-show-when"] == {"trigger_mode": "asr_kws_dialogue"}


def test_dialogue_subscriptions_exist_only_in_the_dialogue_mode(monkeypatch):
    class Event:
        def __init__(self): self.flag = False
        def wait(self, timeout=None): return True
        def is_set(self): return self.flag
        def set(self): self.flag = True

    class Worker:
        pid = 1
        def __init__(self, *args, **kwargs): pass
        def start(self): pass
        def is_alive(self): return False

    monkeypatch.setattr(asr.threading, 'Event', Event)
    monkeypatch.setattr(asr.threading, 'Thread', Worker)
    monkeypatch.setattr(asr.multiprocessing, 'Event', Event)
    monkeypatch.setattr(asr.multiprocessing, 'Queue', lambda **kwargs: object())
    monkeypatch.setattr(asr.multiprocessing, 'Process', Worker)

    old = _make_node([], mode="asr_kws")
    old._start_inner()
    assert [s.topic for s in old.subscriptions] == ["/mic/audio/clean"]

    new = _make_node([])
    new._start_inner()
    assert [s.topic for s in new.subscriptions] == [
        "/mic/audio/clean", "/mic/audio/clean/robot_voice",
        "/mic/audio/clean/asr/dialogue_control"]
    assert new.subscriptions[1].qos.reliability == "reliable"
    assert new.subscriptions[2].qos.reliability == "best_effort", \
        "agent-core owns the writer's QoS; a BEST_EFFORT reader matches either"
    # A hot-reload restart must not create them again.
    new._teardown()
    new._start_inner()
    assert [s.topic for s in new.subscriptions].count("/mic/audio/clean/robot_voice") == 1


# ── utterance shapes ─────────────────────────────────────────────────────────

def test_av_binds_by_audio_window_not_latest_face(worker_for):
    node = _make_node([f"{KEYWORD}介绍一下自己", "你会做什么"])
    node.enable_visual_dialogue("/renamed/events")
    assert node._visible_sub.topic == "/renamed/events"
    w = worker_for(node, start=False)
    now = time.time()
    for ago, target in ((.43, 1), (.35, 1), (.16, 2), (.08, 2)):
        node._visible_sub.callback(_Msg(json.dumps(dict(
            schema="motus.visible_speaker/1", timestamp=now-ago, track_epoch="a"*32,
            reason="speaking", audio="speech", target=target, x=.25))))
    w.say(now-.46, now-.30)
    w.say(now-.30, now-.02)
    w.start()
    assert _wait(lambda: len(_asr(node)) == 2)
    a, b = _asr(node)
    assert a["session_id"] == b["session_id"]
    assert a["av_dialogue"]["track"].endswith(":1")
    assert b["av_dialogue"]["track"].endswith(":2")
    assert b["av_dialogue"]["changed"] and b["dialogue"]
    assert not a["av_dialogue"]["changed"]


def test_wake_then_follow_up_then_out_of_session(worker_for):
    node = _make_node([f"{KEYWORD}，现在几点", "那明天呢", "随便聊聊"],
                      dialogue_active_s=5)
    worker = worker_for(node, start=False)
    now = time.time()
    worker.say(now - 30, now - 28)        # wake + command
    worker.say(now - 27, now - 26)        # inside the session
    worker.say(now - 10, now - 9)         # past the deadline (now - 21)
    worker.start()                        # all three already queued
    assert _wait(lambda: len(_bg(node)) == 1)

    wake, follow = _asr(node)
    assert wake["text"] == "现在几点"
    assert wake["kws_triggered"] is True
    assert wake["session_opened_by"] == "wake"
    assert wake["robot_speaking"] is False
    assert "dialogue" not in wake
    for key in ("audio_start_ts", "audio_end_ts", "asr_complete_ts",
                "audio_duration_ms", "text_length", "priority", "spans"):
        assert key in wake, key

    assert follow["text"] == "那明天呢"
    assert follow["dialogue"] is True
    assert follow["kws_triggered"] is False
    assert follow["priority"] == 1
    assert follow["session_id"] == wake["session_id"]
    assert follow["session_opened_by"] == "wake"
    assert follow["audio_duration_ms"] == 1000

    background = _bg(node)[0]
    assert background["text"] == "随便聊聊"
    assert background["priority"] == 0
    assert "session_id" not in background and "dialogue" not in background

    start, end = _sessions(node)
    assert start == {"event": "start", "session_id": wake["session_id"],
                     "opened_by": "wake", "t": round(now - 28, 3)}
    assert end["event"] == "end" and end["reason"] == "timeout"
    assert end["t"] == pytest.approx(now - 21, abs=1e-3)


def test_expiry_is_published_with_nothing_said(worker_for):
    node = _make_node([f"{KEYWORD}你好"], dialogue_active_s=5)
    worker = worker_for(node)
    now = time.time()
    worker.say(now - 9, now - 8)          # deadline now - 3: already lapsed
    assert _wait(lambda: len(_sessions(node)) == 2)
    assert [e["event"] for e in _sessions(node)] == ["start", "end"]
    assert _sessions(node)[1]["reason"] == "timeout"


def test_a_bare_wake_word_becomes_wake_only_after_the_grace(worker_for):
    node = _make_node([KEYWORD], dialogue_wake_grace_ms=100)
    worker = worker_for(node)
    now = time.time()
    worker.say(now - 1.0, now - 0.2)
    assert _wait(lambda: len(_asr(node)) == 1)
    payload = _asr(node)[0]
    assert payload["text"] == "【唤醒】"
    assert payload["wake_only"] is True
    assert payload["kws_triggered"] is True
    assert payload["session_opened_by"] == "wake"
    assert payload["session_id"] == _sessions(node)[0]["session_id"]
    assert "dialogue" not in payload


def test_speech_inside_the_grace_is_published_as_the_wake(worker_for):
    node = _make_node([KEYWORD, "帮我开灯"], dialogue_wake_grace_ms=800)
    worker = worker_for(node, start=False)
    now = time.time()
    worker.say(now - 3.0, now - 2.5)
    # 500 ms of pre-roll: audio starts at -2.4, speech at -1.9 — inside the
    # grace (ends -1.7).
    worker.say(now - 2.4, now - 1.0, pre_roll_bytes=16000)
    worker.start()
    assert _wait(lambda: len(_asr(node)) == 1)
    time.sleep(0.3)
    published = _asr(node)
    assert len(published) == 1, "no separate 【唤醒】"
    assert published[0]["text"] == "帮我开灯"
    assert published[0]["kws_triggered"] is True
    assert "dialogue" not in published[0]


def test_a_rewake_starts_a_new_session(worker_for):
    node = _make_node([f"{KEYWORD}第一", f"{KEYWORD}第二"])
    worker = worker_for(node)
    now = time.time()
    worker.say(now - 5, now - 4)
    worker.say(now - 3, now - 2)
    assert _wait(lambda: len(_asr(node)) == 2)
    first, second = _asr(node)
    assert first["session_id"] != second["session_id"]
    assert second["kws_triggered"] is True
    assert [(e["event"], e.get("reason")) for e in _sessions(node)] == [
        ("start", None), ("end", "rewake"), ("start", None)]


# ── robot voice ──────────────────────────────────────────────────────────────

def test_robot_speech_opens_a_session_and_marks_overlapping_speech(worker_for):
    node = _make_node(["您说什么", "好的谢谢"])
    worker = worker_for(node)
    now = time.time()
    node._robot_voice_cb(_Msg(json.dumps({"speech": True, "t": now - 6})))
    worker.say(now - 5, now - 4)          # barge-in while the robot talks
    node._robot_voice_cb(_Msg(json.dumps({"speech": False, "t": now - 3})))
    worker.say(now - 2, now - 1)
    assert _wait(lambda: len(_asr(node)) == 2)
    barge, after = _asr(node)
    assert barge["dialogue"] is True and barge["robot_speaking"] is True
    assert barge["session_opened_by"] == "robot_speech"
    assert after["robot_speaking"] is False
    assert _sessions(node)[0]["opened_by"] == "robot_speech"
    assert _sessions(node)[0]["t"] == round(now - 6, 3)
    info = node.dialogue_info()
    assert info["robot_voice_messages"] == 2
    assert "robot_voice_note" not in info


def test_info_says_when_robot_voice_never_arrived():
    node = _make_node([])
    info = node.dialogue_info()
    assert info["robot_voice_messages"] == 0
    assert "/mic/audio/clean/robot_voice" in info["robot_voice_note"]


def test_garbage_on_the_side_topics_is_ignored():
    node = _make_node([])
    node._dialogue_mode = True
    for bad in ("not json", "[]", '{"speech": "yes", "t": 1}', '{"speech": true}'):
        node._robot_voice_cb(_Msg(bad))
        node._dialogue_control_cb(_Msg(bad))
    assert node._robot_voice_msgs == 0
    assert _sessions(node) == []


# ── control ──────────────────────────────────────────────────────────────────

def test_control_ends_the_session(worker_for):
    node = _make_node([f"{KEYWORD}你好", "还在吗"])
    worker = worker_for(node)
    now = time.time()
    worker.say(now - 4, now - 3)
    assert _wait(lambda: len(_asr(node)) == 1)
    sid = _asr(node)[0]["session_id"]
    node._dialogue_control_cb(_Msg(json.dumps({"op": "end", "session_id": "other"})))
    assert len(_sessions(node)) == 1, "a stale session_id is ignored"
    node._dialogue_control_cb(_Msg(json.dumps({"op": "end", "session_id": sid})))
    end = _sessions(node)[-1]
    assert (end["event"], end["reason"], end["session_id"]) == ("end", "control", sid)
    worker.say(now - 1, now - 0.5)
    assert _wait(lambda: len(_bg(node)) == 1), "after the end it is background again"


# ── plugin: config and stop close the session ────────────────────────────────

class _StubAdapter:
    def release(self): pass
    def prepare(self): pass


def _plugin(monkeypatch):
    monkeypatch.setattr(asr, "_build_asr_adapter", lambda *a, **k: _StubAdapter())

    class Executor:
        def add_node(self, node): pass
        def remove_node(self, node): pass

    plugin = asr.ASRPlugin({"asr_model": "sensevoice-small", "device": "cpu",
                            "kws": {"trigger_mode": "asr_kws_dialogue",
                                    "asr_kws_keyword": KEYWORD}},
                           executor=Executor())
    node = asr._ASRNode("/mic/audio", adapter=None, language="zh-CN",
                        kws_cfg=plugin._kws_cfg, node_suffix="p")
    node._dialogue_mode = True
    with node._dialogue_lock:
        node._dialogue_apply(node._dialogue.on_utterance(
            time.time() - 2, time.time() - 1, wake=True).actions)
    plugin._nodes["card"] = node
    return plugin, node


def test_changing_the_mode_closes_the_session(monkeypatch):
    plugin, node = _plugin(monkeypatch)
    plugin.dispatch("asr", {"action": "config", "trigger_mode": "asr_kws"})
    assert _sessions(node)[-1]["reason"] == "config"
    assert node._dialogue_mode is False


def test_changing_the_keyword_closes_the_session(monkeypatch):
    plugin, node = _plugin(monkeypatch)
    plugin.dispatch("asr", {"action": "config", "asr_kws_keyword": "你好小范"})
    assert _sessions(node)[-1]["reason"] == "config"


def test_dialogue_knobs_apply_live_and_keep_the_session(monkeypatch):
    plugin, node = _plugin(monkeypatch)
    plugin.dispatch("asr", {"action": "config", "dialogue_active_s": 60,
                            "dialogue_open_on_robot_speech": False,
                            "dialogue_wake_grace_ms": 300})
    assert [e["event"] for e in _sessions(node)] == ["start"]
    assert node._dialogue.active_s == 60
    assert node._dialogue.open_on_robot_speech is False
    assert node._dialogue.wake_grace_s == pytest.approx(0.3)
    plugin.dispatch("asr", {"action": "config", "dialogue_active_s": 1})
    assert node._dialogue.active_s == asr_dialogue.ACTIVE_S_MIN


def test_stopping_the_card_closes_the_session(monkeypatch):
    plugin, node = _plugin(monkeypatch)
    plugin.dispatch("asr", {"action": "stop", "instance_id": "card"})
    assert _sessions(node)[-1]["reason"] == "stop"


def test_info_carries_the_session_in_dialogue_mode_only(monkeypatch):
    plugin, node = _plugin(monkeypatch)
    info = plugin.dispatch("asr", {"action": "info", "instance_id": "card"})
    assert info["dialogue"]["session_id"] == _sessions(node)[0]["session_id"]
    assert "robot_voice" in info["desc"]
    plugin.dispatch("asr", {"action": "config", "trigger_mode": "asr_kws"})
    info = plugin.dispatch("asr", {"action": "info", "instance_id": "card"})
    assert "dialogue" not in info
    assert info["desc"] == "ASR service — converts audio/pcm-16k to text"


# ── asr_kws is unchanged ─────────────────────────────────────────────────────

def test_asr_kws_still_drops_a_bare_wake_word_and_has_no_session(worker_for):
    node = _make_node([KEYWORD, f"{KEYWORD}开灯", "旁边说话"], mode="asr_kws",
                      dialogue_wake_grace_ms=50)
    worker = worker_for(node)
    now = time.time()
    worker.say(now - 6, now - 5)
    worker.say(now - 4, now - 3)
    worker.say(now - 2, now - 1)
    assert _wait(lambda: len(_bg(node)) == 1)
    time.sleep(0.3)
    published = _asr(node)
    assert len(published) == 1, "the bare wake word is still dropped — no 【唤醒】"
    assert published[0]["text"] == "开灯"
    assert published[0]["kws_triggered"] is True
    for key in ("session_id", "session_opened_by", "robot_speaking", "dialogue",
                "wake_only"):
        assert key not in published[0]
    assert _sessions(node) == []
    assert node._dialogue_mode is False


def test_canvas_visible_input_is_optional_and_rewirable():
    args = {"input_topics": ["/new/name", "/direction", "/audio"],
            "input_bindings": {"/new/name": {"format": "data/json", "schema": asr.VISIBLE_SCHEMA},
                               "/direction": {"format": "sensor/sound-direction"}}}
    assert asr._asr_ports(args) == ("/audio", "/direction", "/new/name")
    assert asr.TOOLS[0]["topic_in"][2]["schema"] == asr.VISIBLE_SCHEMA
    node = _make_node([])
    node.enable_visual_dialogue("/new/name")
    node.enable_visual_dialogue("/other")
    assert node._visible_sub.topic == "/other"
    node.enable_visual_dialogue("")
    assert node._turn_binder is None and node._visible_sub is None
    args["input_bindings"]["/new/name"]["schema"] = "motus.playback_level/1"
    with pytest.raises(ValueError):
        asr._asr_ports(args)
