"""TTS speak 的 error 标记：随 on_speaking 钩子发给绑定的卡片（A3 face_play 据此先显示报错表情）。

工具失败（比如搜索返回 404）时，LLM 会用一句普通的话告诉用户「查不到」，回合不会抛异常，
agent-core 的 on_error 也就不会触发。让 LLM 在这句 speak 上标 error，开口时把它带给
on_speaking 的绑定卡片。
"""
from __future__ import annotations

import queue
import threading

import pytest

from vision_stubs import _FakeExecutor, _wait_until  # noqa: F401  (sets up the ROS stubs)

import plugins.tts as tts  # noqa: E402
from plugins.vits2_tts_trt import plugin as vits2  # noqa: E402


@pytest.fixture(autouse=True)
def hook_queue(monkeypatch):
    """Each test gets its own hook queue and starts with no sender. A sender the
    test starts is stopped before the next test, so none is left running for
    the rest of the pytest process. _post_json does nothing unless the test
    replaces it, so no request made here reaches an agent-core running on this
    machine."""
    own_queue = queue.Queue(maxsize=tts._HOOK_QUEUE_MAX)
    monkeypatch.setattr(tts, "_HOOK_QUEUE", own_queue)
    monkeypatch.setattr(tts, "_HOOK_SENDER", None)
    monkeypatch.setattr(tts, "_post_json", lambda path, payload, timeout: None)
    yield own_queue
    with tts._HOOK_SENDER_LOCK:
        sender = tts._HOOK_SENDER
    if sender is not None:
        # Queued behind the hooks still waiting, so the sender delivers those
        # first and then exits instead of blocking on an empty queue.
        own_queue.put(tts._HOOK_STOP, timeout=5)
        sender.join(5)
        assert not sender.is_alive()


def _capture_hooks(monkeypatch):
    sent, done = [], threading.Event()

    def fake_post(path, payload, timeout):
        sent.append((path, payload))
        done.set()

    monkeypatch.setattr(tts, "_post_json", fake_post)
    return sent, done


def test_fire_hook_sends_params_when_given(monkeypatch):
    sent, done = _capture_hooks(monkeypatch)
    tts.fire_hook("on_speaking", {"error": True})
    assert done.wait(2)
    assert sent == [("/api/hooks/fire", {"hook": "on_speaking", "params": {"error": True}})]


def test_fire_hook_without_params_keeps_the_old_body(monkeypatch):
    sent, done = _capture_hooks(monkeypatch)
    tts.fire_hook("on_idle")
    assert done.wait(2)
    assert sent == [("/api/hooks/fire", {"hook": "on_idle"})]


def test_fire_hook_delivers_in_call_order(monkeypatch):
    """on_speaking must reach the card before the on_idle that ends the same
    utterance, however short the utterance."""
    sent, _done = _capture_hooks(monkeypatch)
    tts.fire_hook("on_speaking", {"error": True})
    tts.fire_hook("on_idle")
    # Wait for the delivery itself, not for the first call: the sender thread
    # appends the second entry only after the first request has returned.
    assert _wait_until(lambda: [payload["hook"] for _, payload in sent]
                       == ["on_speaking", "on_idle"])


def test_fire_hook_keeps_only_the_newest_hooks_when_backed_up(monkeypatch, hook_queue):
    """With agent-core unreachable each hook waits out its 2 s timeout, so an
    unbounded queue would grow for as long as speech continues and then replay
    minutes of stale state once agent-core is back. The queue is bounded: the
    oldest pending hook is dropped to make room for the newest."""
    in_post, release = threading.Event(), threading.Event()

    def slow_post(path, payload, timeout):
        in_post.set()             # the sender is holding this hook
        release.wait(5)

    monkeypatch.setattr(tts, "_post_json", slow_post)
    try:
        tts.fire_hook("h0")
        # The sender has taken h0 and is stuck on it, so every hook fired from
        # here on can only wait in the queue: the count no longer depends on
        # when the sender thread happens to be scheduled.
        assert in_post.wait(3)

        names = [f"h{i}" for i in range(1, 41)]
        for name in names:
            tts.fire_hook(name)
        bound = tts._HOOK_QUEUE_MAX
        assert hook_queue.qsize() == bound
        assert [item[0] for item in list(hook_queue.queue)] == names[-bound:]
    finally:
        release.set()             # let the sender drain so the fixture can stop it


def test_speak_lists_the_error_flag():
    schema = tts.TOOLS[0]["inputSchema"]
    assert schema["properties"]["error"]["type"] == "boolean"
    assert "error" in schema["x-action-params"]["speak"]["params"]


def test_speak_error_flag_description_excludes_ongoing_attempts():
    """The LLM sets `error` from this description. A failed attempt that is being
    retried or worked around is progress, not a failure the user has to be told
    about, so the description must say to leave the flag false while that goes on."""
    description = tts.TOOLS[0]["inputSchema"]["properties"]["error"]["description"]
    assert "could not be done" in description
    assert "still going" in description
    assert "retried or worked around" in description


class _Node:
    state = "running"

    def __init__(self):
        self.queued = []

    def enqueue(self, text, trace_id="", action_id="", error=False):
        self.queued.append((text, error))


def _ready_plugin():
    """已加载好模型、有一个运行中节点的引擎插件（不真的建模型）。speak 只走
    SherpaOnnxTTSPlugin（含 phanthyvoice / kokoro）；vits2 走另一份实现，
    它的钩子和 error 在下面单独测。"""
    plugin = tts.SherpaOnnxTTSPlugin.__new__(tts.SherpaOnnxTTSPlugin)
    plugin._loading, plugin._load_error, plugin._adapter = False, None, object()
    plugin._load_status = None
    plugin._nodes_lock = threading.Lock()
    node = _Node()
    plugin._nodes = {"_default": node}
    return plugin, node


def test_speak_passes_the_error_flag_to_the_queue():
    plugin, node = _ready_plugin()
    plugin.dispatch("tts", {"action": "speak", "text": "联网查天气失败了", "error": True})
    plugin.dispatch("tts", {"action": "speak", "text": "你好"})
    assert node.queued == [("联网查天气失败了", True), ("你好", False)]


@pytest.mark.parametrize("bad", ["true", 1, None])
def test_speak_rejects_a_non_boolean_error(bad):
    plugin, node = _ready_plugin()
    with pytest.raises(ValueError):
        plugin.dispatch("tts", {"action": "speak", "text": "x", "error": bad})
    assert node.queued == []


# ── vits2-zh-en（默认引擎）走的是另一份实现，钩子和 error 在这里钉住 ─────────────


def test_vits2_queue_items_carry_the_error_flag():
    assert vits2.utterance_error(("x", "speak-1", 0, None, True)) is True
    assert vits2.utterance_error(("x", "speak-1", 0, None, "true")) is False
    assert vits2.utterance_error(("x", "speak-1", 0, None)) is False
    # 老形状照样能拆，error 不影响前四个字段
    assert vits2._unpack_utterance(("x", "speak-1", 3, "en", True)) == ("x", "speak-1", 3, "en")


def test_vits2_speak_rejects_a_non_boolean_error():
    plugin = vits2.TTSPlugin.__new__(vits2.TTSPlugin)   # 参数校验在碰任何状态之前
    with pytest.raises(ValueError):
        plugin._speak({"text": "x", "error": "yes"}, "")


# ── Sherpa worker（kokoro / phanthyvoice 的说话路径）同样把 error 带上钩子 ──────

class _FakeSherpaAdapter:
    """Enough adapter for start()'s dry-run and one utterance of playback."""

    def warmup(self):
        return 3200

    def set_speed(self, speed):
        self.speed = speed

    def synthesize_stream(self, text):
        yield b"\x00" * 3200


def test_sherpa_worker_carries_the_error_flag_to_the_hook(monkeypatch):
    """_TTSNode's own worker is the kokoro/phanthyvoice speaking path: its
    on_speaking must carry the utterance and {"error": true} exactly like the
    vits2 twin does, and the utterance still closes with on_idle. A normal
    utterance after it carries only its own text — the flag does not leak."""
    fired, completed = [], []
    monkeypatch.setattr(tts, "fire_hook",
                        lambda name, params=None: fired.append((name, params)))
    monkeypatch.setattr(tts, "_complete_action",
                        lambda action_id, text, frames, interrupted:
                        completed.append(action_id))
    monkeypatch.setattr(tts, "_build_tts_adapter",
                        lambda cfg, on_status=None: _FakeSherpaAdapter())
    plugin = tts.SherpaOnnxTTSPlugin(
        {"engine": "kokoro-multi", "device": "gpu", "speed": 1.0}, _FakeExecutor())

    plugin.dispatch("tts", {"action": "speak", "text": "联网查天气失败了", "error": True})
    plugin.dispatch("tts", {"action": "speak", "text": "好了"})

    assert _wait_until(lambda: fired == [
        ("on_speaking", {"text": "联网查天气失败了", "error": True}), ("on_idle", None),
        ("on_speaking", {"text": "好了"}), ("on_idle", None),
    ])
    assert len(completed) == 2, "both speak actions got their ACP completion"


class _FailingSecondSegmentAdapter(_FakeSherpaAdapter):
    """First segment yields PREBUF_FRAMES whole frames so on_speaking fires;
    then the second segment raises mid-utterance."""

    def synthesize_stream(self, text):
        if text.startswith("乙"):
            raise RuntimeError("synthesis exploded")
        yield b"\x00" * (tts.CHUNK_BYTES * tts.PREBUF_FRAMES)


def test_sherpa_mid_utterance_failure_still_closes_with_on_idle(monkeypatch):
    """on_speaking is fired at the first published frame; if synthesis then
    fails, the exception path must still fire on_idle or a card bound to it
    stays on the talking face."""
    fired, completed = [], []
    monkeypatch.setattr(tts, "fire_hook",
                        lambda name, params=None: fired.append((name, params)))
    monkeypatch.setattr(tts, "_complete_action",
                        lambda action_id, text, frames, interrupted:
                        completed.append((action_id, interrupted)))
    monkeypatch.setattr(tts, "_build_tts_adapter",
                        lambda cfg, on_status=None: _FailingSecondSegmentAdapter())
    plugin = tts.SherpaOnnxTTSPlugin(
        {"engine": "kokoro-multi", "device": "gpu", "speed": 1.0}, _FakeExecutor())

    # >280 chars: two segments. The first fills the prebuffer and fires
    # on_speaking; the second fails afterwards.
    text = "甲" * 300 + "。" + "乙" * 10 + "。"
    plugin.dispatch("tts", {"action": "speak", "text": text})

    # One utterance, one hook: the text is whole, not the first segment.
    assert _wait_until(
        lambda: fired == [("on_speaking", {"text": text}), ("on_idle", None)])
    assert completed and completed[0][1] is True


class _SilentAfterDryRunAdapter(_FakeSherpaAdapter):
    """Audio for node.start()'s dry-run probe, nothing for a real utterance, so
    the worker runs the utterance to completion without ever emitting a frame."""

    def synthesize_stream(self, text):
        if text == ".":
            yield b"\x00" * 3200
            return
        return
        yield  # pragma: no cover  (keeps this a generator that yields nothing)


def test_sherpa_silent_utterance_fires_neither_hook(monkeypatch):
    """on_idle is paired with on_speaking on the normal path too. An utterance
    that never produced a frame never told a card it was speaking, so it must
    not send an on_idle on its own."""
    fired, completed = [], []
    monkeypatch.setattr(tts, "fire_hook",
                        lambda name, params=None: fired.append((name, params)))
    monkeypatch.setattr(tts, "_complete_action",
                        lambda action_id, text, frames, interrupted:
                        completed.append(action_id))
    monkeypatch.setattr(tts, "_build_tts_adapter",
                        lambda cfg, on_status=None: _SilentAfterDryRunAdapter())
    plugin = tts.SherpaOnnxTTSPlugin(
        {"engine": "kokoro-multi", "device": "gpu", "speed": 1.0}, _FakeExecutor())

    plugin.dispatch("tts", {"action": "speak", "text": " "})

    # on_idle would be fired before the action completes, so completion is the
    # point past which the utterance can no longer send a hook.
    assert _wait_until(lambda: len(completed) == 1)
    assert fired == []
