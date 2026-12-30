"""
tests/test_vits2_tts_plugin.py — VITS2 TTS lifecycle tests (host-side).

The point of these: the VITS2 model is a 60 MB download plus three TensorRT
engines plus a warmup pass, while Agent Core gives a processor tools/call 60 s
(agent-core/src/mcp_client.py). So `start` must never wait for the model, and
every path that abandons an utterance must still release its ACP action.

ROS stubs come from vision_stubs (installed by conftest before collection).
Run: python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from vision_stubs import (  # noqa: F401
    _FakeExecutor,
    _FakeNode,
    _wait_until,
)

import plugins.vits2_tts_trt.plugin as vits2  # noqa: E402
from plugins.vits2_tts_trt.adapter import Vits2TensorRTAdapter  # noqa: E402
# The engine list is owned by plugins/tts.py and imported by this package rather
# than restated, so assert against the source of truth instead of a copy.
import plugins.tts as tts  # noqa: E402


class _FakeAdapter(Vits2TensorRTAdapter):
    """A Vits2TensorRTAdapter that synthesizes without TensorRT.

    Subclassed rather than duck-typed because the plugin asserts the adapter is
    a Vits2TensorRTAdapter before installing it — that isinstance check is the
    guard against silently running some other backend.
    """

    def __init__(self):
        self.speed = 1.0
        self.spoken = []
        self.readings = []
        self.warmups = 0

    def set_speed(self, speed: float) -> None:
        self.speed = float(speed)

    def warmup(self) -> int:
        self.warmups += 1
        return 3200

    def synthesize(self, text: str, reading_language=None) -> bytes:
        return b"".join(self.synthesize_stream(text))

    def synthesize_stream(self, text: str, reading_language=None):
        self.spoken.append(text)
        self.readings.append(reading_language)
        yield b"\x00\x01" * 8


@pytest.fixture(autouse=True)
def _fast_audio_gate(monkeypatch):
    """Drop the DDS subscriber-settle wait; the fake publisher is always matched."""
    monkeypatch.setattr(vits2, "SUBSCRIBER_SETTLE_MS", 0)
    monkeypatch.setattr(vits2, "SUBSCRIBER_WAIT_MS", 100)
    monkeypatch.setattr(vits2, "FRAME_INTERVAL_MS", 0)


@pytest.fixture(autouse=True)
def _no_hook_posts(monkeypatch):
    """Speaking fires on_speaking and on_idle. The real fire_hook POSTs them to
    agent-core (https://localhost:15678 unless AGENT_CORE_URL says otherwise)
    from a sender thread that stays up for the rest of the pytest process, so
    in this file it does nothing. Tests that check the hooks record them with
    _fire_log."""
    monkeypatch.setattr(vits2, "fire_hook", lambda name, params=None: None)


@pytest.fixture
def completions(monkeypatch):
    """Capture ACP completion callbacks instead of POSTing to Agent Core."""
    seen = []
    monkeypatch.setattr(
        vits2, "_complete_action",
        lambda action_id, text, frames, interrupted: seen.append(
            (action_id, text, frames, interrupted)
        ),
    )
    return seen


def _installed(plugin):
    """The adapter the plugin actually committed, or None while loading."""
    return plugin._adapter


def _plugin(monkeypatch, *, gated=False, fail=None):
    """Build a plugin whose loader is instrumented instead of touching a GPU.

    `gated=True` blocks every load inside the model install until the test calls
    `state["release"]()`. That is what makes "while the model is loading"
    deterministic — a sleep only makes it likely, and a scheduler hiccup on a
    busy machine then turns the interleaving the test means to exercise into a
    coin flip.

    Each build returns its own adapter, recorded in state["adapters"] in
    completion order. One shared adapter would have let a discarded stale loader
    mutate the object under assertion — a test artifact, not a product bug: the
    plugin never installs a superseded adapter.
    """
    gate = threading.Event()
    state = {
        "loads": 0, "engine_dirs": [], "adapters": [],
        "release": gate.set, "entered": threading.Event(),
    }

    def fake_ensure(model_dir, family=None):
        state["loads"] += 1
        state["entered"].set()
        if gated and not gate.wait(10):
            raise RuntimeError("test never released the load gate")
        if fail is not None and state["loads"] <= fail:
            raise RuntimeError("release download failed")
        return f"{model_dir}/engines/jp61"

    def fake_build(cfg):
        state["engine_dirs"].append(cfg.get("engine_dir"))
        built = _FakeAdapter()
        built.set_speed(float(cfg.get("speed", 1.0)))
        state["adapters"].append(built)
        return built

    import utils.model_downloader as md
    monkeypatch.setattr(md, "ensure_vits2_model", fake_ensure, raising=False)
    monkeypatch.setattr(vits2, "build_adapter", fake_build)

    executor = _FakeExecutor()
    plugin = vits2.TTSPlugin(
        {"model_dir": "/models/vits2", "backend": "trt", "speed": 1.0}, executor
    )
    return plugin, executor, state


# ── start never blocks on the model ──────────────────────────────────────────

def test_start_returns_loading_without_waiting_for_the_model(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch, gated=True)

    began = time.monotonic()
    result = plugin.dispatch("tts", {"action": "start", "input_topic": "/say",
                                     "instance_id": "a"})
    elapsed = time.monotonic() - began

    assert result["state"] == "loading"
    assert elapsed < 0.2, f"start blocked for {elapsed:.2f}s"
    assert executor.nodes == [], "a node was created before the model was ready"
    # ...and the instance comes up on its own once the load finishes.
    state["release"]()
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    assert state["loads"] == 1
    assert state["engine_dirs"] == ["/models/vits2/engines/jp61"]


def test_concurrent_starts_load_once_and_yield_one_node_each(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch, gated=True)

    results = []
    threads = [
        threading.Thread(
            target=lambda i=i: results.append(
                plugin.dispatch("tts", {"action": "start",
                                        "input_topic": f"/say{i}",
                                        "instance_id": f"i{i}"})
            )
        )
        for i in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(r["state"] == "loading" for r in results)
    state["release"]()
    assert _wait_until(lambda: len(executor.nodes) == 6)
    assert state["loads"] == 1, f"downloaded {state['loads']} times"


def test_info_reports_loading_for_instance_and_aggregate(monkeypatch):
    plugin, _, state = _plugin(monkeypatch, gated=True)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say",
                            "instance_id": "a"})

    # Regression: the instance branch used to answer "idle" mid-download, so the
    # dashboard showed an idle device that refused to speak.
    per_instance = plugin.dispatch("tts", {"action": "info", "instance_id": "a"})
    aggregate = plugin.dispatch("tts", {"action": "info"})
    assert per_instance["state"] == "loading"
    assert aggregate["state"] == "loading"
    assert "initializing" in per_instance["desc"]

    state["release"]()
    assert _wait_until(
        lambda: plugin.dispatch("tts", {"action": "info"})["state"] == "running"
    )


def test_info_never_triggers_a_load(monkeypatch):
    plugin, _, state = _plugin(monkeypatch)
    for _ in range(3):
        assert plugin.dispatch("tts", {"action": "info"})["state"] == "idle"
    assert state["loads"] == 0


# ── failure and retry ────────────────────────────────────────────────────────

def test_load_failure_surfaces_then_next_start_retries(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch, fail=1)

    first = plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert first["state"] == "loading"
    assert _wait_until(
        lambda: plugin.dispatch("tts", {"action": "info"})["state"] == "error"
    )
    info = plugin.dispatch("tts", {"action": "info"})
    assert "release download failed" in info["error"]

    # A retry is not blocked by the sticky error, and it succeeds.
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    assert state["loads"] == 2


def test_load_failure_releases_queued_speak_actions(monkeypatch, completions):
    plugin, _, state = _plugin(monkeypatch, fail=1, gated=True)

    queued = plugin.dispatch("tts", {"action": "speak", "text": "你好"})
    assert queued["status"] == "queued"
    action_id = queued["action_id"]

    # The ACP barrier waits for this action; a failed load must still end it.
    state["release"]()
    assert _wait_until(lambda: any(c[0] == action_id for c in completions))
    assert [c for c in completions if c[0] == action_id][0][3] is True


# ── stop / interrupt while still loading ─────────────────────────────────────

def test_stop_during_loading_cancels_the_pending_instance(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch, gated=True)

    plugin.dispatch("tts", {"action": "start", "input_topic": "/say",
                            "instance_id": "a"})
    assert state["entered"].wait(3), "the loader never started"
    assert plugin.dispatch("tts", {"action": "stop", "instance_id": "a"}) == {
        "state": "idle"
    }

    # Only now may the load finish: it must find nothing left to bring up.
    state["release"]()
    time.sleep(0.3)
    assert executor.nodes == [], "cancelled instance was started anyway"
    assert plugin.dispatch("tts", {"action": "info"})["state"] == "idle"


def test_stop_during_loading_releases_queued_speak(monkeypatch, completions):
    plugin, executor, state = _plugin(monkeypatch, gated=True)

    queued = plugin.dispatch("tts", {"action": "speak", "text": "取消我"})
    assert state["entered"].wait(3), "the loader never started"
    plugin.dispatch("tts", {"action": "stop"})

    assert _wait_until(lambda: any(c[0] == queued["action_id"] for c in completions))
    assert [c for c in completions if c[0] == queued["action_id"]][0][3] is True
    state["release"]()
    time.sleep(0.3)
    assert executor.nodes == []


# ── speak queued before the model is resident ────────────────────────────────

def test_speak_before_ready_plays_once_the_model_lands(monkeypatch, completions):
    plugin, executor, state = _plugin(monkeypatch, gated=True)

    queued = plugin.dispatch("tts", {"action": "speak", "text": "延迟播报"})
    assert queued["action_id"].startswith("speak-")
    assert executor.nodes == [], "the utterance was not queued behind the load"

    state["release"]()
    assert _wait_until(lambda: any(a.spoken == ["延迟播报"] for a in state["adapters"]))
    assert _wait_until(lambda: any(c[0] == queued["action_id"] for c in completions))
    # Completed, not cancelled, and the utterance reached a real node.
    assert [c for c in completions if c[0] == queued["action_id"]][0][3] is False
    assert executor.nodes and executor.nodes[0].state == "running"


def test_speak_after_ready_reuses_the_running_node(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch)

    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    plugin.dispatch("tts", {"action": "speak", "text": "第一句"})
    plugin.dispatch("tts", {"action": "speak", "text": "第二句"})

    assert _wait_until(
        lambda: _installed(plugin) and _installed(plugin).spoken == ["第一句", "第二句"]
    )
    assert len(executor.nodes) == 1
    assert state["loads"] == 1


# ── interrupt ────────────────────────────────────────────────────────────────

def _running(monkeypatch):
    """A plugin with one node up and its committed adapter."""
    plugin, executor, state = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say",
                            "instance_id": "a"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    return plugin, executor, state


def _record(completions, action_id):
    matches = [c for c in completions if c[0] == action_id]
    assert matches, f"no ACP completion for {action_id}"
    return matches[0]


def test_interrupt_while_idle_does_not_swallow_the_next_speak(
    monkeypatch, completions
):
    """Regression, observed on R1: "别说了，说说现在几点了" stopped the robot but
    the answer was never heard.

    Two interrupts land back to back in the real sequence — agent-core's barge-in
    fallback fires one, then the LLM calls tts(action=interrupt) itself a second
    or two later. The second lands with nothing playing, and the interrupt flag
    used to be consumed by the *next* dequeued utterance rather than by the
    utterance being interrupted. So it survived and discarded the reply: the ACP
    action completed within the same second with zero frames, the barrier cleared
    happily, and no synthesis ever ran.
    """
    plugin, _, _ = _running(monkeypatch)
    adapter = _installed(plugin)

    plugin.dispatch("tts", {"action": "interrupt"})
    plugin.dispatch("tts", {"action": "interrupt", "instance_id": "a"})

    queued = plugin.dispatch("tts", {"action": "speak", "text": "现在是下午6点36分。",
                                     "instance_id": "a"})
    action_id = queued["action_id"]

    assert _wait_until(lambda: any(c[0] == action_id for c in completions))
    _aid, _text, frames, interrupted = _record(completions, action_id)
    assert interrupted is False, "the reply after an idle interrupt was cancelled"
    assert frames > 0, "the reply completed without publishing any audio"
    assert "现在是下午6点36分。" in adapter.spoken


def test_interrupt_still_drops_utterances_queued_before_it(monkeypatch, completions):
    """The flip side: an interrupt must cancel what was already queued.

    Guards the generation counter from the trivial "never discard anything" fix.
    """
    plugin, _, _ = _running(monkeypatch)
    adapter = _installed(plugin)

    # Hold the first utterance inside synthesis so the second stays queued and
    # the interrupt lands with one playing and one waiting.
    gate = threading.Event()
    started = threading.Event()
    real_stream = adapter.synthesize_stream

    def gated_stream(text, reading_language=None):
        if text == "第一句":
            started.set()
            assert gate.wait(10), "test never released the synthesis gate"
        yield from real_stream(text)

    adapter.synthesize_stream = gated_stream

    first = plugin.dispatch("tts", {"action": "speak", "text": "第一句",
                                    "instance_id": "a"})
    assert started.wait(5), "the first utterance never reached synthesis"
    second = plugin.dispatch("tts", {"action": "speak", "text": "第二句",
                                     "instance_id": "a"})

    plugin.dispatch("tts", {"action": "interrupt", "instance_id": "a"})
    gate.set()

    assert _wait_until(lambda: any(c[0] == second["action_id"] for c in completions))
    assert _record(completions, second["action_id"])[3] is True, \
        "an utterance queued before the interrupt was played anyway"
    assert "第二句" not in adapter.spoken
    assert _wait_until(lambda: any(c[0] == first["action_id"] for c in completions))
    assert _record(completions, first["action_id"])[3] is True

    # ...and the node is still usable afterwards.
    third = plugin.dispatch("tts", {"action": "speak", "text": "第三句",
                                    "instance_id": "a"})
    assert _wait_until(lambda: any(c[0] == third["action_id"] for c in completions))
    assert _record(completions, third["action_id"])[3] is False
    assert "第三句" in adapter.spoken


# ── config ───────────────────────────────────────────────────────────────────

def test_config_speed_updates_a_resident_model_without_a_reload(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch)

    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    node = executor.nodes[0]

    assert plugin.dispatch("tts", {"action": "config", "speed": 1.4}) == {
        "status": "configured"
    }
    assert _installed(plugin).speed == pytest.approx(1.4)
    # A slider change must not cost a 60 MB reload or drop the live node.
    assert state["loads"] == 1
    assert executor.nodes == [node] and node.state == "running"


def test_config_during_loading_discards_the_stale_adapter(monkeypatch):
    plugin, executor, state = _plugin(monkeypatch, gated=True)

    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert state["entered"].wait(3), "the loader never started"
    # config now provably lands mid-load, which is the case under test.
    plugin.dispatch("tts", {"action": "config", "speed": 0.8})
    state["release"]()

    # The in-flight loader was building from the old config, so its adapter must
    # be dropped — but the pending start survives and a fresh load serves it.
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running",
                       timeout=5.0)
    # Both loaders ran — one per config — and the one the plugin committed, and
    # that the live node actually uses, is the one built from the new config.
    # Asserted without indexing state["adapters"]: that list is ordered by build
    # completion, and the superseded loader may finish either first or last.
    assert state["loads"] == 2
    assert sorted(a.speed for a in state["adapters"]) == [
        pytest.approx(0.8), pytest.approx(1.0),
    ]
    assert _installed(plugin).speed == pytest.approx(0.8)
    assert executor.nodes[0]._adapter is _installed(plugin)
    assert len(executor.nodes) == 1


def test_speaker_id_other_than_zero_is_refused(monkeypatch):
    _plugin(monkeypatch)  # installs the fakes
    with pytest.raises(ValueError):
        vits2.TTSPlugin({"backend": "trt", "speaker_id": 3}, _FakeExecutor())
    with pytest.raises(ValueError):
        vits2.TTSPlugin({"backend": "onnx"}, _FakeExecutor())


# ── the public tool surface ──────────────────────────────────────────────────

def test_tool_is_the_standard_tts_tool_with_an_engine_selector():
    tools = vits2.TOOLS
    assert [t["name"] for t in tools] == ["tts"]
    config = tools[0]["configSchema"]["properties"]
    # The engine has to be visible in the device panel, or switching it means
    # rebuilding the image (see PR #112 review).
    assert config["tts_engine"]["enum"] == list(tts.TTS_ENGINES)
    assert vits2.TTSPlugin.PREFIX == "tts"


# ── ACP callback and error reporting (device regressions) ────────────────────

def test_acp_callback_tolerates_the_self_signed_agent_core_cert(monkeypatch):
    """Agent Core serves HTTPS with a self-signed cert.

    Without an unverified context every completion POST raised
    CERTIFICATE_VERIFY_FAILED, so no speak action ever completed and the ACP
    barrier waited out its full timeout on each utterance.
    """
    import ssl

    captured = {}

    def fake_urlopen(request, timeout=0, context=None):
        captured["url"] = request.full_url
        captured["context"] = context
        captured["body"] = request.data
        return _NullResponse()

    class _NullResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("AGENT_CORE_URL", "https://localhost:15678")

    vits2._complete_action("speak-1", "你好", 3, interrupted=False)

    assert captured["url"].endswith("/api/acp/complete")
    ctx = captured["context"]
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.verify_mode == ssl.CERT_NONE and ctx.check_hostname is False
    assert b'"status": "completed"' in captured["body"]


def test_load_error_keeps_the_underlying_cause(monkeypatch):
    """The dashboard must show why TensorRT was unavailable, not just that."""
    plugin, _, _ = _plugin(monkeypatch)

    import utils.model_downloader as md

    def explode(model_dir, family=None):
        try:
            raise ImportError(
                "libnvdla_compiler.so: cannot open shared object file: "
                "No such file or directory"
            )
        except ImportError as cause:
            raise RuntimeError("TensorRT is not available in this runtime") from cause

    monkeypatch.setattr(md, "ensure_vits2_model", explode, raising=False)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})

    assert _wait_until(
        lambda: plugin.dispatch("tts", {"action": "info"})["state"] == "error"
    )
    error = plugin.dispatch("tts", {"action": "info"})["error"]
    assert "TensorRT is not available" in error
    assert "libnvdla_compiler.so" in error


def test_info_while_loading_reports_the_pending_output_topic(monkeypatch):
    """The dashboard subscribes to whatever info() reports — it must be real.

    Agent Core's start sequencer calls info() with only instance_id, and while
    the model loads there is no node to ask. Falling back to /perception/tts
    registered the wrong topic on the bus, so the waveform stayed empty while
    audio flowed on <input_topic>/tts. Only reproducible on a cold start: with
    the engine resident, start returns running and info reads the live node.
    """
    plugin, executor, state = _plugin(monkeypatch, gated=True)
    plugin.dispatch("tts", {"action": "start", "instance_id": "card-x",
                            "input_topic": "/remote_control/message"})

    loading = plugin.dispatch("tts", {"action": "info", "instance_id": "card-x"})
    assert loading["state"] == "loading"
    assert [t["topic"] for t in loading["topic_out"]] == [
        "/remote_control/message/tts"
    ]
    assert [t["topic"] for t in loading["topic_in"]] == ["/remote_control/message"]

    # And the same topic once it is actually up.
    state["release"]()
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    running = plugin.dispatch("tts", {"action": "info", "instance_id": "card-x"})
    assert running["state"] == "running"
    assert [t["topic"] for t in running["topic_out"]] == [
        "/remote_control/message/tts"
    ]


# ── reading language ─────────────────────────────────────────────────────────
#
# The frontend's real language.prepare needs jieba, WeText and a model release,
# none of which a laptop has, so these replace the module with a recorder. What
# is under test is the plumbing: which preference reaches prepare, what it is
# told about the previous utterance, and what reaches the adapter.

@pytest.fixture
def prepared(monkeypatch):
    """Swap frontend.language for a recorder; returns its call log."""
    import sys
    import types

    calls = []

    def prepare(text, preference="auto", previous=None):
        calls.append((text, preference, previous))
        resolved = preference if preference in ("zh", "en") else "zh"
        return f"<{text}>", (preference if preference != "auto" else ""), resolved

    module = types.ModuleType("plugins.vits2_tts_trt.frontend.language")
    module.prepare = prepare
    monkeypatch.setitem(sys.modules, "plugins.vits2_tts_trt.frontend.language", module)
    return calls


def test_speak_reads_in_the_language_it_asks_for(monkeypatch, prepared):
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "2026 10/20",
                            "reading_language": "en"})

    assert _wait_until(lambda: _installed(plugin).spoken == ["<2026 10/20>"])
    assert prepared[0][:2] == ("2026 10/20", "en")
    assert _installed(plugin).readings == ["en"]


def test_speak_without_a_language_reads_by_context(monkeypatch, prepared):
    """There is no card setting: anything that does not ask for a reading —
    on_notify, the input topic, an LLM that leaves the argument out — is auto."""
    plugin, executor, state = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "一"})
    # An empty argument is "not specified", which the canvas sends for a blank field.
    plugin.dispatch("tts", {"action": "speak", "text": "二", "reading_language": ""})
    # A reading_language left in a saved card config from before is ignored.
    plugin.dispatch("tts", {"action": "config", "reading_language": "zh"})
    plugin.dispatch("tts", {"action": "speak", "text": "三"})

    assert _wait_until(lambda: len(prepared) == 3)
    assert [call[1] for call in prepared] == ["auto", "auto", "auto"]
    # readings is appended on the synth thread, one step after prepare's
    # product reaches it: wait for the entries themselves instead of on
    # prepared, or the third can still be missing when this asserts.
    assert _wait_until(lambda: _installed(plugin).readings == ["", "", ""])
    assert state["loads"] == 1


def test_auto_is_told_the_previous_utterances_language(monkeypatch, prepared):
    """A bare date after an English sentence should be read in English."""
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "a", "reading_language": "en"})
    plugin.dispatch("tts", {"action": "speak", "text": "b"})

    assert _wait_until(lambda: len(prepared) == 2)
    assert prepared[0][2] is None
    assert prepared[1] == ("b", "auto", "en")


def test_unknown_reading_language_is_refused_before_queueing(monkeypatch, prepared):
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    with pytest.raises(ValueError, match="reading_language"):
        plugin.dispatch("tts", {"action": "speak", "text": "x", "reading_language": "ja"})
    time.sleep(0.2)
    assert prepared == [] and _installed(plugin).spoken == []


def test_a_failing_language_step_still_speaks_the_original_text(monkeypatch, prepared):
    """Falling back to the plain reading is always better than silence."""
    import sys

    def broken(text, preference="auto", previous=None):
        raise RuntimeError("frontend exploded")

    monkeypatch.setattr(
        sys.modules["plugins.vits2_tts_trt.frontend.language"], "prepare", broken
    )
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "精度是5μm"})

    assert _wait_until(lambda: _installed(plugin).spoken == ["精度是5μm"])
    assert _installed(plugin).readings == [""]


def test_speak_before_ready_keeps_its_language(monkeypatch, prepared):
    fired = _fire_log(monkeypatch)
    plugin, executor, state = _plugin(monkeypatch, gated=True)
    plugin.dispatch("tts", {"action": "speak", "text": "x", "reading_language": "en",
                            "error": True})
    assert state["entered"].wait(3)
    state["release"]()

    assert _wait_until(lambda: _installed(plugin) and _installed(plugin).spoken == ["<x>"])
    assert _installed(plugin).readings == ["en"]
    # The utterance queued while the model loaded keeps its error flag too.
    assert _wait_until(
        lambda: fired == [("on_speaking", {"text": "x", "error": True}), ("on_idle", None)]
    )


# ── the speak error flag rides to the card on the hooks ──────────────────────

def _fire_log(monkeypatch):
    """Capture fire_hook calls; the worker resolves the module global at call time."""
    fired = []
    monkeypatch.setattr(
        vits2, "fire_hook", lambda name, params=None: fired.append((name, params))
    )
    return fired


def test_the_speak_error_flag_fires_on_speaking_with_the_error_state(
        monkeypatch, prepared, completions):
    """An utterance spoken with `error: true` tells the bound card on the hook:
    on_speaking carries {"error": true} while it talks (the A3 face_play card
    shows the error face first), on_idle closes the utterance out."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "查不到了", "error": True})

    assert _wait_until(lambda: _installed(plugin).spoken == ["<查不到了>"])
    assert _wait_until(
        lambda: fired == [("on_speaking", {"text": "查不到了", "error": True}),
                          ("on_idle", None)]
    )
    # The ACP completion comes right after on_idle. Waiting for it keeps it in
    # this test: once the test is over it would go to the real _complete_action
    # and POST to agent-core.
    assert _wait_until(lambda: len(completions) == 1)


def test_a_normal_speak_carries_only_its_text(monkeypatch, prepared, completions):
    """A screen card captions the voice from `text`. It is the text that was
    asked for, not the frontend's reading of it (`<好了>` here), and `error` is
    absent rather than false."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "好了"})

    assert _wait_until(lambda: _installed(plugin).spoken == ["<好了>"])
    assert _wait_until(
        lambda: fired == [("on_speaking", {"text": "好了"}), ("on_idle", None)]
    )
    assert _wait_until(lambda: len(completions) == 1)


def test_a_topic_utterance_also_closes_with_on_idle(monkeypatch, prepared):
    """Topic-driven utterances have no action_id, but on_idle still fires —
    a face card bound to it must not stick on the talking face."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")
    node = executor.nodes[0]

    msg = vits2.String()
    msg.data = json.dumps({"text": "遥控说话"})
    node._text_callback(msg)

    assert _wait_until(lambda: _installed(plugin).spoken == ["<遥控说话>"])
    assert _wait_until(
        lambda: fired == [("on_speaking", {"text": "遥控说话"}), ("on_idle", None)]
    )


def test_queued_utterances_each_carry_their_own_text(monkeypatch, prepared, completions):
    """The text goes out when its own utterance starts, not when it is queued,
    so a caption never runs ahead to a sentence that is still waiting."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    plugin.dispatch("tts", {"action": "speak", "text": "第一句"})
    plugin.dispatch("tts", {"action": "speak", "text": "第二句"})

    assert _wait_until(lambda: len(completions) == 2)
    assert fired == [
        ("on_speaking", {"text": "第一句"}), ("on_idle", None),
        ("on_speaking", {"text": "第二句"}), ("on_idle", None),
    ]


def test_an_interrupted_queue_never_announces_the_dropped_utterance(
        monkeypatch, prepared, completions):
    """Interrupting while one utterance plays and another waits closes the first
    with on_idle; the second was never heard, so its text never goes out."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    release = threading.Event()

    def held_stream(text, reading_language=None):
        yield b"\x00" * (vits2.CHUNK_BYTES * max(1, vits2.PREBUFFER_FRAMES))
        release.wait(5)

    monkeypatch.setattr(_installed(plugin), "synthesize_stream", held_stream)
    try:
        plugin.dispatch("tts", {"action": "speak", "text": "正在说"})
        plugin.dispatch("tts", {"action": "speak", "text": "还没说"})
        assert _wait_until(lambda: fired == [("on_speaking", {"text": "正在说"})])
        plugin.dispatch("tts", {"action": "interrupt"})
    finally:
        release.set()

    assert _wait_until(lambda: len(completions) == 2)
    assert fired == [("on_speaking", {"text": "正在说"}), ("on_idle", None)]


def test_a_mid_utterance_failure_still_closes_with_on_idle(monkeypatch, prepared, completions):
    """on_speaking has been fired for the first frame; if synthesis fails
    after that, the exception path must still fire on_idle or a card bound
    to it stays on the talking face."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    def failing_stream(text, reading_language=None):
        yield b"\x00" * (vits2.CHUNK_BYTES * vits2.PREBUFFER_FRAMES)
        raise RuntimeError("TensorRT failed mid-stream")

    monkeypatch.setattr(_installed(plugin), "synthesize_stream", failing_stream)
    plugin.dispatch("tts", {"action": "speak", "text": "说话到一半失败"})

    assert _wait_until(
        lambda: fired == [("on_speaking", {"text": "说话到一半失败"}), ("on_idle", None)])
    assert _wait_until(lambda: len(completions) == 1)


def test_an_utterance_with_no_audio_fires_neither_hook(monkeypatch, prepared, completions):
    """on_idle is paired with on_speaking on the normal path too: an utterance
    that ends without ever producing a frame never told a card it was speaking,
    so it must not send an on_idle on its own."""
    fired = _fire_log(monkeypatch)
    plugin, executor, _ = _plugin(monkeypatch)
    plugin.dispatch("tts", {"action": "start", "input_topic": "/say"})
    assert _wait_until(lambda: executor.nodes and executor.nodes[0].state == "running")

    def silent_stream(text, reading_language=None):
        return
        yield  # pragma: no cover  (keeps this a generator that yields nothing)

    monkeypatch.setattr(_installed(plugin), "synthesize_stream", silent_stream)
    plugin.dispatch("tts", {"action": "speak", "text": "没有声音的一句话"})

    # on_idle precedes the action completion, which is the point past which the
    # utterance can no longer send a hook.
    assert _wait_until(lambda: len(completions) == 1)
    assert completions[0][2] == 0, "no frame was sent"
    assert fired == []


# ── the shared tts tool keeps its shape for every engine ─────────────────────

def test_each_card_action_shows_only_its_own_fields():
    """The canvas card shows fields per action from x-action-params, and
    agent-core presents each action to the LLM as its own tool from the same
    table. Only speak takes anything; nothing routing-related is offered —
    instance_id comes from the canvas binding, and a value the LLM made up
    would override it (agent-core injects it only when absent)."""
    schema = tts.TOOLS[0]["inputSchema"]
    assert schema["properties"]["action"]["enum"] == [
        "start", "stop", "speak", "info", "config", "interrupt", "support_language"]
    params = {action: spec["params"] for action, spec in schema["x-action-params"].items()}
    assert params == {"speak": ["text", "reading_language", "error"],
                      "interrupt": [], "support_language": []}
    assert schema["x-action-params"]["speak"]["required"] == ["text"]
    for name in ("instance_id", "turn_id"):
        assert name not in schema["properties"]
    # The split must not break the completion barrier or the notify hook.
    assert schema["x-completion"]["actions"] == ["speak"]
    assert schema["x-hooks"]["on_notify"] == {"action": "speak"}


def test_reading_language_is_a_speak_argument_not_a_card_setting():
    assert "reading_language" not in tts.TOOLS[0]["configSchema"]["properties"]
    assert "reading_language" not in tts.SHARED_CONFIG_KEYS
    # Not an enum: the canvas debug panel preselects an enum's first value,
    # which would force a reading on every test speak instead of auto.
    speak_arg = tts.TOOLS[0]["inputSchema"]["properties"]["reading_language"]
    assert "enum" not in speak_arg


def test_the_vits2_release_is_served_from_our_cos():
    """Models come from the project's own COS, never a personal hub account:
    a robot's TTS must not depend on somebody else's repository staying up."""
    import utils.model_downloader as md

    assert md.VITS2_MODEL_BASE == md.COS_BASE
    for family, entry in md.VITS2_MODEL_ARCHIVES.items():
        assert family in entry["archive"] and entry["archive"].endswith(".tar.gz")
        assert len(entry["sha256"]) == 64 and entry["size"] > 0
