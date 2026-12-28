"""ASR must hear again by itself after its VAD process crashes or hangs.

Real child processes, a stand-in for `_vad_worker` (no model). `SIGSTOP` plays
the U1 failure: the process aborted, but stayed "alive" with no exit code for the
24 minutes its core dump took, and ASR heard nothing for a day.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import types

import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (ROS stubs + sys.path)

import plugins.asr as asr  # noqa: E402

pytestmark = pytest.mark.skipif(
    multiprocessing.get_start_method() != "fork",
    reason="the stand-in worker reaches the child through fork")

UTTERANCE = b"\1\0" * 16000


def _echo_worker(pcm_q, result_q, stop_evt, *args):
    """Beats like the real worker and turns every chunk into one utterance."""
    heartbeat = args[-1]
    while not stop_evt.is_set():
        heartbeat.value = time.monotonic()
        try:
            pcm_q.get(timeout=0.1)
        except queue.Empty:
            continue
        now = time.time()
        result_q.put((UTTERANCE, now - 1, now, 0, False))


def _crashing_worker(*args):
    os._exit(1)


class _Adapter:
    def __init__(self):
        self.heard = queue.Queue()

    def transcribe_rich(self, wav, language, include_emotion=False):
        self.heard.put(threading.current_thread())
        return "你好", {}


def _chunk():
    stamp = types.SimpleNamespace(sec=1700000000, nanosec=0)
    return types.SimpleNamespace(format="audio/pcm-16k", data=b"\0\0" * 512,
                                 header=types.SimpleNamespace(stamp=stamp))


def _wait(condition, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def start(monkeypatch):
    audio = types.ModuleType("audio_msgs.msg")
    audio.AudioChunk = object
    monkeypatch.setitem(sys.modules, "audio_msgs", types.ModuleType("audio_msgs"))
    monkeypatch.setitem(sys.modules, "audio_msgs.msg", audio)
    monkeypatch.setattr(asr, "VAD_HEARTBEAT_LIMIT_S", 1.0)
    nodes = []

    def _start(worker=_echo_worker):
        monkeypatch.setattr(asr, "_vad_worker", worker)
        node = asr._ASRNode("/mic", _Adapter(), "zh-CN", kws_cfg={"trigger_mode": "vad"})
        node._first_chunk_event = threading.Event()
        real = node.create_subscription

        def subscribe(*args, **kwargs):
            sub = real(*args, **kwargs)
            node._audio_cb(_chunk())        # the first chunk, so start() returns
            return sub

        node.create_subscription = subscribe
        nodes.append(node)
        assert node.start()["state"] == "running"
        return node

    yield _start
    for node in nodes:
        node.stop()


def _hears(node):
    while not node._adapter.heard.empty():
        node._adapter.heard.get()
    node._audio_cb(_chunk())
    return _wait(lambda: not node._adapter.heard.empty(), 3.0)


@pytest.mark.parametrize("sig", [signal.SIGABRT, signal.SIGSTOP],
                         ids=["crashed", "alive-but-silent"])
def test_asr_hears_again_after_the_vad_worker_is_lost(start, sig):
    node = start()
    assert _hears(node)
    lost, subscription = node._vad_proc.pid, node._sub

    os.kill(lost, sig)

    assert _wait(lambda: node._vad_proc is not None and node._vad_proc.pid != lost)
    assert _wait(lambda: node.state == "running")
    assert _hears(node)
    assert node._sub is subscription, "the subscription must survive the restart"
    with pytest.raises(ProcessLookupError):
        os.kill(lost, 0)                    # reaped, not leaked


def test_a_worker_that_keeps_crashing_reports_error_and_is_retried(start, monkeypatch):
    node = start()
    monkeypatch.setattr(asr, "_vad_worker", _crashing_worker)
    os.kill(node._vad_proc.pid, signal.SIGKILL)
    assert _wait(lambda: node.state == "error")

    # Still broken after the immediate retry, so this error is the back-off.
    assert _wait(lambda: node._vad_proc is not None and node._vad_proc.exitcode == 1)
    assert _wait(lambda: node.state == "error")
    monkeypatch.setattr(asr, "_vad_worker", _echo_worker)
    assert _wait(lambda: node.state == "running" and _hears(node))


def test_stop_during_the_back_off_is_not_undone(start, monkeypatch):
    node = start()
    monkeypatch.setattr(asr, "_vad_worker", _crashing_worker)
    os.kill(node._vad_proc.pid, signal.SIGKILL)
    assert _wait(lambda: node._vad_proc is not None and node._vad_proc.exitcode == 1)

    node.stop()
    started = []
    monkeypatch.setattr(node, "_start_pipeline", lambda: started.append(1))
    time.sleep(3.5)                         # past the 2 s back-off

    assert node.state == "idle" and node._vad_proc is None and not started


def test_a_busy_transcription_thread_does_not_join_the_new_pipeline(start):
    node = start()
    release, old = threading.Event(), node._worker_thread
    transcribe = node._adapter.transcribe_rich

    def slow(*args, **kwargs):
        if threading.current_thread() is old:
            release.wait(10)
        return transcribe(*args, **kwargs)

    node._adapter.transcribe_rich = slow
    node._audio_cb(_chunk())
    time.sleep(0.5)                         # the old thread is now in `slow`
    os.kill(node._vad_proc.pid, signal.SIGKILL)
    assert _wait(lambda: node._worker_thread not in (None, old))

    release.set()
    old.join(3)

    assert not old.is_alive()
    assert _hears(node)


def test_the_real_worker_beats_without_any_audio(monkeypatch):
    sherpa = types.ModuleType("sherpa_onnx")
    for name in ("VadModelConfig", "SileroVadModelConfig", "VoiceActivityDetector"):
        setattr(sherpa, name, lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", sherpa)
    from utils import model_downloader
    monkeypatch.setattr(model_downloader, "ensure_model", lambda *a, **k: None)
    beat = types.SimpleNamespace(value=0.0)
    stop = threading.Event()

    def get(timeout):
        stop.set()
        raise queue.Empty

    asr._vad_worker(types.SimpleNamespace(get=get), queue.Queue(), stop,
                    "sherpa_onnx", 0.5, 400, heartbeat=beat)

    assert time.monotonic() - beat.value < 5
