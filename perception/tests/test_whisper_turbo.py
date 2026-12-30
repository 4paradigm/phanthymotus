"""Whisper lifecycle and verified downloads, without GPU, audio assets or network."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
import wave

import pytest

from plugins import asr
from plugins.whisper_turbo import WhisperTurboAdapter
from utils import install_whisper_turbo as install
from utils import model_downloader as downloads
from utils.model_progress import fetch_status
from vision_stubs import _FakeExecutor


def metadata(data, **extra):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), **extra}


def wav_bytes():
    audio = io.BytesIO()
    with wave.open(audio, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\0\0" * 1600)
    return audio.getvalue()


class Chunks(io.BytesIO):
    def read(self, size=-1):
        return super().read(min(size, 2) if size >= 0 else size)


def test_download_progress_fallback_and_verified_cache(tmp_path, monkeypatch, caplog):
    data = b"01234567890123456789"
    files = {"model/weights.bin": metadata(data)}
    calls, status = [], []
    def open_url(url, **kwargs):
        calls.append(url)
        return Chunks(b"x" * len(data) if "bad.test" in url else data)
    monkeypatch.setattr(downloads, "urlopen", open_url)
    monkeypatch.setattr(downloads.time, "sleep", lambda _: None)
    progress, _ = fetch_status(status.append, "Whisper Turbo")
    args = ("whisper-test", str(tmp_path), ["https://bad.test", "https://good.test"], files)
    downloads.ensure_verified_bundle(*args, progress_cb=progress)
    assert (tmp_path / "model/weights.bin").read_bytes() == data
    assert calls[-1] == "https://good.test/model/weights.bin"
    assert "SHA256 mismatch" in caplog.text
    assert "(ValueError)" in caplog.text
    assert any("10%" in line for line in status) and any("100%" in line for line in status)
    calls.clear()
    status.clear()
    downloads.ensure_verified_bundle(*args, progress_cb=progress)
    assert calls == status == []


def test_bad_download_keeps_existing_cache_and_skips_valid_files(tmp_path, monkeypatch):
    good = b"verified"
    (tmp_path / "keep.bin").write_bytes(good)
    (tmp_path / "model.bin").write_bytes(b"old")
    files = {"keep.bin": metadata(good), "model.bin": metadata(b"new")}
    calls = []
    monkeypatch.setattr(downloads, "urlopen", lambda url, **kw: calls.append(url) or Chunks(b"bad"))
    monkeypatch.setattr(downloads.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="model.bin"):
        downloads.ensure_verified_bundle("whisper-test", str(tmp_path), "https://bad.test", files)
    assert all(url.endswith("/model.bin") for url in calls)
    assert (tmp_path / "keep.bin").read_bytes() == good
    assert (tmp_path / "model.bin").read_bytes() == b"old"
    assert not list(tmp_path.glob(".whisper-test-*"))


@pytest.mark.parametrize("jp", ["511", "61"])
def test_installer_layout_and_warm_cache(tmp_path, monkeypatch, jp):
    blobs = {name: b"data" for name in [
        "jp511/bin/whisper_turbo_worker", "jp511/bin/whisper_turbo_worker.native",
        "jp61/bin/whisper_turbo_worker",
        "jp511/lib/libwhisper.so.1.8.3", "jp61/lib/libwhisper.so.1.8.3",
        install.MODEL_FILE, "lora/ja.wslr",
        "LICENSE.whisper", "LICENSE.whisper.cpp", "MODEL_CARD.json"]}
    manifest = {"files": [{"path": name, **metadata(data)} for name, data in blobs.items()],
                "cuda_runtime_packages": {"jp511": [
                    {"filename": "cuda.deb", "url": "https://nvidia.test/cuda.deb", **metadata(b"cuda")}]}}
    raw = json.dumps(manifest).encode()
    blobs.update({"release.json": raw, "cuda.deb": b"cuda"})
    monkeypatch.setattr(install, "MANIFEST_SIZE", len(raw))
    monkeypatch.setattr(install, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(install, "_sources", lambda: ["https://release.test"])
    rebuilt = b"rebuilt for glibc 2.31"
    monkeypatch.setattr(install, "OVERRIDES_URL", "https://override.test")
    monkeypatch.setattr(install, "OVERRIDES", {
        "jp511": {"jp511/bin/whisper_turbo_worker.native": metadata(rebuilt)}})
    calls, extractions = [], []
    def open_url(url, **kwargs):
        calls.append(url)
        if urlsplit(url).hostname == "override.test":
            return io.BytesIO(rebuilt)
        return io.BytesIO(blobs[urlsplit(url).path.lstrip("/")])
    def extract(command, **kwargs):
        extractions.append(command)
        Path(command[-1]).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(downloads, "urlopen", open_url)
    monkeypatch.setattr(subprocess, "run", extract)
    worker = install.ensure_release(tmp_path, jp)
    assert worker == tmp_path / ("jp" + jp) / "bin/whisper_turbo_worker"
    assert worker.stat().st_mode & 0o111
    if jp == "511":
        native = worker.with_name("whisper_turbo_worker.native")
        assert native.stat().st_mode & 0o111 and native.read_bytes() == rebuilt
        assert "https://override.test/jp511/bin/whisper_turbo_worker.native" in calls
    else:
        assert not any("override.test" in url for url in calls)
    assert (tmp_path / install.MODEL_FILE).read_bytes() == b"data"
    assert (tmp_path / "model/lora").resolve() == tmp_path / "lora"
    assert (worker.parent.parent / "lib/libwhisper.so").resolve().name == "libwhisper.so.1.8.3"
    assert not (tmp_path / ("jp61" if jp == "511" else "jp511")).exists()
    assert len(extractions) == (1 if jp == "511" else 0)
    if extractions:
        assert extractions[0][-1] == str(tmp_path / "jp511/cuda-runtime")
    calls.clear()
    install.ensure_release(tmp_path, jp)
    assert calls == []


def test_drive_os_runtime_comes_from_cos_and_model_from_the_release(tmp_path, monkeypatch):
    """dos70 has no runtime in the release: worker and libs are ours, the model is theirs."""
    blobs = {name: b"data" for name in [
        "jp61/bin/whisper_turbo_worker", "jp61/lib/libwhisper.so.1.8.3",
        install.MODEL_FILE, "lora/ja.wslr",
        "LICENSE.whisper", "LICENSE.whisper.cpp", "MODEL_CARD.json"]}
    manifest = {"files": [{"path": name, **metadata(data)} for name, data in blobs.items()]}
    raw = json.dumps(manifest).encode()
    blobs["release.json"] = raw
    monkeypatch.setattr(install, "MANIFEST_SIZE", len(raw))
    monkeypatch.setattr(install, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(install, "_sources", lambda: ["https://release.test"])
    ours = {"dos70/bin/whisper_turbo_worker": b"worker for sm_101",
            "dos70/lib/libwhisper.so.1.8.3": b"libwhisper",
            "dos70/lib/libggml-cuda.so.0.9.5": b"ggml-cuda"}
    monkeypatch.setattr(install, "DOS70_URL", "https://dos70.test")
    monkeypatch.setattr(install, "DOS70_RUNTIME", {n: metadata(b) for n, b in ours.items()})
    calls = []
    def open_url(url, **kwargs):
        calls.append(url)
        parts = urlsplit(url)
        path = parts.path.lstrip("/")
        return io.BytesIO(ours[path] if parts.hostname == "dos70.test" else blobs[path])
    monkeypatch.setattr(downloads, "urlopen", open_url)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no CUDA debs on dos70"))
    worker = install.ensure_release(tmp_path, "dos70")
    assert worker == tmp_path / "dos70/bin/whisper_turbo_worker"
    assert worker.read_bytes() == b"worker for sm_101" and worker.stat().st_mode & 0o111
    assert (tmp_path / install.MODEL_FILE).read_bytes() == b"data"
    assert (worker.parent.parent / "lib/libggml-cuda.so").resolve().name == "libggml-cuda.so.0.9.5"
    assert not (tmp_path / "jp61").exists()
    assert not any("jp61" in url for url in calls)


def test_drive_os_runtime_pins_are_complete():
    names = set(install.DOS70_RUNTIME)
    assert "dos70/bin/whisper_turbo_worker" in names
    assert {"libggml.so", "libggml-base.so", "libggml-cpu.so", "libggml-cuda.so", "libwhisper.so"} == {
        n.rsplit("/", 1)[1].split(".so.")[0] + ".so" for n in names if "/lib/" in n}
    for pin in install.DOS70_RUNTIME.values():
        assert pin["size"] > 0 and len(pin["sha256"]) == 64


def test_binary_overrides_only_replace_files_of_their_own_jetpack():
    for family, files in install.OVERRIDES.items():
        assert family in install.RUNTIMES
        for name, pin in files.items():
            assert name.startswith(family + "/")
            assert pin["size"] > 0 and len(pin["sha256"]) == 64


def test_verified_mirror_override_retains_public_fallback(monkeypatch):
    monkeypatch.setenv("WHISPER_TURBO_MODEL_BASE_URL", "https://mirror.test/fixed")
    assert install._sources()[0] == "https://mirror.test/fixed"
    assert install.API_URL in install._sources()


def test_invalid_family_fails_before_cache_creation(tmp_path):
    with pytest.raises(ValueError, match="Unknown model bundle family"):
        install.ensure_release(tmp_path / "unused", "unknown")
    assert not (tmp_path / "unused").exists()


def test_runtime_family_comes_from_the_host_not_an_env(tmp_path, monkeypatch):
    from utils import tensorrt_runtime
    monkeypatch.setattr(tensorrt_runtime, "tensorrt_family", lambda: "jp7x")
    with pytest.raises(RuntimeError, match="No model bundle for TensorRT family jp7x"):
        install.ensure_release(tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


class FakeWhisper(WhisperTurboAdapter):
    """Counts the lifecycle calls the plugin makes; no worker, no GPU."""
    def __init__(self):
        self.prepared = self.released = 0
    def prepare(self, on_status=None):
        self.prepared += 1
    def release(self):
        self.released += 1


def running_plugin(monkeypatch, cfg, adapters):
    def build(cfg, on_status=None):
        adapter = FakeWhisper() if cfg["asr_model"] == "whisper-turbo-q5" else SimpleNamespace(
            prepare=lambda on_status=None: None, release=lambda: None)
        adapters.append(adapter)
        return adapter
    def start_node(node):
        node.state = "running"
        started.append(node._language)
        return {"state": "running"}
    def stop_node(node):
        node.state = "idle"
        return {"state": "idle"}
    started = []
    monkeypatch.setattr(asr, "_build_asr_adapter", build)
    monkeypatch.setattr(asr._ASRNode, "start", start_node)
    monkeypatch.setattr(asr._ASRNode, "stop", stop_node)
    return asr.ASRPlugin(cfg, _FakeExecutor()), started


def wait_loaded(plugin):
    deadline = time.monotonic() + 2
    while plugin._loading and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not plugin._loading


def test_gpu_only_model_takes_gpu_unless_cpu_was_explicitly_asked_for(monkeypatch):
    adapters = []
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "whisper-turbo-q5", "device": "cpu"}, adapters)
    assert plugin._device == "gpu"
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "sensevoice-small", "device": "cpu"}, adapters)
    # The form still carries the previous model's device: that is not a request.
    assert plugin.dispatch("asr", {"action": "config", "asr_model": "whisper-turbo-q5",
                                   "device": "cpu"})["device"] == "gpu"
    wait_loaded(plugin)
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "sensevoice-small", "device": "gpu"}, adapters)
    assert plugin.dispatch("asr", {"action": "config", "asr_model": "whisper-turbo-q5",
                                   "device": "cpu"})["status"] == "error"


def test_saved_whisper_configs_keep_auto_then_apply_fixed_language(monkeypatch):
    saved = {"asr_model": "whisper-turbo-q5", "device": "gpu", "language": "zh-CN"}
    plugin, started = running_plugin(monkeypatch, saved.copy(), [])
    # Old saved cards sent language=zh-CN even when Whisper used automatic LID.
    assert plugin.dispatch("asr", {"action": "config", **saved})["whisper_language"] == "auto"
    card = {"instance_id": "card", "input_topic": "/mic"}
    assert plugin.dispatch("asr", {"action": "start", **card})["state"] == "running"
    assert plugin.dispatch("asr", {"action": "config", "whisper_language": "ja"})["whisper_language"] == "ja"
    assert plugin.dispatch("asr", {"action": "config", "whisper_language": "auto"})["whisper_language"] == "auto"
    assert plugin.dispatch("asr", {"action": "config", "whisper_language": "xx"})["status"] == "error"
    assert started == ["auto", "ja", "auto"]
    plugin.dispatch("asr", {"action": "stop", **card})


def test_last_stop_releases_the_worker_and_start_brings_it_back(monkeypatch):
    adapters = []
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "whisper-turbo-q5", "device": "gpu"}, adapters)
    whisper = adapters[0]
    for key in ("a", "b"):
        assert plugin.dispatch("asr", {"action": "start", "instance_id": key,
                                       "input_topic": "/mic/" + key})["state"] == "running"
    plugin.dispatch("asr", {"action": "stop", "instance_id": "a"})
    assert whisper.released == 0            # b still listens
    plugin.dispatch("asr", {"action": "stop", "instance_id": "b"})
    assert whisper.released == 1
    prepared = whisper.prepared
    assert plugin.dispatch("asr", {"action": "start", "instance_id": "a",
                                   "input_topic": "/mic/a"})["state"] == "running"
    assert whisper.prepared == prepared + 1 and plugin._adapter is whisper
    plugin.dispatch("asr", {"action": "stop"})


def test_switching_away_releases_the_old_backend(monkeypatch):
    adapters = []
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "whisper-turbo-q5", "device": "gpu"}, adapters)
    plugin.dispatch("asr", {"action": "start", "instance_id": "card", "input_topic": "/mic"})
    plugin.dispatch("asr", {"action": "config", "asr_model": "sensevoice-small", "device": "cpu"})
    wait_loaded(plugin)
    assert adapters[0].released >= 1 and plugin._adapter is adapters[1] and not plugin._nodes


def test_failed_prepare_on_start_reports_an_error(monkeypatch):
    adapters = []
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "whisper-turbo-q5", "device": "gpu"}, adapters)
    def broken(on_status=None):
        raise RuntimeError("no CUDA")
    adapters[0].prepare = broken
    result = plugin.dispatch("asr", {"action": "start", "instance_id": "card", "input_topic": "/mic"})
    assert result["state"] == "error" and "no CUDA" in result["message"] and not plugin._nodes


def fake_worker(tmp_path, body):
    worker = tmp_path / "worker"
    worker.write_text("#!/usr/bin/env python3\nimport json,sys,time,pathlib\n" + body)
    worker.chmod(0o755)
    adapter = WhisperTurboAdapter(str(tmp_path))
    adapter._worker = worker          # skip the release download
    return adapter


@pytest.fixture(autouse=True)
def no_cuda_preload(monkeypatch):
    monkeypatch.setattr("ctypes.util.find_library", lambda _: None)


def test_worker_protocol_reuses_one_process_and_returns_language(tmp_path):
    adapter = fake_worker(tmp_path,
        "print(json.dumps({'ready':True,'gpu':True,'lora_adapters':0}),flush=True)\n"
        "for line in sys.stdin:\n"
        " language=json.loads(line).get('language')\n"
        " print(json.dumps({'raw_text':language or 'auto',"
        "'predicted_language':language or 'ja'}),flush=True)\n")
    try:
        adapter.prepare()
        pid = adapter._process.pid
        assert adapter.transcribe_rich(wav_bytes()) == ("auto", {"lang": "ja"})
        assert adapter.transcribe_rich(wav_bytes(), "th") == ("th", {"lang": "th"})
        assert adapter.transcribe_rich(wav_bytes(), "zh-CN") == ("zh", {"lang": "zh"})
        with pytest.raises(ValueError, match="Unsupported Whisper Turbo language"):
            adapter.transcribe(wav_bytes(), "xx")
        assert adapter._process.pid == pid
    finally:
        adapter.release()
    assert adapter._process is None


@pytest.mark.parametrize("text,end_pos,expected", [
    ("小范小范你好", 4, "valid"),
    ("嗯，小范小范你好", 5, "unknown"),
])
def test_whisper_wake_direction_uses_existing_no_alignment_rules(
    tmp_path, monkeypatch, text, end_pos, expected
):
    adapter = WhisperTurboAdapter(str(tmp_path))
    assert isinstance(adapter, asr.ASRAdapter)
    monkeypatch.setattr(adapter, "_transcribe", lambda *_: (text, "zh"))
    transcript, tags, alignment = adapter.transcribe_aligned(b"protocol fixture", "auto")
    assert transcript == text and tags == {"lang": "zh"} and alignment is None
    char_ends = [i + 1 for i, char in enumerate(text) if char != "，"]
    fields = asr._wake_direction_fields(
        transcript, char_ends, end_pos, 4, 1700000000.0, 0,
        [(90, 1700000000000000, 1700000000500000)], True, alignment=alignment)
    assert fields["speaker_direction_state"] == expected


def test_release_interrupts_busy_worker_and_queued_calls_cannot_restart_it(tmp_path, monkeypatch):
    import subprocess
    marker = tmp_path / "received"
    adapter = fake_worker(tmp_path,
        "print(json.dumps({'ready':True,'gpu':True,'lora_adapters':0}),flush=True)\n"
        "for line in sys.stdin:\n"
        f" pathlib.Path({str(marker)!r}).write_text('received')\n"
        " time.sleep(30)\n")
    processes, errors = [], []
    original = subprocess.Popen
    def spawn(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(subprocess, "Popen", spawn)
    closed, queued = threading.Event(), threading.Event()
    def recognize():
        queued.set()
        try:
            adapter.transcribe(wav_bytes())
        except RuntimeError as error:
            errors.append(error)
    def close():
        try:
            adapter.release()
        finally:
            closed.set()
    first, second = threading.Thread(target=recognize), threading.Thread(target=recognize)
    closer = threading.Thread(target=close)
    try:
        adapter.prepare()
        first.start()
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        queued.clear()
        second.start()
        assert queued.wait(2)
        closer.start()
        assert closed.wait(3)
        for thread in (first, second):
            thread.join(3)
        assert len(processes) == 1 and processes[0].poll() is not None
        assert not first.is_alive() and not second.is_alive() and len(errors) == 2
        assert adapter._process is None
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        for thread in (first, second, closer):
            if thread.ident is not None:
                thread.join(3)
        adapter.release()


def test_worker_missing_language_adapters_fails_to_start(tmp_path):
    (tmp_path / "lora").mkdir()
    (tmp_path / "lora" / "ja.wslr").write_bytes(b"adapter")
    adapter = fake_worker(tmp_path,
        "print(json.dumps({'ready':True,'gpu':True,'lora_adapters':0}),flush=True)\n"
        "for line in sys.stdin: pass\n")
    with pytest.raises(RuntimeError, match="0 of 1 language adapters"):
        adapter.prepare()
    assert adapter._process is None


def test_transient_worker_failure_recovers_but_release_is_final_until_prepare(tmp_path):
    marker = tmp_path / "booted"
    adapter = fake_worker(tmp_path,
        f"marker=pathlib.Path({str(marker)!r})\n"
        "first=not marker.exists()\nmarker.touch()\n"
        "print(json.dumps({'ready':True,'gpu':True,'lora_adapters':0}),flush=True)\n"
        "for line in sys.stdin:\n"
        " print(json.dumps({'error':'temporary'} if first else "
        "{'raw_text':'recovered','predicted_language':'en'}),flush=True)\n")
    try:
        adapter.prepare()
        with pytest.raises(RuntimeError, match="temporary"):
            adapter.transcribe(wav_bytes())
        assert adapter._process is None
        assert adapter.transcribe(wav_bytes()) == "recovered"
        adapter.release()
        with pytest.raises(RuntimeError, match="released"):
            adapter.transcribe(wav_bytes())
        assert adapter._process is None
        adapter.prepare()
        assert adapter.transcribe(wav_bytes()) == "recovered"
    finally:
        adapter.release()
