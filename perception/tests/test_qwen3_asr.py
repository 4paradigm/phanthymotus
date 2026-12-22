"""Qwen3-ASR lifecycle, silence pre-gate, and verified downloads (offline)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
import wave

import pytest

from plugins import asr
from plugins.qwen3_asr import Qwen3ASRAdapter
from utils import install_cuda_bundle as cuda_bundle
from utils import install_qwen3_asr as install
from utils import model_downloader as downloads
from vision_stubs import _FakeExecutor


def metadata(data, **extra):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), **extra}


def wav_bytes(amplitude: int = 0, frames: int = 1600) -> bytes:
    audio = io.BytesIO()
    sample = struct.pack("<h", amplitude)
    with wave.open(audio, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(sample * frames)
    return audio.getvalue()


@pytest.mark.parametrize("jp", ["511", "61"])
def test_installer_layout_and_warm_cache(tmp_path, monkeypatch, jp):
    blobs = {name: b"data" for name in [
        "jp511/bin/qwen3_asr_worker", "jp511/bin/qwen3_asr_worker.native",
        "jp61/bin/qwen3_asr_worker", "jp61/bin/qwen3_asr_worker.native",
        install.MODEL_FILE,
        "LICENSE.qwen3-asr", "LICENSE.transcribe.cpp", "MODEL_CARD.json",
    ]}
    manifest = {
        "files": [{"path": name, **metadata(data)} for name, data in blobs.items()],
        "cuda_runtime_packages": {
            "jp511": [{"filename": "cuda-compat.deb", "url": "https://nvidia.test/cuda-compat.deb",
                       **metadata(b"cuda5")}],
            "jp61": [{"filename": "cuda-cudart.deb", "url": "https://nvidia.test/cuda-cudart.deb",
                      **metadata(b"cuda6")}],
        },
    }
    raw = json.dumps(manifest).encode()
    blobs.update({"release.json": raw, "cuda-compat.deb": b"cuda5", "cuda-cudart.deb": b"cuda6"})
    monkeypatch.setattr(install, "MANIFEST_SIZE", len(raw))
    monkeypatch.setattr(install, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(install, "_sources", lambda: ["https://release.test"])
    calls, extractions, statuses = [], [], []

    def open_url(url, **kwargs):
        calls.append(url)
        return io.BytesIO(blobs[urlsplit(url).path.lstrip("/")])

    def extract(command, **kwargs):
        extractions.append(command)
        Path(command[-1]).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(downloads, "urlopen", open_url)
    monkeypatch.setattr(subprocess, "run", extract)

    worker = install.ensure_release(tmp_path, jp, on_status=statuses.append)
    assert worker == tmp_path / ("jp" + jp) / "bin/qwen3_asr_worker"
    assert worker.stat().st_mode & 0o111
    assert worker.with_name("qwen3_asr_worker.native").stat().st_mode & 0o111
    assert (tmp_path / install.MODEL_FILE).read_bytes() == b"data"
    assert not (tmp_path / ("jp61" if jp == "511" else "jp511")).exists()
    assert len(extractions) == 1
    assert extractions[0][-1] == str(tmp_path / ("jp" + jp) / "cuda-runtime")
    assert statuses, "cold install must report progress/stage status"
    # CUDA packages are asked of the COS mirror first; this fake serves only the
    # NVIDIA-shaped path, so the extraction above also proves the fallback.
    assert any(url.startswith(cuda_bundle.CUDA_DEB_MIRROR + "/") for url in calls)

    calls.clear()
    extractions.clear()
    install.ensure_release(tmp_path, jp)
    assert calls == [] and extractions == []


def test_verified_mirror_override_retains_public_fallback(monkeypatch):
    monkeypatch.setenv("QWEN3_ASR_MODEL_BASE_URL", "https://mirror.test/fixed")
    assert install._sources()[0] == "https://mirror.test/fixed"
    assert install.API_URL in install._sources()


def test_sources_prefer_cos_then_public_modelscope(monkeypatch):
    monkeypatch.delenv("QWEN3_ASR_MODEL_BASE_URL", raising=False)
    assert install._sources() == [install.COS_URL, install.BASE_URL, install.API_URL]
    assert install.COS_URL.endswith("/public/qwen3-asr/" + install.REVISION)


def test_invalid_jetpack_fails_before_cache_creation(tmp_path):
    with pytest.raises(RuntimeError, match="JetPack"):
        install.ensure_release(tmp_path / "unused", "dos70")
    # DRIVE OS images do not set QWEN3_ASR_JP_VERSION at all.
    with pytest.raises(RuntimeError, match="not on a non-JetPack image; choose another ASR model"):
        install.ensure_release(tmp_path / "unused", "")
    assert not (tmp_path / "unused").exists()


class FakeQwen3(Qwen3ASRAdapter):
    """Counts lifecycle calls the plugin makes; no worker, no GPU."""

    def __init__(self):
        self.prepared = self.released = 0

    def prepare(self, on_status=None):
        self.prepared += 1

    def release(self):
        self.released += 1


def running_plugin(monkeypatch, cfg, adapters):
    def build(cfg, on_status=None):
        adapter = FakeQwen3() if cfg["asr_model"] == "qwen3-asr-q5" else SimpleNamespace(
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
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "qwen3-asr-q5", "device": "cpu"}, adapters)
    assert plugin._device == "gpu"
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "sensevoice-small", "device": "cpu"}, adapters)
    assert plugin.dispatch("asr", {"action": "config", "asr_model": "qwen3-asr-q5",
                                   "device": "cpu"})["device"] == "gpu"
    wait_loaded(plugin)
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "sensevoice-small", "device": "gpu"}, adapters)
    assert plugin.dispatch("asr", {"action": "config", "asr_model": "qwen3-asr-q5",
                                   "device": "cpu"})["status"] == "error"


def test_saved_qwen3_configs_keep_auto_then_apply_fixed_language(monkeypatch):
    saved = {"asr_model": "qwen3-asr-q5", "device": "gpu", "language": "zh-CN"}
    plugin, started = running_plugin(monkeypatch, saved.copy(), [])
    assert plugin.dispatch("asr", {"action": "config", **saved})["qwen3_language"] == "auto"
    card = {"instance_id": "card", "input_topic": "/mic"}
    assert plugin.dispatch("asr", {"action": "start", **card})["state"] == "running"
    assert plugin.dispatch("asr", {"action": "config", "qwen3_language": "ja"})["qwen3_language"] == "ja"
    assert plugin.dispatch("asr", {"action": "config", "qwen3_language": "auto"})["qwen3_language"] == "auto"
    assert plugin.dispatch("asr", {"action": "config", "qwen3_language": "xx"})["status"] == "error"
    assert started == ["auto", "ja", "auto"]
    plugin.dispatch("asr", {"action": "stop", **card})


def test_last_stop_releases_the_worker_and_start_brings_it_back(monkeypatch):
    adapters = []
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "qwen3-asr-q5", "device": "gpu"}, adapters)
    qwen = adapters[0]
    for key in ("a", "b"):
        assert plugin.dispatch("asr", {"action": "start", "instance_id": key,
                                       "input_topic": "/mic/" + key})["state"] == "running"
    plugin.dispatch("asr", {"action": "stop", "instance_id": "a"})
    assert qwen.released == 0
    plugin.dispatch("asr", {"action": "stop", "instance_id": "b"})
    assert qwen.released == 1
    prepared = qwen.prepared
    assert plugin.dispatch("asr", {"action": "start", "instance_id": "a",
                                   "input_topic": "/mic/a"})["state"] == "running"
    assert qwen.prepared == prepared + 1 and plugin._adapter is qwen
    plugin.dispatch("asr", {"action": "stop"})


def test_switching_away_and_failed_prepare(monkeypatch):
    adapters = []
    plugin, _ = running_plugin(monkeypatch, {"asr_model": "qwen3-asr-q5", "device": "gpu"}, adapters)
    plugin.dispatch("asr", {"action": "start", "instance_id": "card", "input_topic": "/mic"})
    plugin.dispatch("asr", {"action": "config", "asr_model": "sensevoice-small", "device": "cpu"})
    wait_loaded(plugin)
    assert adapters[0].released >= 1 and plugin._adapter is adapters[1] and not plugin._nodes

    adapters2 = []
    plugin2, _ = running_plugin(monkeypatch, {"asr_model": "qwen3-asr-q5", "device": "gpu"}, adapters2)
    adapters2[0].prepare = lambda on_status=None: (_ for _ in ()).throw(RuntimeError("no CUDA"))
    result = plugin2.dispatch("asr", {"action": "start", "instance_id": "card", "input_topic": "/mic"})
    assert result["state"] == "error" and "no CUDA" in result["message"] and not plugin2._nodes


def fake_worker(tmp_path, body):
    worker = tmp_path / "worker"
    worker.write_text("#!/usr/bin/env python3\nimport json,os,sys,time,pathlib\n" + body)
    worker.chmod(0o755)
    adapter = Qwen3ASRAdapter(str(tmp_path))
    adapter._worker = worker
    return adapter


def test_worker_protocol_env_flags_and_languages(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN3_LID8", "1")
    env_file = tmp_path / "env.json"
    adapter = fake_worker(
        tmp_path,
        f"pathlib.Path({str(env_file)!r}).write_text(json.dumps({{"
        "'cgraph':os.environ.get('GGML_CUDA_DISABLE_GRAPHS'),"
        "'fast_lid':os.environ.get('QWEN3_FAST_LID'),"
        "'lid8':os.environ.get('QWEN3_LID8'),"
        "'min_kv':os.environ.get('QWEN3_MIN_KV'),"
        "'lazy':os.environ.get('CUDA_MODULE_LOADING')}))\n"
        "print(json.dumps({'ready':True,'gpu':True,'load_s':0.5}),flush=True)\n"
        "for line in sys.stdin:\n"
        " lang=json.loads(line).get('language','')\n"
        " if lang=='th':\n"
        "  print(json.dumps({'text':'','raw_text':'language None','lang':''}),flush=True)\n"
        " elif lang=='fr':\n"
        "  print(json.dumps({'text':'bonjour','raw_text':'bonjour','lang':''}),flush=True)\n"
        " elif lang=='ko':\n"
        "  print(json.dumps({'text':'안녕하세요','lang':'Korean'}),flush=True)\n"
        " elif lang=='yue':\n"
        "  print(json.dumps({'text':'你好呀','lang':'Cantonese'}),flush=True)\n"
        " elif lang=='zh':\n"
        "  print(json.dumps({'text':'你好','lang':'zh-CN'}),flush=True)\n"
        " else:\n"
        "  print(json.dumps({'text':lang or 'auto','lang':lang or 'Chinese'}),flush=True)\n",
    )
    speech = wav_bytes(amplitude=4000)
    try:
        adapter.prepare()
        pid = adapter._process.pid
        env = json.loads(env_file.read_text())
        assert env == {"cgraph": "1", "fast_lid": "1", "lid8": "0", "min_kv": "512", "lazy": "LAZY"}
        assert adapter.transcribe_rich(speech) == ("auto", {"lang": "zh"})
        assert adapter.transcribe_rich(speech, "fr-FR") == ("bonjour", {"lang": "fr"})
        assert adapter.transcribe_rich(speech, "zh-CN") == ("你好", {"lang": "zh"})
        assert adapter.transcribe_rich(speech, "ko") == ("안녕하세요", {"lang": "ko"})
        assert adapter.transcribe_rich(speech, "yue") == ("你好呀", {"lang": "yue"})
        assert adapter.transcribe_rich(speech, "ar-SA") == ("ar", {"lang": "ar"})
        assert adapter.transcribe_rich(speech, "th") == ("", {})
        with pytest.raises(ValueError, match="Unsupported Qwen3-ASR language"):
            adapter.transcribe(speech, "xx")
        assert adapter._process.pid == pid
    finally:
        adapter.release()
    assert adapter._process is None


def test_silence_pregate_warms_once_then_short_circuits(tmp_path):
    calls_file = tmp_path / "calls.txt"
    adapter = fake_worker(
        tmp_path,
        "print(json.dumps({'ready':True,'gpu':True}),flush=True)\n"
        "for line in sys.stdin:\n"
        f" with open({str(calls_file)!r},'a') as f: f.write('1\\n')\n"
        " print(json.dumps({'text':'hallucinated','lang':'en'}),flush=True)\n",
    )
    silent = wav_bytes(amplitude=0)
    speech = wav_bytes(amplitude=4000)
    try:
        adapter.prepare()
        assert adapter.transcribe_rich(silent, "zh-CN") == ("", {})
        assert len(calls_file.read_text().splitlines()) == 1
        assert adapter.transcribe_rich(silent, "auto") == ("", {})
        assert len(calls_file.read_text().splitlines()) == 1
        assert adapter.transcribe_rich(speech, "auto") == ("hallucinated", {"lang": "en"})
        assert len(calls_file.read_text().splitlines()) == 2
    finally:
        adapter.release()


@pytest.mark.parametrize("text,end_pos,expected", [
    ("小范小范你好", 4, "valid"),
    ("嗯，小范小范你好", 5, "unknown"),
])
def test_qwen3_wake_direction_uses_existing_no_alignment_rules(
    tmp_path, monkeypatch, text, end_pos, expected
):
    adapter = Qwen3ASRAdapter(str(tmp_path))
    assert isinstance(adapter, asr.ASRAdapter)
    monkeypatch.setattr(adapter, "_transcribe", lambda *_: (text, "zh"))
    transcript, tags, alignment = adapter.transcribe_aligned(b"fixture", "auto")
    assert transcript == text and tags == {"lang": "zh"} and alignment is None
    char_ends = [i + 1 for i, char in enumerate(text) if char != "，"]
    fields = asr._wake_direction_fields(
        transcript, char_ends, end_pos, 4, 1700000000.0, 0,
        [(90, 1700000000000000, 1700000000500000)], True, alignment=alignment)
    assert fields["speaker_direction_state"] == expected


def test_release_interrupts_busy_worker_and_blocks_restart(tmp_path):
    marker = tmp_path / "received"
    adapter = fake_worker(
        tmp_path,
        "print(json.dumps({'ready':True,'gpu':True}),flush=True)\n"
        "for line in sys.stdin:\n"
        f" pathlib.Path({str(marker)!r}).write_text('received')\n"
        " time.sleep(30)\n",
    )
    speech = wav_bytes(amplitude=4000)
    errors = []

    def recognize():
        try:
            adapter.transcribe(speech)
        except RuntimeError as error:
            errors.append(error)

    adapter.prepare()
    first = threading.Thread(target=recognize)
    first.start()
    deadline = time.monotonic() + 2
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert marker.exists()
    t0 = time.monotonic()
    adapter.release()
    assert time.monotonic() - t0 < 5.0
    first.join(timeout=2)
    assert not first.is_alive() and errors and adapter._process is None
    with pytest.raises(RuntimeError, match="released"):
        adapter.transcribe(speech)


def test_worker_crash_restarts_cleanly_and_bad_wav_is_rejected(tmp_path):
    flag = tmp_path / "crashed_once"
    calls_file = tmp_path / "calls.txt"
    adapter = fake_worker(
        tmp_path,
        "print(json.dumps({'ready':True,'gpu':True}),flush=True)\n"
        "for line in sys.stdin:\n"
        f" with open({str(calls_file)!r},'a') as f: f.write('1\\n')\n"
        f" n=len(pathlib.Path({str(calls_file)!r}).read_text().splitlines())\n"
        f" p=pathlib.Path({str(flag)!r})\n"
        " if n==2 and not p.exists():\n"
        "  p.write_text('1'); sys.exit(7)\n"
        " print(json.dumps({'text':'recovered','lang':'en'}),flush=True)\n",
    )
    silent = wav_bytes(amplitude=0)
    speech = wav_bytes(amplitude=4000)
    try:
        adapter.prepare()
        first_pid = adapter._process.pid
        assert adapter.transcribe_rich(silent) == ("", {})
        assert len(calls_file.read_text().splitlines()) == 1
        with pytest.raises(RuntimeError, match="exited"):
            adapter.transcribe(speech)
        assert adapter._process is None
        # Crash resets _warmed, so the first silent clip warms the restarted worker.
        assert adapter.transcribe_rich(silent) == ("", {})
        assert adapter._process.pid != first_pid
        assert len(calls_file.read_text().splitlines()) == 3
        assert adapter.transcribe_rich(silent) == ("", {})
        assert len(calls_file.read_text().splitlines()) == 3
        assert adapter.transcribe_rich(speech) == ("recovered", {"lang": "en"})
        assert len(calls_file.read_text().splitlines()) == 4
        bad = io.BytesIO()
        with wave.open(bad, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes(b"\0\0" * 800)
        with pytest.raises(ValueError, match="16kHz"):
            adapter.transcribe(bad.getvalue())
    finally:
        adapter.release()


@pytest.mark.parametrize("jp,has_compat", [("511", True), ("61", False)])
def test_worker_env_exposes_private_cuda_runtime_for_jp5_and_jp6(
    tmp_path, monkeypatch, jp, has_compat
):
    import subprocess
    runtime = tmp_path / ("jp" + jp)
    worker = runtime / "bin" / "qwen3_asr_worker"
    worker.parent.mkdir(parents=True)
    cuda_root = runtime / "cuda-runtime" / "usr" / "local" / "cuda-11.8"
    compat_dir = cuda_root / "compat"
    target_lib = cuda_root / "targets" / "aarch64-linux" / "lib"
    target_lib.mkdir(parents=True)
    if has_compat:
        compat_dir.mkdir(parents=True)
        (compat_dir / "libcuda.so.1").write_bytes(b"stub")

    child_env_file = tmp_path / "child_env.json"
    worker.write_text(
        "#!/usr/bin/env python3\nimport json,os,pathlib\n"
        f"pathlib.Path({str(child_env_file)!r}).write_text(json.dumps("
        "{'ld_library_path':os.environ.get('LD_LIBRARY_PATH','')}))\n"
        "print(json.dumps({'ready':True,'gpu':True}),flush=True)\n"
    )
    worker.chmod(0o755)

    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    seen_env = {}
    real_popen = subprocess.Popen

    def capture_popen(cmd, **kwargs):
        seen_env.update(kwargs["env"])
        launch_env = dict(kwargs["env"])
        # Drop fake stub ELF before execing python3 so ld.so does not warn.
        launch_env.pop("LD_PRELOAD", None)
        kwargs["env"] = launch_env
        return real_popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", capture_popen)
    adapter = Qwen3ASRAdapter(str(tmp_path))
    adapter._worker = worker
    try:
        adapter.prepare()
    finally:
        adapter.release()

    ld_parts = seen_env["LD_LIBRARY_PATH"].split(":")
    if has_compat:
        assert ld_parts[:3] == [str(compat_dir), str(target_lib), "/existing/lib"]
        assert seen_env["LD_PRELOAD"].split()[0] == str(compat_dir / "libcuda.so.1")
    else:
        assert ld_parts[:2] == [str(target_lib), "/existing/lib"]
        assert str(compat_dir) not in ld_parts
        assert "LD_PRELOAD" not in seen_env
    child_ld = json.loads(child_env_file.read_text())["ld_library_path"].split(":")
    assert child_ld == ld_parts


def test_silence_gate_preserves_quiet_audible_speech_and_logs_drops(tmp_path, caplog):
    import logging
    calls_file = tmp_path / "calls.txt"
    adapter = fake_worker(
        tmp_path,
        "print(json.dumps({'ready':True,'gpu':True}),flush=True)\n"
        "for line in sys.stdin:\n"
        f" with open({str(calls_file)!r},'a') as f: f.write('1\\n')\n"
        " print(json.dumps({'text':'quiet speech ok','lang':'en'}),flush=True)\n",
    )
    warmup_zero = wav_bytes(amplitude=0)
    quiet_audible = wav_bytes(amplitude=167)  # peak ~0.0051, matches lang80 ordinary-0020
    digital_silence = wav_bytes(amplitude=10)  # peak ~0.0003, rms ~-70.3 dBFS
    try:
        adapter.prepare()
        assert adapter.transcribe_rich(warmup_zero, "zh-CN") == ("", {})
        assert len(calls_file.read_text().splitlines()) == 1
        assert adapter.transcribe_rich(quiet_audible, "auto") == (
            "quiet speech ok", {"lang": "en"},
        )
        assert len(calls_file.read_text().splitlines()) == 2
        with caplog.at_level(logging.INFO, logger="plugins.qwen3_asr"):
            assert adapter.transcribe_rich(digital_silence, "auto") == ("", {})
        assert len(calls_file.read_text().splitlines()) == 2
        assert "silence gate dropped" in caplog.text
        assert "rms=" in caplog.text and "peak=" in caplog.text
    finally:
        adapter.release()


def test_qwen3_language_schema_visibility_and_options():
    from plugins.whisper_turbo import LANGUAGE_OPTIONS as WHISPER_LANGUAGE_OPTIONS
    from plugins.qwen3_asr import LANGUAGE_OPTIONS as QWEN3_LANGUAGE_OPTIONS

    schema = next(
        tool["configSchema"]["properties"]
        for tool in asr.TOOLS
        if "configSchema" in tool
    )
    field = schema["qwen3_language"]
    assert field["default"] == "auto"
    assert field["scope"] == "shared"
    assert field["x-show-when"] == {"asr_model": "qwen3-asr-q5"}
    consts = [opt["const"] for opt in field["oneOf"]]
    assert consts == list(QWEN3_LANGUAGE_OPTIONS)
    assert len(consts) == 31
    for extra in ("ko", "yue", "ar", "vi", "pt", "it", "mk"):
        assert extra in consts
    assert schema["whisper_language"]["x-show-when"] == {"asr_model": "whisper-turbo-q5"}
    assert [opt["const"] for opt in schema["whisper_language"]["oneOf"]] == list(
        WHISPER_LANGUAGE_OPTIONS
    )


def test_language_fields_follow_asr_model_and_come_from_rows():
    props = next(tool["configSchema"]["properties"]
                 for tool in asr.TOOLS if "configSchema" in tool)
    keys = list(props)
    own = [row["language"]["field"] for row in asr.ASR_MODELS.values() if "language" in row]
    assert sorted(own) == ["qwen3_language", "whisper_language"]
    start = keys.index("asr_model") + 1
    assert keys[start:start + len(own)] == own


def test_release_launcher_keeps_unrestricted_lid(tmp_path, monkeypatch):
    """The shipped launcher defaults QWEN3_LID8 to 1 when it is unset."""
    monkeypatch.delenv("QWEN3_LID8", raising=False)
    bindir = tmp_path / "jp511" / "bin"
    bindir.mkdir(parents=True)
    seen = tmp_path / "lid8"
    native = bindir / "qwen3_asr_worker.native"
    native.write_text(
        "#!/bin/sh\n"
        f"printf '%s' \"$QWEN3_LID8\" > {seen}\n"
        "echo '{\"ready\": true, \"gpu\": true}'\n"
        "cat > /dev/null\n")
    launcher = bindir / "qwen3_asr_worker"
    # Same default as the c2d880ab release's jp511/jp61 launchers.
    launcher.write_text(
        "#!/bin/sh\n"
        'export QWEN3_LID8="${QWEN3_LID8:-1}"\n'
        'exec "$(dirname "$0")/qwen3_asr_worker.native" "$@"\n')
    native.chmod(0o755)
    launcher.chmod(0o755)
    adapter = Qwen3ASRAdapter(str(tmp_path))
    adapter._worker = launcher
    try:
        adapter.prepare()
        assert seen.read_text() == "0"
    finally:
        adapter.release()
