"""Persistent CUDA Qwen3-ASR 0.6B Q5_K_M worker with fast 8-language LID."""
from __future__ import annotations

import atexit
import io
import json
import logging
import math
import os
from pathlib import Path
import select
import subprocess
import tempfile
import threading
import time
import wave

import numpy as np

from plugins.asr_base import ASRAdapter
from utils.install_qwen3_asr import MODEL_FILE, ensure_release

log = logging.getLogger(__name__)
LANGUAGE_OPTIONS = {
    "auto": "自动识别",
    "zh": "中文",
    "en": "英语",
    "ja": "日语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "ru": "俄语",
    "th": "泰语",
}
_LANG_ALIASES = {
    "chinese": "zh", "english": "en", "japanese": "ja", "thai": "th",
    "russian": "ru", "french": "fr", "german": "de", "spanish": "es",
}
SILENCE_RMS_DBFS = -42.0
SILENCE_PEAK_NORM = 0.05


def _is_silent_pcm16(raw_frames: bytes) -> bool:
    """Reject near-silent segments before inference to avoid hallucinations."""
    samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    if not samples.size:
        return True
    peak = float(np.max(np.abs(samples)))
    if peak >= SILENCE_PEAK_NORM:
        return False
    rms = float(np.sqrt(np.mean(samples * samples)))
    return 20.0 * math.log10(max(rms, 1e-12)) < SILENCE_RMS_DBFS


class Qwen3ASRAdapter(ASRAdapter):
    """One Qwen3-ASR 0.6B Q5_K_M model in a persistent transcribe.cpp CUDA worker.

    Runs with GGML_CUDA_DISABLE_GRAPHS=1 to keep unified-memory usage bounded
    under multi-instance Orin concurrency. Does not provide token timestamps, so
    `transcribe_aligned` keeps the base class's `None` and wake direction uses
    the node's existing no-alignment rules.
    """

    def __init__(self, model_dir, device="gpu", num_threads=2):
        if device != "gpu":
            raise ValueError("Qwen3-ASR Q5 requires CUDA")
        self._root = Path(model_dir)
        self._model = self._root / MODEL_FILE
        self._jetpack = os.environ.get("QWEN3_ASR_JP_VERSION", "")
        self._num_threads = max(1, int(num_threads))
        self._worker = None        # set by the first prepare(), once verified
        self._lock = threading.RLock()
        self._process = None
        self._stderr = None
        self._active = False
        self._warmed = False

    def prepare(self, on_status=None):
        """Fetch the release once, then (re)start the worker."""
        with self._lock:
            if self._worker is None:
                self._worker = ensure_release(self._root, self._jetpack, on_status)
            self._active = True
            if self._process is None and on_status:
                on_status("Loading Qwen3-ASR on GPU")
            self._start()

    def _worker_env(self):
        env = dict(os.environ)
        runtime = self._worker.parent.parent
        cuda_root = runtime / "cuda-runtime" / "usr" / "local" / "cuda-11.8"
        compat_dir = cuda_root / "compat"
        target_lib = cuda_root / "targets" / "aarch64-linux" / "lib"
        extra_libs = [str(p) for p in (compat_dir, target_lib) if p.is_dir()]
        if extra_libs:
            existing = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
            merged = extra_libs + [p for p in existing if p not in extra_libs]
            env["LD_LIBRARY_PATH"] = ":".join(merged)
        compat_driver = compat_dir / "libcuda.so.1"
        if compat_driver.is_file():
            # JP5 needs the private CUDA 11.8 compat driver for lazy module loading;
            # JP6 omits compat/ so the host CUDA 12.6 driver stays on the default path.
            preload = [p for p in env.get("LD_PRELOAD", "").split() if p]
            driver = str(compat_driver)
            if driver not in preload:
                preload.insert(0, driver)
            env["LD_PRELOAD"] = " ".join(preload)
        env["CUDA_MODULE_LOADING"] = "LAZY"
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        env["QWEN3_FAST_LID"] = "1"
        env["QWEN3_LID8"] = "1"
        env["QWEN3_MIN_KV"] = "512"
        return env

    def _start(self):
        if not self._active:
            raise RuntimeError("Qwen3-ASR worker was released")
        if self._process is not None and self._process.poll() is None:
            return
        if self._process is not None:
            self._close_worker()
        env = self._worker_env()
        self._stderr = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                [str(self._worker), str(self._model),
                 "--n-ctx", "2048", "--threads", str(self._num_threads)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._stderr, text=True, bufsize=1, env=env,
            )
            atexit.register(self.release)
            ready = self._read(60.0)
            if not ready.get("ready") or not ready.get("gpu"):
                raise RuntimeError("Qwen3-ASR failed CUDA initialization")
            self._warmed = False
        except Exception:
            self._close_worker()
            raise
        log.info("[asr] Qwen3-ASR ready: load=%.2fs", ready.get("load_s", 0.0))

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            readable, _, _ = select.select([self._process.stdout], [], [], max(remaining, 0))
            if not readable:
                raise TimeoutError("Qwen3-ASR worker response timeout")
            line = self._process.stdout.readline()
            if not line:
                self._stderr.seek(0, os.SEEK_END)
                self._stderr.seek(max(0, self._stderr.tell() - 2048))
                detail = self._stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError("Qwen3-ASR worker exited: " + detail)
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                log.debug("[asr] ignored non-JSON Qwen3-ASR worker output")
                continue
            if not isinstance(reply, dict):
                raise RuntimeError("Invalid Qwen3-ASR worker response")
            return reply

    def _transcribe(self, wav_bytes, language="auto"):
        language = language.split("-")[0].lower()
        if language not in LANGUAGE_OPTIONS:
            raise ValueError(f"Unsupported Qwen3-ASR language: {language!r}")
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("ASR expects mono 16kHz PCM16 WAV audio")
            nframes = audio.getnframes()
            if not nframes:
                return "", ""
            silent = _is_silent_pcm16(audio.readframes(nframes))
        with self._lock:
            self._start()
            if silent and self._warmed:
                return "", ""
            handle, path = tempfile.mkstemp(prefix="qwen3-asr-", suffix=".wav")
            try:
                with os.fdopen(handle, "wb") as out:
                    out.write(wav_bytes)
                request = {"audio": path}
                if language != "auto":
                    request["language"] = language
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                reply = self._read(130.0)
                if reply.get("error"):
                    raise RuntimeError("Qwen3-ASR: " + str(reply["error"]))
                self._warmed = True
            except Exception:
                self._close_worker()
                raise
            finally:
                os.unlink(path)
        if silent:
            return "", ""
        text_val = reply["text"] if "text" in reply else reply.get("raw_text")
        text = str(text_val or "").strip()
        if not text:
            return "", ""
        raw_lang = str(reply.get("lang") or "").strip().lower()
        detected = _LANG_ALIASES.get(raw_lang, raw_lang)
        if detected == "auto" or detected not in LANGUAGE_OPTIONS:
            detected = language if language != "auto" else ""
        return text, detected

    def transcribe(self, wav_bytes, language="auto"):
        return self._transcribe(wav_bytes, language)[0]

    def transcribe_rich(self, wav_bytes, language="auto", include_emotion=False):
        text, detected = self._transcribe(wav_bytes, language)
        return text, ({"lang": detected} if detected else {})

    def release(self):
        self._active = False
        self._close_worker()

    def _close_worker(self):
        if not self._lock.acquire(blocking=False):
            process = self._process
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
            self._lock.acquire()
        try:
            process, self._process = self._process, None
            self._warmed = False
            atexit.unregister(self.release)
            if process is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                process.stdout.close()
            if self._stderr is not None:
                self._stderr.close()
                self._stderr = None
        finally:
            self._lock.release()
