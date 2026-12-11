"""Persistent CUDA Whisper Q5 worker with built-in LID and language LoRA."""
from __future__ import annotations

import atexit
import ctypes.util
import io
import json
import logging
import os
from pathlib import Path
import select
import subprocess
import tempfile
import threading
import time
import wave

from plugins.asr_base import ASRAdapter
from utils.install_whisper_turbo import MODEL_FILE, ensure_release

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


class WhisperTurboAdapter(ASRAdapter):
    """One Q5 model with language LoRA in a native worker process.

    There is no token alignment, so `transcribe_aligned` keeps the base class's
    `None`: text wake-word gating still works, and direction matching follows
    the node's existing no-alignment rules rather than invented token times.
    """

    def __init__(self, model_dir, device="gpu", num_threads=2):
        if device != "gpu":
            raise ValueError("Whisper Turbo Q5 requires CUDA")
        self._root = Path(model_dir)
        self._model = self._root / MODEL_FILE
        self._jetpack = os.environ.get("WHISPER_TURBO_JP_VERSION", "")
        self._worker = None        # set by the first prepare(), once verified
        self._lock = threading.RLock()
        self._process = None
        self._stderr = None
        # Cleared by release() before it takes the lock, so a recognition queued
        # behind the one being interrupted cannot start the worker again.
        self._active = False

    def prepare(self, on_status=None):
        """Fetch the release once, then (re)start the worker."""
        with self._lock:
            if self._worker is None:
                self._worker = ensure_release(self._root, self._jetpack, on_status)
            self._active = True
            if self._process is None and on_status:
                on_status("Loading Whisper Turbo on GPU")
            self._start()

    def _start(self):
        if not self._active:
            raise RuntimeError("Whisper Turbo worker was released")
        if self._process is not None and self._process.poll() is None:
            return
        env = dict(os.environ)
        library_dir = self._worker.parent.parent / "lib"
        env["LD_LIBRARY_PATH"] = str(library_dir) + ":" + env.get("LD_LIBRARY_PATH", "")
        # Keep CUDA lookup private to this child, including the JP5 launcher.
        preload = env.get("LD_PRELOAD", "").split()
        cuda = ctypes.util.find_library("cuda")
        if cuda and cuda not in preload:
            preload.append(cuda)
        if preload:
            env["LD_PRELOAD"] = " ".join(preload)
        self._stderr = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                [str(self._worker), str(self._model)], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._stderr, text=True, bufsize=1, env=env)
            atexit.register(self.release)
            ready = self._read(60.0)
            if not ready.get("ready") or not ready.get("gpu"):
                raise RuntimeError("Whisper Turbo failed CUDA initialization")
            # A worker that finds no adapters still starts, and then quietly
            # transcribes ja/th/ru with the base model.
            expected = len(list((self._root / "lora").glob("*.wslr")))
            if ready.get("lora_adapters") != expected:
                raise RuntimeError(f"Whisper Turbo loaded {ready.get('lora_adapters')} "
                                   f"of {expected} language adapters")
        except Exception:
            self._close_worker()
            raise
        log.info("[asr] Whisper Turbo ready: load=%.2fs", ready.get("load_s", 0.0))

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            readable, _, _ = select.select([self._process.stdout], [], [], max(remaining, 0))
            if not readable:
                raise TimeoutError("Whisper Turbo worker response timeout")
            line = self._process.stdout.readline()
            if not line:
                self._stderr.seek(0, os.SEEK_END)
                self._stderr.seek(max(0, self._stderr.tell() - 2048))
                detail = self._stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError("Whisper Turbo worker exited: " + detail)
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                log.debug("[asr] ignored non-JSON Whisper worker output")
                continue
            if not isinstance(reply, dict):
                raise RuntimeError("Invalid Whisper Turbo worker response")
            return reply

    def _transcribe(self, wav_bytes, language="auto"):
        # The node passes the card's whisper_language; the generic warmup passes
        # a locale such as zh-CN, which means the same as zh here.
        language = language.split("-")[0].lower()
        if language not in LANGUAGE_OPTIONS:
            raise ValueError(f"Unsupported Whisper Turbo language: {language!r}")
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("ASR expects mono 16kHz PCM16 WAV audio")
            if not audio.getnframes():
                return "", ""
        with self._lock:
            self._start()
            handle, path = tempfile.mkstemp(prefix="whisper-turbo-", suffix=".wav")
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
                    raise RuntimeError("Whisper Turbo: " + str(reply["error"]))
            except Exception:
                # A timed-out response must never become the next utterance's
                # transcript; restart this worker rather than reuse its pipe.
                self._close_worker()
                raise
            finally:
                os.unlink(path)
        detected = str(reply.get("predicted_language") or "").strip().lower()
        if detected == "auto" or detected not in LANGUAGE_OPTIONS:
            detected = ""
        text = str(reply.get("raw_text") or "").strip()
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
        # A blocked recognition owns the request lock. Interrupt its child
        # first so stop cannot wait for the full recognition timeout.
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
