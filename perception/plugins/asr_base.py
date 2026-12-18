"""The interface every ASR backend implements; see plugins/asr.py."""
from __future__ import annotations

from abc import ABC, abstractmethod
import atexit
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

log = logging.getLogger(__name__)

MULTILINGUAL_LANGUAGE_OPTIONS = {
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


class ASRAdapter(ABC):
    @abstractmethod
    def transcribe(self, wav_bytes: bytes, language: str) -> str: ...

    def transcribe_aligned(self, wav_bytes: bytes, language: str,
                           include_emotion: bool = False) -> tuple[str, dict, dict | None]:
        text, tags = self.transcribe_rich(wav_bytes, language, include_emotion)
        return text, tags, None

    def transcribe_rich(self, wav_bytes: bytes, language: str,
                        include_emotion: bool = False) -> tuple[str, dict]:
        """转写，外加这个模型顺带算出的非文字信息（情绪 / 音频事件 / 语种）。

        返回 `(text, extras)`，`extras` 直接合进发布的 payload。默认是空 dict：
        SenseVoice 提供情绪与音频事件，Whisper 提供语种；不支持的 key 不出现，
        而不是出现一个空值让 LLM 以为「这句话判断过、没有情绪」。

        为什么是返回值，而不是适配器上记一个 `self._last_emotion`：
        `ASRPlugin._adapter` 是 **plugin 级的单个实例**，被所有 _ASRNode 共用
        （见 `_apply_shared`），而每个 node 有自己的 worker 线程。挂在实例上的
        状态在两个输入 topic 同时转写时会互相串，而串出来的结果是「情绪对了但
        配到了另一句话上」—— 不会报错，也不会有任何日志。
        """
        return self.transcribe(wav_bytes, language), {}

    def prepare(self, on_status=None) -> None:
        """Acquire what `transcribe` needs beyond the constructor.

        Called once while the model loads and again on every `start`, so it must
        be cheap when there is nothing to do. Most adapters hold everything from
        construction and need nothing here; persistent-worker adapters download
        their release and (re)start their native worker process.
        """

    def release(self) -> None:
        """Give back what `prepare` acquired; the next `prepare` reacquires it.

        Called after the last instance stops and when the plugin drops this
        adapter for another model.
        """


class PersistentWorkerAdapter(ASRAdapter):
    """Shared supervisor for GPU ASR backends backed by a persistent native worker."""

    BACKEND_NAME = ""
    DEVICE_LABEL = ""
    MODEL_FILE = ""
    JP_ENV_VAR = ""
    TEMP_PREFIX = "asr-worker-"
    LANGUAGE_OPTIONS = MULTILINGUAL_LANGUAGE_OPTIONS
    LOAD_TIMEOUT_S = 60.0
    CALL_TIMEOUT_S = 130.0

    def __init__(self, model_dir, device="gpu", num_threads=2):
        if device != "gpu":
            raise ValueError(f"{self.DEVICE_LABEL} requires CUDA")
        self._root = Path(model_dir)
        self._model = self._root / self.MODEL_FILE
        self._jetpack = os.environ.get(self.JP_ENV_VAR, "")
        self._num_threads = max(1, int(num_threads))
        self._worker = None        # set by the first prepare(), once verified
        self._lock = threading.RLock()
        self._process = None
        self._stderr = None
        # Cleared by release() before it takes the lock, so a recognition queued
        # behind the one being interrupted cannot start the worker again.
        self._active = False

    @abstractmethod
    def _ensure_worker(self, on_status=None) -> Path: ...

    def _worker_args(self) -> list[str]:
        return [str(self._worker), str(self._model)]

    def _worker_env(self) -> dict[str, str]:
        return dict(os.environ)

    def _on_ready(self, ready: dict) -> None:
        pass

    def _on_close(self) -> None:
        pass

    @abstractmethod
    def _parse_reply(self, reply: dict, language: str) -> tuple[str, str]: ...

    def prepare(self, on_status=None):
        """Fetch the release once, then (re)start the worker."""
        with self._lock:
            if self._worker is None:
                self._worker = self._ensure_worker(on_status)
            self._active = True
            if self._process is None and on_status:
                on_status(f"Loading {self.BACKEND_NAME} on GPU")
            self._start()

    def _start(self):
        if not self._active:
            raise RuntimeError(f"{self.BACKEND_NAME} worker was released")
        if self._process is not None and self._process.poll() is None:
            return
        if self._process is not None:
            self._close_worker()
        env = self._worker_env()
        self._stderr = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                self._worker_args(), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._stderr,
                text=True, bufsize=1, env=env,
            )
            atexit.register(self.release)
            ready = self._read(self.LOAD_TIMEOUT_S)
            if not ready.get("ready") or not ready.get("gpu"):
                raise RuntimeError(f"{self.BACKEND_NAME} failed CUDA initialization")
            self._on_ready(ready)
        except Exception:
            self._close_worker()
            raise
        log.info("[asr] %s ready: load=%.2fs", self.BACKEND_NAME, ready.get("load_s", 0.0))

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            readable, _, _ = select.select([self._process.stdout], [], [], max(remaining, 0))
            if not readable:
                raise TimeoutError(f"{self.BACKEND_NAME} worker response timeout")
            line = self._process.stdout.readline()
            if not line:
                self._stderr.seek(0, os.SEEK_END)
                self._stderr.seek(max(0, self._stderr.tell() - 2048))
                detail = self._stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"{self.BACKEND_NAME} worker exited: " + detail)
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                log.debug("[asr] ignored non-JSON %s worker output", self.BACKEND_NAME)
                continue
            if not isinstance(reply, dict):
                raise RuntimeError(f"Invalid {self.BACKEND_NAME} worker response")
            return reply

    def _normalize_language(self, language):
        code = language.split("-")[0].lower()
        if code not in self.LANGUAGE_OPTIONS:
            raise ValueError(f"Unsupported {self.BACKEND_NAME} language: {code!r}")
        return code

    @staticmethod
    def _validate_wav(wav_bytes, read_frames=False):
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("ASR expects mono 16kHz PCM16 WAV audio")
            nframes = audio.getnframes()
            if not nframes:
                return 0, b""
            return nframes, (audio.readframes(nframes) if read_frames else b"")

    def _send_wav(self, wav_bytes, language):
        with self._lock:
            self._start()
            handle, path = tempfile.mkstemp(prefix=self.TEMP_PREFIX, suffix=".wav")
            try:
                with os.fdopen(handle, "wb") as out:
                    out.write(wav_bytes)
                request = {"audio": path}
                if language != "auto":
                    request["language"] = language
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                reply = self._read(self.CALL_TIMEOUT_S)
                if reply.get("error"):
                    raise RuntimeError(f"{self.BACKEND_NAME}: " + str(reply["error"]))
                return reply
            except Exception:
                # A timed-out response must never become the next utterance's
                # transcript; restart this worker rather than reuse its pipe.
                self._close_worker()
                raise
            finally:
                os.unlink(path)

    def _transcribe(self, wav_bytes, language="auto"):
        language = self._normalize_language(language)
        nframes, _ = self._validate_wav(wav_bytes)
        if not nframes:
            return "", ""
        reply = self._send_wav(wav_bytes, language)
        return self._parse_reply(reply, language)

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
            self._on_close()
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
