"""Persistent CUDA Whisper Q5 worker with built-in LID and language LoRA."""
from __future__ import annotations

import ctypes.util
import os

from plugins.asr_worker import PersistentWorkerAdapter
from utils.install_whisper_turbo import MODEL_FILE, ensure_release

# The languages this release has a LoRA adapter or verified base decoding for.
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


class WhisperTurboAdapter(PersistentWorkerAdapter):
    """One Q5 model with language LoRA in a native worker process.

    There is no token alignment, so `transcribe_aligned` keeps the base class's
    `None`: text wake-word gating still works, and direction matching follows
    the node's existing no-alignment rules rather than invented token times.
    """

    BACKEND_NAME = "Whisper Turbo"
    DEVICE_LABEL = "Whisper Turbo Q5"
    MODEL_FILE = MODEL_FILE
    JP_ENV_VAR = "WHISPER_TURBO_JP_VERSION"
    TEMP_PREFIX = "whisper-turbo-"
    LANGUAGE_OPTIONS = LANGUAGE_OPTIONS

    def _ensure_worker(self, on_status=None):
        return ensure_release(self._root, self._jetpack, on_status)

    def _worker_env(self):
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
        return env

    def _on_ready(self, ready):
        # A worker that finds no adapters still starts, and then quietly
        # transcribes ja/th/ru with the base model.
        expected = len(list((self._root / "lora").glob("*.wslr")))
        if ready.get("lora_adapters") != expected:
            raise RuntimeError(
                f"Whisper Turbo loaded {ready.get('lora_adapters')} "
                f"of {expected} language adapters"
            )

    def _parse_reply(self, reply, language):
        detected = str(reply.get("predicted_language") or "").strip().lower()
        if detected == "auto" or detected not in LANGUAGE_OPTIONS:
            detected = ""
        text = str(reply.get("raw_text") or "").strip()
        return text, detected
