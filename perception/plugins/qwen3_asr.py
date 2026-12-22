"""Persistent CUDA Qwen3-ASR 0.6B Q5_K_M worker (30 native languages)."""
from __future__ import annotations

import logging
import math
import os

import numpy as np

from plugins.asr_worker import PersistentWorkerAdapter
from utils.install_qwen3_asr import MODEL_FILE, ensure_release

log = logging.getLogger(__name__)
# All 30 native Qwen3-ASR BCP-47 languages embedded in the pinned GGUF
# (`general.languages`) and `k_qwen3_asr_language_names[]` in transcribe.cpp.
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
    "yue": "粤语",
    "ko": "韩语",
    "ar": "阿拉伯语",
    "vi": "越南语",
    "id": "印尼语",
    "it": "意大利语",
    "pt": "葡萄牙语",
    "tr": "土耳其语",
    "hi": "印地语",
    "ms": "马来语",
    "nl": "荷兰语",
    "sv": "瑞典语",
    "da": "丹麦语",
    "fi": "芬兰语",
    "pl": "波兰语",
    "cs": "捷克语",
    "fil": "菲律宾语",
    "fa": "波斯语",
    "el": "希腊语",
    "ro": "罗马尼亚语",
    "hu": "匈牙利语",
    "mk": "马其顿语",
}
_LANG_ALIASES = {
    "chinese": "zh", "english": "en", "cantonese": "yue", "arabic": "ar",
    "german": "de", "french": "fr", "spanish": "es", "portuguese": "pt",
    "indonesian": "id", "italian": "it", "korean": "ko", "russian": "ru",
    "thai": "th", "vietnamese": "vi", "japanese": "ja", "turkish": "tr",
    "hindi": "hi", "malay": "ms", "dutch": "nl", "swedish": "sv",
    "danish": "da", "finnish": "fi", "polish": "pl", "czech": "cs",
    "filipino": "fil", "persian": "fa", "greek": "el", "romanian": "ro",
    "hungarian": "hu", "macedonian": "mk",
}
# Digital-silence floor (below quietest real speech in lang80: -62.9 dBFS, peak 0.0051).
# Prevents fixed-language ja/fr/de/ru hallucinations on all-zero / muted-mic buffers.
SILENCE_RMS_DBFS = -70.0
SILENCE_PEAK_NORM = 0.001


def _audio_levels(raw_frames: bytes) -> tuple[float, float]:
    samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    if not samples.size:
        return -240.0, 0.0
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    return 20.0 * math.log10(max(rms, 1e-12)), peak


def _is_digital_silence(rms_dbfs: float, peak: float) -> bool:
    return peak < SILENCE_PEAK_NORM and rms_dbfs < SILENCE_RMS_DBFS


class Qwen3ASRAdapter(PersistentWorkerAdapter):
    """One Qwen3-ASR 0.6B Q5_K_M model in a persistent transcribe.cpp CUDA worker.

    Runs with GGML_CUDA_DISABLE_GRAPHS=1 to keep unified-memory usage bounded
    under multi-instance Orin concurrency. Does not provide token timestamps, so
    `transcribe_aligned` keeps the base class's `None` and wake direction uses
    the node's existing no-alignment rules.
    """

    BACKEND_NAME = "Qwen3-ASR"
    DEVICE_LABEL = "Qwen3-ASR Q5"
    MODEL_FILE = MODEL_FILE
    JP_ENV_VAR = "QWEN3_ASR_JP_VERSION"
    TEMP_PREFIX = "qwen3-asr-"
    LANGUAGE_OPTIONS = LANGUAGE_OPTIONS

    def __init__(self, model_dir, device="gpu", num_threads=2):
        super().__init__(model_dir, device, num_threads)
        self._warmed = False

    def _ensure_worker(self, on_status=None):
        return ensure_release(self._root, self._jetpack, on_status)

    def _worker_args(self):
        return [
            str(self._worker), str(self._model),
            "--n-ctx", "2048", "--threads", str(self._num_threads),
        ]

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
        # Explicit "0", not unset: the release's jp*/bin/qwen3_asr_worker
        # launcher does `QWEN3_LID8="${QWEN3_LID8:-1}"`, so an unset variable
        # comes back as 1 and auto LID silently stays on the 8-language set
        # (measured on Orin 5: ko tagged ru/th, yue tagged zh).
        env["QWEN3_LID8"] = "0"
        env["QWEN3_MIN_KV"] = "512"
        return env

    def _on_ready(self, ready):
        self._warmed = False

    def _on_close(self):
        self._warmed = False

    def _transcribe(self, wav_bytes, language="auto"):
        language = self._normalize_language(language)
        nframes, raw = self._validate_wav(wav_bytes, read_frames=True)
        if not nframes:
            return "", ""
        rms_dbfs, peak = _audio_levels(raw)
        silent = _is_digital_silence(rms_dbfs, peak)
        with self._lock:
            self._start()
            if silent and self._warmed:
                log.info(
                    "[asr] Qwen3-ASR silence gate dropped utterance: rms=%.1f dBFS, peak=%.4f",
                    rms_dbfs, peak,
                )
                return "", ""
            reply = self._send_wav(wav_bytes, language)
            self._warmed = True
        if silent:
            log.info(
                "[asr] Qwen3-ASR silence gate dropped warmup/silent utterance: rms=%.1f dBFS, peak=%.4f",
                rms_dbfs, peak,
            )
            return "", ""
        return self._parse_reply(reply, language)

    def _parse_reply(self, reply, language):
        text_val = reply["text"] if "text" in reply else reply.get("raw_text")
        text = str(text_val or "").strip()
        if not text:
            return "", ""
        raw_lang = str(reply.get("lang") or "").strip().lower()
        base_lang = raw_lang.split("-", 1)[0]
        detected = _LANG_ALIASES.get(raw_lang) or _LANG_ALIASES.get(base_lang, base_lang)
        if detected == "auto" or detected not in LANGUAGE_OPTIONS:
            detected = language if language != "auto" else ""
        return text, detected
