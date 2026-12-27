"""The interface every ASR backend implements; see plugins/asr.py."""
from __future__ import annotations

from abc import ABC, abstractmethod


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
        construction and need nothing here; persistent-worker adapters
        (plugins/asr_worker.py) download their release and (re)start their
        native worker process.
        """

    def release(self) -> None:
        """Give back what `prepare` acquired; the next `prepare` reacquires it.

        Called after the last instance stops and when the plugin drops this
        adapter for another model.
        """
