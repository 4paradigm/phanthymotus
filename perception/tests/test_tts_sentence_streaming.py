"""Matcha streams sentence by sentence instead of after the whole utterance.

`OfflineTts.generate` blocks until all of the text is synthesized, so the first
audio used to wait for the last sentence. Its callback fires per sentence; these
tests pin that the adapter hands each one over as it lands, stops generating
when the consumer goes away, and surfaces engine errors.
"""
from __future__ import annotations

import struct
import threading

import numpy as np
import pytest

from vision_stubs import _FakeExecutor  # noqa: F401  (stubs rclpy for the import)
import plugins.tts as tts  # noqa: E402


class _SentenceEngine:
    """sherpa-onnx OfflineTts stand-in: one callback per sentence, gated."""

    def __init__(self, sentences, gate=None, fail_after=None):
        self.sentences = sentences
        self.gate = gate              # sentence i waits for gate[i] before it is made
        self.fail_after = fail_after
        self.generated = 0

    def generate(self, text, sid=0, speed=1.0, callback=None):
        for i, samples in enumerate(self.sentences):
            if self.gate is not None:
                assert self.gate[i].wait(5), "sentence gate never opened"
            if self.fail_after is not None and i == self.fail_after:
                raise RuntimeError("engine failed")
            self.generated += 1
            if callback(np.asarray(samples, dtype=np.float32), (i + 1) / len(self.sentences)) == 0:
                break


def test_first_sentence_is_yielded_before_the_rest_is_synthesized():
    gate = [threading.Event() for _ in range(3)]
    engine = _SentenceEngine([[0.1] * 4, [0.2] * 4, [0.3] * 4], gate=gate)
    gate[0].set()
    stream = tts._generate_streaming(engine, "a，b，c。", 0, 1.0)
    first = next(stream)                    # would block until all 3 before the change
    assert first == tts._float_to_pcm16([0.1] * 4)
    assert engine.generated == 1
    gate[1].set()
    gate[2].set()
    assert list(stream) == [tts._float_to_pcm16([0.2] * 4), tts._float_to_pcm16([0.3] * 4)]


def test_closing_the_stream_stops_generation():
    gate = [threading.Event() for _ in range(4)]
    engine = _SentenceEngine([[0.0] * 2] * 4, gate=gate)
    gate[0].set()
    stream = tts._generate_streaming(engine, "x", 0, 1.0)
    next(stream)
    stream.close()                          # an interrupted utterance
    for event in gate:
        event.set()
    # The callback for sentence 2 sees the close and tells sherpa to stop.
    threading.Event().wait(0.2)
    assert engine.generated <= 2


def test_an_engine_error_reaches_the_consumer():
    engine = _SentenceEngine([[0.0] * 2] * 3, fail_after=1)
    stream = tts._generate_streaming(engine, "x", 0, 1.0)
    next(stream)
    with pytest.raises(RuntimeError, match="engine failed"):
        next(stream)


def test_pcm_conversion_matches_the_previous_per_sample_packing():
    samples = [-1.5, -1.0, -0.5, 0.0, 0.25, 0.999, 1.0, 2.0]
    old = struct.pack(f'<{len(samples)}h', *[int(max(-32768, min(32767, s * 32767))) for s in samples])
    assert tts._float_to_pcm16(samples) == old
