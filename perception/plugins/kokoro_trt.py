"""Kokoro-82M on TensorRT: the `phanthyvoice-multi` and `phanthyvoice-zh-en` engines.

Both are fine-tunes of Kokoro-82M v1.0 exported as the same three FP32 stages —
encoder, acoustic network, vocoder — and differ only in data: which plans, which
voicepacks, which languages. So one runtime and one adapter serve both, and an
engine is a row in utils.model_downloader.KOKORO_TRT_ARCHIVES.

One difference is structural. The phanthyvoice-zh-en JetPack 5 vocoder was
exported without Kokoro's harmonic source, so it takes the source phase and noise
as two extra inputs; `harmonic_excitation` computes them on the host from the
acoustic stage's F0. The runtime recognises that from the plan's input names.

The plans run on the GPU only — there is no CPU fallback — and each JetPack line
has its own archive, because a plan is built for one TensorRT version. DRIVE OS 7
is the exception: its TensorRT cannot build the plans, so its archive is the ONNX
source release and KokoroORT runs the same three stages on ONNX Runtime's CUDA
provider. The adapter picks whichever the release holds.
"""

import html
import json
import logging
import re
import threading
from pathlib import Path
from time import monotonic

import numpy as np

from plugins.tts import PCM_FRAME_S, TTSAdapter
from utils.resample import downsample_24k_to_16k

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
HOP = 300                 # vocoder samples per F0 frame at 24 kHz
HARMONICS = 9             # fundamental plus eight overtones, as Kokoro's SineGen
EXCITATION_INPUTS = ("source_phase", "excitation_noise")
# Every inference returns its audio padded with silence at both ends. Chunks are
# separate inferences, so joining them as they come stacked ~1 s of silence at
# every join (measured on Orin 6: 962-990 ms), heard as the speech stalling. Each
# chunk keeps a short lead-in and, after its last phoneme, the pause its closing
# punctuation calls for.
SILENCE = 0.01                                   # |sample| below this is silence
LEAD_IN_S = 0.02
PAUSE_S = {
    ".": 0.25, "!": 0.25, "?": 0.25, "…": 0.25,
    "。": 0.25, "！": 0.25, "？": 0.25,
    ",": 0.12, ":": 0.12, ";": 0.12,
    "，": 0.12, "：": 0.12, "；": 0.12, "、": 0.12,
}
LOG_SAMPLE = 8                                   # unknown symbols shown in a warning
WORD_PAUSE_S = 0.03                              # a chunk split between words
FADE_S = 0.003                                   # short edge taper to avoid boundary clicks
# Chunks play back to back, so each must be synthesized before the audio already
# handed over runs out. A short first clause followed by a long sentence did not
# make it (Orin 6: 0.69 s late, beyond the node's 0.5 s prebuffer). A chunk is cut
# down, at a word boundary, to what the measured per-phoneme synthesis time fits
# into that much of the remaining audio.
BUDGET_SHARE = 0.7
MIN_CHUNK_PHONEMES = 24
# Downstream queue backpressure threshold: when `yield` blocks longer than this,
# tts.py's frame_queue (200 frames = 20 s) is full and pacing in real time, so
# abundant audio is already buffered ahead of playback.
BACKPRESSURE_S = 0.05
# Ignore tiny chunks when updating the per-phoneme synthesis EMA so fixed
# TRT/ORT/IPC launch overhead never poisons `_phoneme_s`.
MIN_EMA_PHONEMES = 32


def trim_silence(audio, phones):
    """Bound a chunk's leading silence and set its trailing pause by punctuation."""
    loud = np.flatnonzero(np.abs(audio) > SILENCE)
    if loud.size == 0:
        return audio[:0]
    closing = phones.rstrip(" \t\r\n\"'”’)]}」』）》")
    pause = PAUSE_S.get(closing[-1:], WORD_PAUSE_S)
    start = max(0, loud[0] - int(LEAD_IN_S * SAMPLE_RATE))
    end = min(audio.size, loud[-1] + 1 + int(pause * SAMPLE_RATE))
    out = np.array(audio[start:end], copy=True)
    fade = min(int(FADE_S * SAMPLE_RATE), out.size // 2)
    if fade > 0 and out.dtype.kind == "f":
        ramp = np.linspace(0.0, 1.0, fade, endpoint=True, dtype=out.dtype)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def harmonic_excitation(f0, seed=42):
    """Source phase and noise for a vocoder exported without its harmonic source.

    Same construction as the native model: per-frame phase increments of each
    harmonic, accumulated, then linearly interpolated to sample rate. The noise
    is seeded, so one text always renders to the same audio.
    """
    f0 = np.asarray(f0, dtype=np.float32).reshape(1, -1)
    rng = np.random.default_rng(seed)
    rng.random((1, HARMONICS), dtype=np.float32)    # initial phase: keeps the noise stream native
    harmonics = np.arange(1, HARMONICS + 1, dtype=np.float32)
    increments = np.remainder(f0[:, :, None] * harmonics / SAMPLE_RATE, 1.0).astype(np.float32)
    phase = np.cumsum(increments, axis=1, dtype=np.float32) * np.float32(2 * np.pi * HOP)
    frames = f0.shape[1]
    at = np.maximum((np.arange(frames * HOP, dtype=np.float64) + 0.5) / HOP - 0.5, 0.0)
    left = np.floor(at).astype(np.int64)
    right = np.minimum(left + 1, frames - 1)
    fraction = (at - left).astype(np.float32)[None, :, None]
    source = phase[:, left, :] * (1 - fraction) + phase[:, right, :] * fraction
    noise = rng.standard_normal(source.shape, dtype=np.float32)
    return source.astype(np.float32), noise


# LLM replies arrive with escapes left in: a literal backslash-n where a line
# break was meant, `&amp;` for `&`. Read as written they come out as "N" or
# "amp". Only these forms are touched, and never inside a path or code span:
# `C:\new\test.txt` and `print("a\nb")` stay as they are, `\\n` is a backslash
# and an n, and a bare `&` (R&D, AT&T) is not an entity.
_ESCAPE = re.compile(r"(?<!\\)\\(?:r\\n|[nrt])")
_ENTITY = re.compile(r"&(?:#\d{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")


def unescape_text(text, protected=()):
    """Literal \\n/\\r/\\t and HTML entities to what they stand for, outside `protected`."""
    def plain(segment):
        segment = _ESCAPE.sub(lambda m: " " if m.group() == "\\t" else "\n", segment)
        return _ENTITY.sub(lambda m: html.unescape(m.group()).replace("\xa0", " "), segment)

    out, last = [], 0
    for start, end in sorted(protected):
        if end <= last:
            continue
        start = max(start, last)
        out += [plain(text[last:start]), text[start:end]]
        last = end
    out.append(plain(text[last:]))
    return "".join(out)


def _load_style(path) -> np.ndarray:
    style = np.load(path, allow_pickle=False)
    if style.dtype != np.float32 or style.shape != (1, 256) or not np.isfinite(style).all():
        raise ValueError(f"{path}: a voicepack must be a finite float32 [1,256] style vector")
    return style


class SequenceTooLong(ValueError):
    """Predicted audio exceeds the decoder profile; the caller re-splits the text."""


class KokoroTRT:
    def __init__(self, encoder_plan, acoustic_plan, *, vocoder_plan, device_id=0):
        import tensorrt as trt
        from utils.tensorrt_runtime import (
            CudaRuntime,
            shared_trt_logger,
            trt_dtype_to_numpy,
            trt_init_lock,
        )

        self._lock = threading.RLock()
        self._trt, self._numpy_dtype = trt, trt_dtype_to_numpy
        self._buffers, self._engines, self._contexts = {}, [], []
        paths = (encoder_plan, acoustic_plan, vocoder_plan)
        self._profiles = [None] * len(paths)
        self._logger = shared_trt_logger(trt)
        self._cuda = CudaRuntime(device_id)
        try:
            self._dynamic_activation = hasattr(trt, 'ExecutionContextAllocationStrategy')
            with trt_init_lock():
                if not self._dynamic_activation:
                    trt.init_libnvinfer_plugins(self._logger, '')
                self._runtime = trt.Runtime(self._logger)
                for path in paths:
                    engine = self._runtime.deserialize_cuda_engine(Path(path).read_bytes())
                    if engine is None:
                        raise RuntimeError(f"Cannot deserialize TensorRT plan: {path}")
                    self._engines.append(engine)
                    context = (engine.create_execution_context(
                        strategy=trt.ExecutionContextAllocationStrategy.USER_MANAGED)
                        if self._dynamic_activation else engine.create_execution_context_without_device_memory())
                    if context is None:
                        raise RuntimeError(f"Cannot create TensorRT context: {path}")
                    self._contexts.append(context)
            # TRT8 uses one shared engine-sized arena. TRT10 sizes it on demand.
            self._activation_bytes = 0
            if not self._dynamic_activation:
                self._activation_bytes = max(engine.device_memory_size for engine in self._engines)
                if self._activation_bytes:
                    pointer = self._buffer('activation', self._activation_bytes)
                    for context in self._contexts:
                        context.device_memory = pointer
            vocoder = {'features', 'f0', 'style'}
            contracts = [({'tokens', 'style', 'speed'}, {'d', 't_en', 'duration'}),
                         ({'d', 't_en', 'indices', 'style'}, {'features', 'f0'}),
                         (vocoder, {'audio'})]
            for stage, (engine, (inputs, outputs)) in enumerate(zip(self._engines, contracts)):
                names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
                actual = {n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT}
                if stage == 2 and actual == vocoder | set(EXCITATION_INPUTS):
                    inputs = actual            # harmonic source supplied by the host
                if actual != inputs or names - actual != outputs:
                    raise ValueError(f"Unexpected TensorRT I/O: {actual}, {names - actual}")
                if any(engine.get_tensor_location(n) != trt.TensorLocation.DEVICE for n in names):
                    raise ValueError("Kokoro plans must expose device I/O")
            self.host_excitation = EXCITATION_INPUTS[0] in actual   # `actual` is the vocoder's
            for name in ('d', 't_en', 'style'):
                if self._dtype(0, name) != self._dtype(1, name):
                    raise ValueError(f"A/B dtype mismatch for shared GPU tensor {name}")
            for name in ('features', 'f0', 'style'):
                if self._dtype(1, name) != self._dtype(2, name):
                    raise ValueError(f"Acoustic/vocoder dtype mismatch for {name}")
            limits = []
            duration_inputs = [(self._engines[1], 'indices', 1),
                               (self._engines[2], 'f0', 2)]
            for engine, name, ratio in duration_inputs:
                limits.append(max(engine.get_tensor_profile_shape(name, i)[2][-1]
                                  for i in range(engine.num_optimization_profiles)) // ratio)
            self.max_duration = min(limits)
        except BaseException:
            self.close()
            raise

    def _dtype(self, stage, name):
        return self._numpy_dtype(self._trt, self._engines[stage].get_tensor_dtype(name))

    def _shapes(self, stage, shapes):
        engine, context = self._engines[stage], self._contexts[stage]
        for profile in range(engine.num_optimization_profiles):
            covered = True
            for name, shape in shapes.items():
                declared = tuple(engine.get_tensor_shape(name))
                if all(d >= 0 for d in declared):
                    covered &= tuple(shape) == declared
                else:
                    low, _, high = engine.get_tensor_profile_shape(name, profile)
                    covered &= len(shape) == len(low) and all(a <= d <= b for d, a, b in zip(shape, low, high))
            if covered:
                break
        else:
            raise ValueError(f"Stage {stage} input shapes outside engine profiles: {shapes}")
        if self._profiles[stage] != profile:
            if not context.set_optimization_profile_async(profile, self._cuda.stream_handle):
                raise RuntimeError(f"Cannot select stage {stage} profile {profile}")
            self._profiles[stage] = profile
        for name, shape in shapes.items():
            if not context.set_input_shape(name, tuple(shape)):
                raise ValueError(f"Stage {stage} rejected {name} shape {shape}")
        if self._dynamic_activation:
            required = context.update_device_memory_size_for_shapes()
            if required <= 0:
                raise RuntimeError(f"Stage {stage} could not size activation memory for {shapes}")
            pointer = self._buffer('activation', required)
            self._activation_bytes = self._buffers['activation'][1]
            context.set_device_memory(pointer, self._activation_bytes)

    def _buffer(self, name, size):
        size = max(1, int(size))
        pointer, capacity = self._buffers.get(name, (0, 0))
        if size > capacity:
            if pointer:
                self._cuda.synchronize()
                self._cuda.free(pointer)
                self._buffers.pop(name)
            pointer = self._cuda.malloc(size)
            self._buffers[name] = (pointer, size)
        return pointer

    def _bind(self, stage, name, pointer):
        if not self._contexts[stage].set_tensor_address(name, pointer):
            raise RuntimeError(f"Cannot bind stage {stage} tensor {name}")

    def _upload(self, stage, name, array):
        pointer = self._buffer(f'{stage}:{name}', array.nbytes)
        self._bind(stage, name, pointer)
        self._cuda.copy_host_to_device(pointer, array)
        return pointer

    def _output(self, stage, name):
        shape = tuple(self._contexts[stage].get_tensor_shape(name))
        if any(d < 0 for d in shape):
            raise ValueError(f"Unresolved stage {stage} output {name}: {shape}")
        pointer = self._buffer(f'{stage}:{name}', int(np.prod(shape)) * self._dtype(stage, name).itemsize)
        self._bind(stage, name, pointer)
        return shape, pointer

    def infer(self, tokens, style, speed):
        """Return (audio, duration) after the synchronized GPU stages."""
        with self._lock:
            if self._cuda is None:
                raise RuntimeError("Kokoro TensorRT runtime is closed")
            try:
                inputs = {n: np.ascontiguousarray(v, dtype=self._dtype(0, n))
                          for n, v in (('tokens', tokens), ('style', style), ('speed', speed))}
                if inputs['tokens'].ndim != 2 or inputs['tokens'].shape[0] != 1:
                    raise ValueError("tokens must have shape [1,N]")
                n = inputs['tokens'].shape[1]
                self._shapes(0, {k: v.shape for k, v in inputs.items()})
                input_ptrs = {k: self._upload(0, k, v) for k, v in inputs.items()}
                outputs = {name: self._output(0, name) for name in ('d', 't_en', 'duration')}
                duration = np.empty(outputs['duration'][0], dtype=self._dtype(0, 'duration'))
                if not self._contexts[0].execute_async_v3(self._cuda.stream_handle):
                    raise RuntimeError("Kokoro encoder GPU execution failed")
                self._cuda.copy_device_to_host(duration, outputs['duration'][1])
                self._cuda.synchronize()
                if duration.shape != (n,) or duration.dtype.kind not in 'iu' or np.any(duration < 1):
                    raise ValueError(f"Invalid predicted duration: {duration.shape}, {duration.dtype}")
                if int(duration.sum()) > self.max_duration:
                    raise SequenceTooLong(
                        f"Predicted duration {duration.sum()} exceeds {self.max_duration}")
                indices = np.repeat(np.arange(n, dtype=np.int32), duration)
                indices = np.ascontiguousarray(indices, dtype=self._dtype(1, 'indices'))
                self._shapes(1, {'d': outputs['d'][0], 't_en': outputs['t_en'][0],
                                 'indices': indices.shape, 'style': inputs['style'].shape})
                for name in ('d', 't_en'):
                    self._bind(1, name, outputs[name][1])
                self._bind(1, 'style', input_ptrs['style'])
                self._upload(1, 'indices', indices)
                names = ('features', 'f0')
                decoder_outputs = {name: self._output(1, name) for name in names}
                if not self._contexts[1].execute_async_v3(self._cuda.stream_handle):
                    raise RuntimeError("Kokoro decoder GPU execution failed")
                self._cuda.synchronize()  # Release the shared arena before the vocoder.
                shapes = {**{name: decoder_outputs[name][0] for name in names},
                          'style': inputs['style'].shape}
                excitation = {}
                if self.host_excitation:
                    f0 = np.empty(decoder_outputs['f0'][0], dtype=self._dtype(1, 'f0'))
                    self._cuda.copy_device_to_host(f0, decoder_outputs['f0'][1])
                    self._cuda.synchronize()
                    excitation = dict(zip(EXCITATION_INPUTS, harmonic_excitation(f0)))
                    shapes.update({name: value.shape for name, value in excitation.items()})
                self._shapes(2, shapes)
                for name in names:
                    self._bind(2, name, decoder_outputs[name][1])
                self._bind(2, 'style', input_ptrs['style'])
                for name, value in excitation.items():
                    self._upload(2, name, np.ascontiguousarray(value, dtype=self._dtype(2, name)))
                shape, pointer = self._output(2, 'audio')
                if not self._contexts[2].execute_async_v3(self._cuda.stream_handle):
                    raise RuntimeError("Kokoro vocoder GPU execution failed")
                audio = np.empty(shape, dtype=self._dtype(2, 'audio'))
                self._cuda.copy_device_to_host(audio, pointer)
                self._cuda.synchronize()
                if not np.isfinite(audio).all():
                    raise ValueError("Kokoro audio contains non-finite values")
                return audio, duration
            except BaseException as exc:
                if not isinstance(exc, SequenceTooLong) and self._cuda is not None:
                    try:
                        self._cuda.synchronize()
                    except Exception:
                        pass
                raise

    def close(self):
        with self._lock:
            if self._cuda is None:
                return
            self._cuda.synchronize()
            self._contexts.clear()
            self._engines.clear()
            self._runtime = None
            for pointer, _ in self._buffers.values():
                self._cuda.free(pointer)
            self._buffers.clear()
            self._cuda.close()
            self._cuda = None


class KokoroORT:
    """The same three stages as KokoroTRT, from the release's ONNX, on ONNX Runtime CUDA.

    For a platform whose TensorRT cannot build the plans. TensorRT 10.13.1 on
    DRIVE OS 7 (A3 ADU) fails two of the three with internal Myelin errors — the
    encoder on a bidirectional LSTM over a dynamic length (`CHECK(is_const())`;
    builds at a fixed length), the acoustic stage in `resize_lowering` — while the
    vocoder builds. Same contract as KokoroTRT.infer, so the adapter does not care
    which one it holds. Measured on the ADU: 200 tokens (9.9 s of audio) in 469 ms.

    GPU only, like the plans: if the encoder does not land on CUDAExecutionProvider
    this raises rather than run 82M parameters on the CPU at several times the
    audio's duration.

    The sessions live in plugins/ort_worker.py's child, like every standalone-ORT
    session in perception (see that module for the collision with sherpa-onnx), so
    each stage's tensors cross a process boundary: a few MB per utterance.
    """

    def __init__(self, encoder, acoustic, *, vocoder, max_duration, device_id=0):
        from plugins import ort_worker

        self._lock = threading.RLock()
        self._keys, self._sessions = [], []
        worker = ort_worker.get_worker()
        try:
            for stage, path in zip(("encoder", "acoustic", "vocoder"), (encoder, acoustic, vocoder)):
                key = f"kokoro-ort-{stage}-{id(self):x}"
                self._sessions.append(worker.load(
                    key, str(path), ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    {"log_severity_level": 3, "provider_options": [{"device_id": device_id}, {}]}))
                self._keys.append(key)
            if self._sessions[0].get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("Kokoro ONNX release needs ONNX Runtime's CUDA provider, got "
                                   f"{self._sessions[0].get_providers()}")
            self._check_contract(max_duration)
        except BaseException:
            self.close()
            raise

    def _check_contract(self, max_duration):
        vocoder_inputs = {'features', 'f0', 'style'}
        contracts = [({'tokens', 'style', 'speed'}, {'d', 't_en', 'duration'}),
                     ({'d', 't_en', 'indices', 'style'}, {'features', 'f0'}),
                     (vocoder_inputs, {'audio'})]
        for stage, (session, (inputs, outputs)) in enumerate(zip(self._sessions, contracts)):
            actual = {i.name for i in session.get_inputs()}
            if stage == 2 and actual == vocoder_inputs | set(EXCITATION_INPUTS):
                inputs = actual
            if actual != inputs or {o.name for o in session.get_outputs()} != outputs:
                raise ValueError(f"Unexpected ONNX I/O for stage {stage}: {actual}")
        self.host_excitation = EXCITATION_INPUTS[0] in actual   # `actual` is the vocoder's
        self._indices_dtype = (np.int32 if self._input_type(1, 'indices') == 'tensor(int32)'
                               else np.int64)
        self.max_duration = int(max_duration)

    def _input_type(self, stage, name):
        return next(i.type for i in self._sessions[stage].get_inputs() if i.name == name)

    def infer(self, tokens, style, speed):
        """Return (audio, duration), as KokoroTRT.infer."""
        with self._lock:
            if not self._sessions:
                raise RuntimeError("Kokoro ONNX runtime is closed")
            tokens = np.ascontiguousarray(tokens, dtype=np.int64)
            if tokens.ndim != 2 or tokens.shape[0] != 1:
                raise ValueError("tokens must have shape [1,N]")
            n = tokens.shape[1]
            style = np.ascontiguousarray(style, dtype=np.float32)
            speed = np.ascontiguousarray(speed, dtype=np.float32).reshape(1)
            d, t_en, duration = self._sessions[0].run(
                None, {'tokens': tokens, 'style': style, 'speed': speed})
            if duration.shape != (n,) or duration.dtype.kind not in 'iu' or np.any(duration < 1):
                raise ValueError(f"Invalid predicted duration: {duration.shape}, {duration.dtype}")
            if int(duration.sum()) > self.max_duration:
                raise SequenceTooLong(f"Predicted duration {duration.sum()} exceeds {self.max_duration}")
            indices = np.repeat(np.arange(n, dtype=self._indices_dtype), duration)
            features, f0 = self._sessions[1].run(
                None, {'d': d, 't_en': t_en, 'indices': indices, 'style': style})
            feed = {'features': features, 'f0': f0, 'style': style}
            if self.host_excitation:
                feed.update(zip(EXCITATION_INPUTS,
                                (np.ascontiguousarray(v, dtype=np.float32) for v in harmonic_excitation(f0))))
            audio = self._sessions[2].run(None, feed)[0]
            if not np.isfinite(audio).all():
                raise ValueError("Kokoro audio contains non-finite values")
            return audio, duration

    def close(self):
        # Unload explicitly: the worker's child does not notice this process's
        # garbage collector, and would keep ~330 MB of weights resident.
        with self._lock:
            keys, self._keys, self._sessions = self._keys, [], []
        if keys:
            from plugins import ort_worker
            for key in keys:
                ort_worker.get_worker().unload(key)



class KokoroTRTAdapter(TTSAdapter):
    """One Kokoro TensorRT release: its plans, voicepacks and frontend data."""

    dry_run_text = "Hi."

    def __init__(self, model_dir, *, speed=1.0, language="auto", voicepack=None, labels=None,
                 on_status=None, lexicon=None):
        from plugins.kokoro_trt_frontend import LANGUAGES, Frontend

        root = Path(model_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["sample_rate"] != SAMPLE_RATE or manifest["precision"] != "float32":
            raise ValueError(f"{root}: not a 24 kHz FP32 Kokoro TensorRT release")
        self.LANGUAGES = tuple(manifest.get("languages") or LANGUAGES)
        self._vocab = json.loads((root / "vocab.json").read_text())
        # A voicepack entry is its file, or {"file": ..., "label": ...}.
        self._styles = {slug: _load_style(root / (entry["file"] if isinstance(entry, dict) else entry))
                        for slug, entry in manifest["voicepacks"].items()}
        # A voicepack is chosen by its id in the release or by its card label.
        labels = {label: slug for label, slug in (labels or {}).items() if slug in self._styles}
        self._slugs = {**{slug: slug for slug in self._styles}, **labels}
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_language = None
        self._phoneme_s = None      # measured synthesis seconds per phoneme
        self.set_speed(speed)
        self.set_language(language)
        self.set_voicepack(voicepack or manifest["default_voicepack"])
        if on_status:
            on_status("Loading the text frontend")
        # `lexicon` is the separately pinned one (utils.model_downloader.
        # KOKORO_TRT_LEXICON); without it the release's own copy is read.
        self._frontend = Frontend(root, languages=self.LANGUAGES, lexicon=lexicon)
        # A release ships TensorRT plans, or (DRIVE OS 7, whose TensorRT cannot
        # build them — see KokoroORT) the ONNX source the plans are built from.
        if (root / "encoder.plan").is_file():
            if on_status:
                on_status("Loading the TensorRT plans")
            self._runtime = KokoroTRT(root / "encoder.plan", root / "acoustic.plan",
                                      vocoder_plan=root / "vocoder.plan")
        else:
            if on_status:
                on_status("Loading the ONNX stages")
            onnx = manifest["onnx_files"]
            self._runtime = KokoroORT(root / onnx["encoder"], root / onnx["acoustic"],
                                      vocoder=root / onnx["vocoder"],
                                      max_duration=manifest["max_duration_frames"])

    def set_speed(self, speed):
        speed = float(speed)
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        with self._state_lock:
            self._speed = speed

    def set_language(self, language):
        language = str(language or "auto").lower()
        if language != "auto" and language not in self.LANGUAGES:
            raise ValueError(f"language must be auto or one of {', '.join(self.LANGUAGES)}")
        with self._state_lock:
            self._language = language

    def set_voicepack(self, voicepack):
        slug = self._slugs.get(str(voicepack))
        if slug is None:
            raise ValueError(f"unknown voicepack {voicepack!r}; this model has {sorted(self._slugs)}")
        with self._state_lock:
            self._voicepack = slug

    def _resolve_language(self, text, active_language=None):
        if active_language is None:
            with self._state_lock:
                active_language = self._language
        if active_language != "auto":
            return active_language
        language = self._frontend.language_evidence(text)
        if language is None:
            # Digits, symbols: nothing to tell; keep reading like the last utterance.
            with self._state_lock:
                language = self._last_language or self.LANGUAGES[0]
        if language not in self.LANGUAGES:
            if "zh" in self.LANGUAGES and re.search(r"[\u4e00-\u9fff]", text):
                language = "zh"
            elif "en" in self.LANGUAGES:
                language = "en"
            else:
                language = self.LANGUAGES[0]
        return language

    def synthesize(self, text, *, language_override=None):
        return b"".join(self.synthesize_stream(text, language_override=language_override))

    def synthesize_stream(self, text, *, language_override=None):
        from plugins.kokoro_trt_frontend import protected_spans

        started = monotonic()
        text = unescape_text(text, protected_spans(text))
        played = {"from": None, "seconds": 0.0, "backpressured": False}

        def budget():
            """Phonemes the next chunk may hold, or None while nothing is playing."""
            with self._state_lock:
                phoneme_s = self._phoneme_s
            if played["backpressured"] or played["from"] is None or not phoneme_s:
                return None
            left = played["from"] + played["seconds"] - monotonic()
            return max(MIN_CHUNK_PHONEMES, int(BUDGET_SHARE * left / phoneme_s))

        with self._state_lock:
            active_language = self._language if language_override is None else language_override
            speed_val = self._speed
            voicepack_slug = self._voicepack
            style = self._styles[voicepack_slug]
        language = self._resolve_language(text, active_language=active_language)
        speed = np.array([speed_val], dtype=np.float32)
        groups = (self._frontend.bilingual_sentence_groups(text, language)
                  if active_language == "auto" and language in ("zh", "en")
                  and "zh" in self.LANGUAGES and "en" in self.LANGUAGES else [])
        first = True
        for source, reading in groups or ((text, language),):
            for phones in self._frontend.iter_phonemes(source, reading):
                for audio in self._synthesize_phones(phones, style, speed, budget):
                    if not audio.size:
                        continue
                    pcm = downsample_24k_to_16k(audio)
                    now = monotonic()
                    played["from"] = played["from"] or now
                    played["seconds"] += audio.size / SAMPLE_RATE
                    if first:
                        log.info("[kokoro-trt] first audio after %.3f s (%s, %s)",
                                 now - started, reading, voicepack_slug)
                        first = False
                    t_yield = monotonic()
                    yield pcm
                    yield_blocked = monotonic() - t_yield
                    if yield_blocked > BACKPRESSURE_S:
                        # Downstream queue is full and pacing in real time: abundant
                        # audio is already buffered ahead of playback, so do not
                        # mistake blocking time for underrun (which otherwise shreds
                        # later 280-char segments down to MIN_CHUNK_PHONEMES).
                        played["backpressured"] = True
                    elif played["backpressured"]:
                        played["backpressured"] = False
                        played["from"] = monotonic()
                        played["seconds"] = max(2.0, audio.size / SAMPLE_RATE)
        if language_override is None:
            with self._state_lock:
                self._last_language = groups[-1][1] if groups else language

    def _synthesize_phones(self, phones, style, speed, budget=lambda: None):
        from plugins.kokoro_trt_frontend import phoneme_chunks, sentence_parts

        unknown = set(phones) - self._vocab.keys() - {" "}
        if unknown:
            # Markdown and other symbols the frontend passes through (`**`, `#`,
            # `- `, a literal `\n`). Raising here silenced the whole utterance from
            # that chunk on; reading the rest is always the better failure.
            # Request text: log a count and a short escaped sample, never the set.
            sample = "".join(sorted(unknown)[:LOG_SAMPLE]).encode("unicode_escape").decode("ascii")
            log.warning("[kokoro-trt] dropping %d symbol(s) outside the vocabulary, e.g. %s",
                        len(unknown), sample)
            phones = "".join(c for c in phones if c not in unknown)
        phones = re.sub(r"\s+", " ", phones).strip()
        if not phones:
            return
        # One sentence per inference, not several packed to 220 phonemes: chunks
        # play back to back, and a short first clause followed by a packed 9 s
        # chunk ran dry before that chunk was synthesized (Orin 6: it arrived
        # 0.75 s after its slot, beyond the 0.5 s prebuffer). A sentence takes a
        # fraction of the previous one's playing time to synthesize.
        def _split_long(sentence):
            if len(sentence) <= 220:
                return [sentence]
            try:
                return phoneme_chunks(sentence)
            except ValueError:
                return [sentence[i:i + 200] for i in range(0, len(sentence), 200)]

        chunks = [part for sentence in sentence_parts(phones)
                  for part in _split_long(sentence)]
        while chunks:
            part = chunks.pop(0)
            limit = budget()
            if limit is not None and len(part) > limit:
                try:
                    smaller = phoneme_chunks(part, limit=limit, preferred=limit)
                except ValueError:                # one word longer than the budget
                    smaller = [part]
                if len(smaller) > 1:
                    # Only the head is cut; the rest is judged again next turn,
                    # when more audio is playing and it may fit whole.
                    chunks[:0] = [smaller[0], " ".join(smaller[1:])]
                    continue
            tokens = np.array([[0, *(self._vocab[c] for c in part), 0]], dtype=np.int64)
            try:
                with self._lock:
                    began = monotonic()
                    audio, duration = self._runtime.infer(tokens, style, speed)
                    elapsed = monotonic() - began
                if len(part) >= MIN_EMA_PHONEMES:
                    took = elapsed / len(part)
                    with self._state_lock:
                        self._phoneme_s = took if not self._phoneme_s else 0.7 * self._phoneme_s + 0.3 * took
            except SequenceTooLong:
                # Nothing of this chunk was published; split it and try again.
                smaller = sentence_parts(part)
                if len(smaller) <= 1:
                    if len(part) < 2:
                        raise
                    mid = len(part) // 2
                    try:
                        smaller = phoneme_chunks(part, limit=mid, preferred=mid)
                    except ValueError:
                        smaller = []
                    if len(smaller) <= 1 or smaller == [part]:
                        smaller = [part[:mid], part[mid:]]
                chunks[:0] = smaller
                continue
            audio = audio.reshape(-1)
            if audio.size != 2 * HOP * int(duration.sum()):
                raise RuntimeError("vocoder output length differs from the predicted duration")
            yield trim_silence(audio, part)

    def warmup(self):
        # Every language once, with a time and a date: each frontend loads its
        # dictionaries and number rules lazily. Measured on Orin 6: the first
        # English time/date took 3.3 s in the frontend, the second 13 ms.
        phrases = {"zh": "欢迎来到第四范式，会议在12月8日下午3:30开始。",
                   "en": "Welcome. The meeting starts at 3:30 PM on December 8th.",
                   "ja": "ようこそ。会議は12月8日の15時30分に始まります。",
                   "ru": "Добро пожаловать. Встреча начнётся 8 декабря в 15:30.",
                   "de": "Willkommen. Das Treffen beginnt am 8. Dezember um 15:30 Uhr.",
                   "fr": "Bienvenue. La réunion commence le 8 décembre à 15 h 30.",
                   "es": "Bienvenidos. La reunión empieza el 8 de diciembre a las 15:30.",
                   "th": "ยินดีต้อนรับ การประชุมเริ่มวันที่ 8 ธันวาคม เวลา 15:30 น."}
        total = 0
        for language in self.LANGUAGES:
            total += len(self.synthesize(phrases[language], language_override=language))
        return total

    def close(self):
        self._runtime.close()
