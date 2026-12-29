#!/usr/bin/env python3
"""
plugins/asr.py — ASRPlugin: sherpa-onnx VAD + KWS + ASR pipeline.

Pipeline: Audio → ONNX VAD → KWS (wake word gate) → ASR transcription
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import contextlib
import ctypes.util
import os
import platform
import re
import struct
import threading
import time
import wave
from collections import deque
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String

from plugins.vad_preroll import PcmHistory
from plugins.asr_base import ASRAdapter
from plugins import asr_dialogue as dialogue
from plugins.whisper_turbo import WhisperTurboAdapter
from plugins.qwen3_asr import Qwen3ASRAdapter
from utils.install_whisper_turbo import MODEL_DIR as WHISPER_TURBO_MODEL_DIR
from utils.install_qwen3_asr import MODEL_DIR as QWEN3_ASR_MODEL_DIR

log = logging.getLogger(__name__)

SAMPLE_RATE    = 16000
SPEECH_THRESH  = 0.5
SILENCE_THRESH = 0.35
SILENCE_FRAMES = 16

# Documented AudioChunk contract — see perception/README.md ("Audio Requirements
# for ASR"): 16 kHz mono PCM_S16_LE, at least 512 samples per chunk.
AUDIO_FORMAT       = "audio/pcm-16k"
# agent-core's remote-control mic bridge publishes this spelling instead; accept
# it rather than warning on every chunk of a path that already works.
_AUDIO_FORMAT_ALIASES = frozenset({AUDIO_FORMAT, "pcm_16k_16bit_mono"})
MIN_CHUNK_BYTES    = 1024  # 512 samples — one Silero VAD window

# How long `start` waits for a background model load before returning
# `state: loading` and letting the caller poll `info` instead. Long enough for a
# model already on disk (a warm load is ~0.1-2 s), far too short for a download —
# which is the point: the dashboard only shows download progress once `start`
# has returned.
MODEL_LOAD_GRACE_S = 3.0

# Longest utterance sherpa's VAD will hold open before it force-cuts, and the
# capacity of the circular buffer it holds that utterance in.
#
# The buffer MUST be strictly larger than the max speech duration, and by more
# than one window. sherpa checks the force-cut condition as
# `buffer_.Size() > max_utterance_length_` at the top of AcceptWaveform, but
# CircularBuffer::Push resizes (and logs `Overflow! ... Increase capacity to:`)
# as soon as `n + size > capacity`. With both set to the same number, Size() can
# never exceed max_utterance_length_ without Push having already overflowed —
# the escape hatch is structurally unreachable, and every long utterance pays
# the overflow first.
#
# That was the bug: both were 30. Counting out loud for 30 s produced the
# overflow warning, a doubling of the buffer to 60 s that sherpa never gives
# back, a 33.4 s segment instead of a 30 s one, and — because the force-cut
# also switches the model to threshold 0.90 / min_silence 0.1 s until the
# buffer drains — a spurious 1.1 s fragment cut immediately after it.
VAD_MAX_SPEECH_S = 30
VAD_BUFFER_S     = 35
# Retain a maximum VAD segment plus 30 s of queueing margin, at Bumi's 20 Hz
# maximum direction rate. Snapshot at dequeue so transcription cannot evict it.
DIRECTION_HISTORY_S = VAD_MAX_SPEECH_S + 30
DIRECTION_HISTORY_MAX_EVENTS = DIRECTION_HISTORY_S * 20 + 1
DIRECTION_ANGLE_CONVENTION = "robot_front_0_left_positive_ccw"

_LOW_LAT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=50,
    durability=DurabilityPolicy.VOLATILE,
)


# ── IPA phoneme matching for asr_kws mode ────────────────────────────────────

import re as _re

# ── Persistent EspeakBackend instances (avoid 70ms+ re-init per call) ─────────
#
# The espeak library has to be pointed at explicitly. phonemizer locates it with
# ctypes.util.find_library('espeak-ng'), which on Linux shells out to `ldconfig -p`
# — and libespeak-ng is absent from the ld cache in the jetson image, because
# Dockerfile.jetson stubs ldconfig out during apt installs to survive qemu and the
# cache is never rebuilt. So find_library returns None, EspeakBackend raises
# "espeak not installed", and phonemization silently degrades to matching raw
# characters.
#
# That cost 5.2 s per utterance in production, measured from the plugin's own
# kws_phonemize span. _text_to_ipa splits an utterance into CJK/non-CJK segments
# (4 for '小范小范，你好。', since fullwidth punctuation is not in the CJK range),
# _phonemize_safe used to retry each failure once, and every attempt forked
# `ldconfig` from a 3.6 GB multi-threaded process. Eight subprocess spawns per
# utterance. Out of process the same call took 320 ms, which is why this only ever
# showed up in the span data.
_ESPEAK_BACKENDS = {}  # lang -> EspeakBackend instance
_ESPEAK_SEP = None
_ESPEAK_UNAVAILABLE = None   # str reason once probing has failed; see below
_ESPEAK_LIB_CANDIDATES = (
    "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1",
    "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
    "/usr/lib/libespeak-ng.so.1",
    "/usr/local/lib/libespeak-ng.so.1",
)


def _point_phonemizer_at_espeak() -> None:
    """Tell phonemizer where libespeak-ng is, since the ld cache will not.

    PHONEMIZER_ESPEAK_LIBRARY wins if the deployment already set it. Otherwise the
    first candidate that exists is used — cheap `os.path.exists` checks rather than
    find_library's subprocess.
    """
    if os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        return
    for path in _ESPEAK_LIB_CANDIDATES:
        if os.path.exists(path):
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = path
            log.info("[asr] phonemizer: using espeak library at %s", path)
            return
    log.warning("[asr] phonemizer: no libespeak-ng found in %s",
                ", ".join(_ESPEAK_LIB_CANDIDATES))


# Libraries we resolve by path rather than by forking `ldconfig` — see
# `_import_without_forking`. Keyed by the name the caller passes to
# `ctypes.util.find_library`; anything not listed here falls through to the real
# implementation, fork and all.
#
# `dl` is the one that matters: `dlinfo/_glibc.py` calls
# `find_library('dl')` at **import** time, and `phonemizer` imports `dlinfo`.
# `espeak-ng` is listed too, even though PHONEMIZER_ESPEAK_LIBRARY normally
# makes phonemizer skip the lookup, so a deployment that unsets that variable
# does not quietly get the fork back.
_FORK_FREE_LIBRARIES = {
    "dl": ("/lib/aarch64-linux-gnu/libdl.so.2",
           "/lib/x86_64-linux-gnu/libdl.so.2",
           "/usr/lib/aarch64-linux-gnu/libdl.so.2",
           "/usr/lib/x86_64-linux-gnu/libdl.so.2",
           "/lib/libdl.so.2",
           "/usr/lib/libdl.so.2"),
    "espeak-ng": _ESPEAK_LIB_CANDIDATES,
}

# One import at a time, so two worker threads cannot nest the patch below and
# leave the replacement installed when the inner one restores.
_PHONEMIZER_IMPORT_LOCK = threading.Lock()


def _warm_platform_uname() -> None:
    """Fill `platform`'s uname cache now, while this process is still small.

    `platform.uname()` runs `uname -p` to fill its `processor` field, and caches
    the result for the life of the process. Doing that once at import — perception
    is loading plugins, nothing is inferring yet — means the later callers
    (`joblib` during the phonemizer import, among others) are served from the
    cache and never fork. See `_import_without_forking` for why a fork from the
    loaded process is not survivable.

    Never raises: a missing `uname` is not a reason for ASR to fail to load.
    """
    try:
        platform.uname()
    except Exception as error:  # noqa: BLE001 - informational only
        log.debug("[asr] platform.uname() warm-up failed: %s", error)


@contextlib.contextmanager
def _import_without_forking():
    """Stop the `phonemizer` import shelling out, for the duration of a block.

    **`ctypes.util.find_library` forks.** On Linux it shells out to
    `ldconfig -p` through `subprocess`, and `dlinfo` — which `phonemizer` imports
    — calls it at import time. Forking a 2.4 GB process with dozens of threads,
    one of which is running a TensorRT warmup, is how the ASR worker wedged
    forever on Orin 5: the child never reached `exec` (it inherited a lock held
    by another thread at fork time) and the parent sat in `_execute_child`
    waiting on the error pipe. The import lock stayed held, the worker never
    transcribed anything, and perception's whole MCP surface stopped answering —
    with nothing in any log, because the last line written was the one before
    the fork.

    It is a race: the same card starts cleanly when nothing else is loading,
    which is why this only ever showed up right after 「启动控制」 (TTS warmup and
    the ASR card come up together). That is exactly the kind of bug that must be
    removed rather than made less likely, so this does not retry or time-bound
    the fork — it makes sure there is no fork.

    Same family as the espeak lookup documented in perception/README.md
    (「asr_kws and espeak」); that fix used PHONEMIZER_ESPEAK_LIBRARY to skip
    phonemizer's *own* `find_library`, which an env var cannot do for an import
    inside a third-party package.

    Measured on Orin 5 — every fork during `from phonemizer.backend import
    EspeakBackend`, with `subprocess.Popen` instrumented:

        without this guard   4   uname -p
                                 /sbin/ldconfig -p
                                 /usr/bin/gcc -Wl,-t -o /tmp/… -ldl
                                 /usr/bin/objdump -p -j .dynamic …/libdl.so
        with it              0

    The gcc/objdump pair is `ctypes.util`'s fallback: `ldconfig -p` finds
    nothing, because `Dockerfile.jetson` replaces `ldconfig` with a no-op during
    apt installs and the cache is never rebuilt — the same root cause as the
    espeak lookup above. So what reads like one library lookup actually
    *compiles a program* to find `libdl`: three forks, one of them a compiler,
    in a process that must not fork at all.

    `uname -p` is the fourth, and it is **not** `platform.processor()` — that was
    the obvious guess and it was wrong. The caller is `platform.system()`, which
    goes through `platform.uname()`, which fills its `processor` field by running
    `uname -p` (`platform._syscmd_uname`). `joblib`, imported by
    `phonemizer.backend.base`, calls `system()` at import time. Patching
    `processor` therefore changed nothing — measured, still 1 fork.

    `platform.uname()` caches, so `_warm_platform_uname()` at module import does
    the real work: one fork while the process is small and quiet, and every later
    caller is served from `_uname_cache`. The patch here is the belt to that
    braces — if the warm-up ever fails, `_syscmd_uname` returns its `default`
    instead of forking, which is exactly what `platform` itself does on a system
    with no `uname` binary.

    A tiny child is not a safer child, which is why `uname -p` is in scope at
    all: the hang is *in* fork, before exec, so what would have been exec'd does
    not matter.
    """
    original_find_library = ctypes.util.find_library
    # Private, so do not assume it exists — a future CPython may drop it, and
    # losing this guard must not break ASR.
    original_syscmd_uname = getattr(platform, "_syscmd_uname", None)

    def resolver(name):
        for path in _FORK_FREE_LIBRARIES.get(name, ()):
            if os.path.exists(path):
                return path
        # Unknown library: keep the stdlib behaviour rather than returning None,
        # which the caller would read as "not installed".
        return original_find_library(name)

    ctypes.util.find_library = resolver
    if original_syscmd_uname is not None:
        platform._syscmd_uname = lambda option, default='': default
    try:
        yield
    finally:
        ctypes.util.find_library = original_find_library
        if original_syscmd_uname is not None:
            platform._syscmd_uname = original_syscmd_uname


_warm_platform_uname()


# espeak-ng 1.51 (Ubuntu 24.04, so the DRIVE OS 7 image) reads Han characters
# with its `cmn` voice as English letter names — 小范小范 comes out as
# "(en)zaɪ ə ɹə θɹiː fan fɔː…", and so does 小饭小饭 and every other Chinese
# phrase, which leaves a wake word matching noise. Its `cmn-latn-pinyin` voice
# reads them correctly (ɕ j ɑu f a n). 1.50, on the Jetson images, has only
# `cmn`, and that one works. Measured on the A3 ADU and Orin 6, 2026-12-12.
_CMN_VOICES = ("cmn-latn-pinyin", "cmn")


def _espeak_voice(lang, backend_cls):
    """The espeak voice to build for *lang*: the first Mandarin voice that reads
    Han characters on this espeak, or *lang* itself."""
    if lang != "cmn":
        return lang
    try:
        available = backend_cls.supported_languages()
    except Exception:  # noqa: BLE001 - an older or stubbed phonemizer: keep cmn
        return lang
    return next((voice for voice in _CMN_VOICES if voice in available), lang)


def _get_espeak_backend(lang):
    global _ESPEAK_SEP
    # The import is what forks, so the guard has to cover it. Everything else in
    # here is cheap and holding the lock across it keeps the patch un-nested.
    with _PHONEMIZER_IMPORT_LOCK, _import_without_forking():
        if _ESPEAK_SEP is None:
            _point_phonemizer_at_espeak()
            from phonemizer.separator import Separator
            _ESPEAK_SEP = Separator(phone=' ', word='  ', syllable='')
        if lang not in _ESPEAK_BACKENDS:
            from phonemizer.backend import EspeakBackend
            _ESPEAK_BACKENDS[lang] = EspeakBackend(_espeak_voice(lang, EspeakBackend),
                                                   with_stress=False)
        return _ESPEAK_BACKENDS[lang]


def _phonemize_safe(text: str, lang: str) -> str:
    """Phonemize with a persistent backend, rebuilding once if espeak crashed.

    A construction failure is remembered and never retried: espeak either resolves
    or it does not, and retrying it per segment per utterance is what turned a
    misconfiguration into 5.2 s of latency. `_text_to_ipa` still falls back to
    characters, so a genuinely missing espeak degrades in quality, not in speed.
    """
    global _ESPEAK_UNAVAILABLE
    if _ESPEAK_UNAVAILABLE is not None:
        raise RuntimeError(_ESPEAK_UNAVAILABLE)
    try:
        backend = _get_espeak_backend(lang)
    except Exception as error:  # noqa: BLE001 - espeak absent or unloadable
        _ESPEAK_UNAVAILABLE = f"espeak unavailable: {error}"
        log.error("[asr] phonemizer unusable, asr_kws will match on characters "
                  "instead of phonemes: %s", error)
        raise
    try:
        return backend.phonemize([text], separator=_ESPEAK_SEP, strip=True)[0]
    except Exception:
        # espeak-ng may have crashed mid-run — rebuild the backend and retry once.
        # Only reachable when construction previously succeeded.
        _ESPEAK_BACKENDS.pop(lang, None)
        backend = _get_espeak_backend(lang)
        return backend.phonemize([text], separator=_ESPEAK_SEP, strip=True)[0]



def _text_segments(text: str):
    """Runs of CJK / non-CJK as `(start, end, is_cjk)` offsets into `text`.

    Offsets rather than substrings because a phoneme index has to be mapped back to
    a character index, and the previous code `strip()`ed each run before handing it
    on, which silently broke that correspondence.
    """
    spans = []
    run_start = None
    run_is_cjk = None
    for i, char in enumerate(text):
        is_cjk = '\u4e00' <= char <= '\u9fff'
        if run_is_cjk is None:
            run_start, run_is_cjk = i, is_cjk
        elif is_cjk != run_is_cjk:
            spans.append((run_start, i, run_is_cjk))
            run_start, run_is_cjk = i, is_cjk
    if run_is_cjk is not None:
        spans.append((run_start, len(text), run_is_cjk))

    trimmed = []
    for seg_start, seg_end, is_cjk in spans:
        while seg_start < seg_end and text[seg_start].isspace():
            seg_start += 1
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_start < seg_end:
            trimmed.append((seg_start, seg_end, is_cjk))
    return trimmed


def _segment_phones(seg_text: str, lang: str):
    """``(phones, phonemized)``; phonemized is False on the character fallback."""
    try:
        ipa = _phonemize_safe(seg_text, lang)
        # Remove tone numbers and diacritics for fuzzy matching
        ipa = _re.sub(r'[0-9\u02e5\u02e6\u02e7\u02e8\u02e9\xb9\xb2\xb3\u2074\u2075]', '', ipa)
        return [p for p in ipa.split() if p], True
    except Exception:
        return list(seg_text), False


def _phone_char_ends(text: str, start: int, end: int, lang: str,
                     phones: list, phonemized: bool) -> list:
    """For one segment, the character offset each of its phonemes ends at.

    Counted from growing prefixes of the segment, phonemized with the same function
    that produced ``phones``, so the mapping is exact. The previous code
    extrapolated it from a phonemes-per-character ratio, which ate a character
    whenever that ratio was not uniform: for '\u5c0f\u6f58\u5c0f\u6f58\uff0c\u73b0\u5728\u53d1\u751f\u4ec0\u4e48\u4e86\uff1f' with end_pos=12 it
    computed round(12 * 11 / 29) = 5 and cut five characters, dropping \u73b0 from the
    result. It also measured that ratio over a *different* segmentation, since it
    skipped punctuation where _text_to_ipa splits on it.
    """
    if not phonemized:
        # One "phoneme" per character, so the mapping is the identity.
        return list(range(start + 1, end + 1))
    ends = []
    for i in range(start + 1, end + 1):
        prefix_phones, ok = _segment_phones(text[start:i], lang)
        if not ok:
            break
        target = min(len(prefix_phones), len(phones))
        while len(ends) < target:
            ends.append(i)
    # Phonemizing the whole segment can yield more phonemes than any prefix did —
    # espeak is context-sensitive and warns about word-count mismatches on Chinese.
    # Attribute the remainder to the segment's last character.
    while len(ends) < len(phones):
        ends.append(end)
    return ends


def _text_to_ipa(text: str, with_positions: bool = False):
    """Convert text to an IPA phoneme sequence using the persistent espeak backend.

    Returns the phoneme list, or ``(phones, char_ends)`` when ``with_positions`` is
    set, where ``char_ends[i]`` is the offset in ``text`` just past the last
    character that produced ``phones[i]``. Positions cost one phonemize call per
    character, so they are opt-in — only asr_kws needs them, to find where the wake
    word ends.
    """
    ipa_seq = []
    char_ends = []
    for seg_start, seg_end, is_cjk in _text_segments(text):
        lang = 'cmn' if is_cjk else 'en-us'
        phones, phonemized = _segment_phones(text[seg_start:seg_end], lang)
        if with_positions:
            char_ends.extend(_phone_char_ends(text, seg_start, seg_end, lang,
                                              phones, phonemized))
        ipa_seq.extend(phones)
    return (ipa_seq, char_ends) if with_positions else ipa_seq


def _phoneme_edit_distance(seq1: list, seq2: list) -> float:
    """Normalized edit distance with phoneme similarity (0=match, 1=different)."""
    m, n = len(seq1), len(seq2)
    if m == 0 or n == 0:
        return 1.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = _phoneme_sub_cost(seq1[i - 1], seq2[j - 1])
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n] / max(m, n)


# Similar phoneme groups — substitution cost 0.3 instead of 1.0
_SIMILAR_GROUPS = [
    {'t', 'd'},           # alveolar stops
    {'p', 'b'},           # bilabial stops
    {'k', 'g'},           # velar stops
    {'f', 'v'},           # labiodental fricatives
    {'s', 'z'},           # alveolar fricatives
    {'s.', 'z.'},         # retroflex fricatives
    {'ɕ', 'ʃ', 'ʂ'},     # postalveolar/retroflex sibilants
    {'tsh', 'dz'},        # affricates
    {'n', 'ŋ'},           # nasals
    {'l', 'r', 'ɹ'},      # liquids
    {'t', 'tsh'},         # stop ~ affricate
    {'f', 't'},           # common confusion in noisy env
    {'x', 'h', 'χ'},      # velar/glottal/uvular fricatives (espeak 1.51 writes 好 as χ)
    {'ɑu', 'au', 'ɑo', 'ao'},  # diphthong variants
    {'ou', 'uo'},         # vowel variants
    {'i', 'i.'},          # apical vowel variant
    # ── Chinese ASR common confusions ──
    {'a', 'ɑ'},           # open vowels (same sound, different notation)
    {'an', 'ɑn'},         # front nasal variants
    {'f', 'kh'},          # 范/康 confusion in noisy env
    {'f', 'x'},           # 范/欢 confusion
    {'ts.', 'tɕh'},       # retroflex/palatal affricate confusion
    {'ɑ', 'ɑu'},          # vowel truncation
    {'ai', 'a'},          # diphthong simplification
    {'aiɜ', 'ai', 'a'},   # diphthong variants
    {'iɜ', 'i'},          # rhotacized vowel
    {'əɜ', 'ə', 'e'},     # schwa variants
]


def _phoneme_sub_cost(a: str, b: str) -> float:
    """Substitution cost: 0 if same, 0.3 if similar, 1.0 otherwise."""
    if a == b:
        return 0
    for group in _SIMILAR_GROUPS:
        if a in group and b in group:
            return 0.3
    return 1.0


def _find_keyword_in_ipa(text_ipa: list, keyword_ipa: list, threshold: float):
    """Sliding window search for keyword in text IPA. Returns (matched, end_position)."""
    kw_len = len(keyword_ipa)
    if kw_len == 0 or len(text_ipa) < kw_len:
        return False, -1

    best_dist = float('inf')
    best_end = -1
    for i in range(len(text_ipa) - kw_len + 1):
        window = text_ipa[i:i + kw_len]
        dist = _phoneme_edit_distance(window, keyword_ipa)
        if dist < best_dist:
            best_dist = dist
            best_end = i + kw_len
    return best_dist <= threshold, best_end


def _text_after_phoneme(text: str, char_ends: list, end_pos: int) -> str:
    """The text following the phoneme at ``end_pos - 1``, by exact character offset.

    ``char_ends`` comes from ``_text_to_ipa(text, with_positions=True)``, so this is
    a lookup rather than the estimate it replaces — and it needs no second
    phonemization pass, which used to redo the work with a *different* segmentation
    (it skipped punctuation where _text_to_ipa splits on it) and therefore could not
    have agreed with the index it was given.

    The offset is exact for the phoneme, but a phoneme boundary is not always a
    *word* boundary: espeak does not distribute phonemes evenly over letters, so
    a word the ASR spelled oddly can end one character early. Observed on
    hardware \u2014 "Little fanscy show me around the exhibition hall" matched the
    9-phoneme wake word and cut inside `fanscy`, sending the LLM
    "**y** show me around the exhibition hall". So after cutting, finish the
    Latin word we landed inside.

    Latin only, and deliberately: CJK is written without spaces, so advancing to
    the next boundary there would swallow the entire command
    (\u300c\u5c0f\u8303\u5c0f\u8303\u4f60\u597d\u300d \u2192 nothing left). `isascii() and isalnum()` is the test that
    separates the two \u2014 a Chinese character is alnum but not ASCII.
    """
    if end_pos <= 0 or not char_ends:
        return ''
    cut = char_ends[min(end_pos, len(char_ends)) - 1]

    def _mid_latin_word(i: int) -> bool:
        return (0 < i < len(text)
                and text[i].isascii() and text[i].isalnum()
                and text[i - 1].isascii() and text[i - 1].isalnum())

    while _mid_latin_word(cut):
        cut += 1
    return text[cut:].lstrip('\uff0c\u3002\uff01\uff1f\u3001\uff1b\uff1a,.!?;: ')


def _aligned_wake_offset(text: str, prefix_end: int, alignment: dict | None) -> float | None:
    """Locate the keyword's text boundary in the model's timed audio tokens."""
    if not alignment:
        return None
    tokens = alignment.get('tokens', [])
    times = alignment.get('timestamps', [])
    duration = alignment.get('duration_s', 0)
    if (not tokens or len(tokens) != len(times)
            or not all(isinstance(token, str) for token in tokens)
            or not all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in times)
            or any(a > b for a, b in zip(times, times[1:]))):
        return None

    def compact(value):
        return re.sub(r'[\W_]+', '', value.replace('▁', ' ')).lower()

    # ITN or other text rewriting can invalidate token-to-text correspondence.
    pieces = [compact(token) for token in tokens]
    if ''.join(pieces) != compact(text):
        return None
    target = len(compact(text[:prefix_end]))
    position = 0
    for piece, timestamp in zip(pieces, times):
        if not piece:
            continue
        if position == target:
            return timestamp if timestamp < duration else None
        position += len(piece)
    return None


def _wake_direction_fields(text: str, char_ends: list, end_pos: int,
                           keyword_phones: int, start_ts: float,
                           pre_roll_bytes: int, windows: list,
                           has_input: bool, trusted_audio: bool = True,
                           alignment: dict | None = None) -> dict:
    """Match a timed wake word to direction windows on the capture clock.

    `speaker_direction` uses the robot frame: front 0, left positive
    (counter-clockwise, REP-103) — the same sign as the locomotion `vyaw`
    command, so the angle can be passed to a turn without negation.
    """
    state = {"speaker_direction_state": "unknown" if has_input else "no_input"}
    if not has_input or not trusted_audio:
        return state
    kw_start = end_pos - keyword_phones
    if kw_start < 0 or kw_start > len(char_ends):
        return state
    prefix_end = char_ends[kw_start - 1] if kw_start else 0
    prefix = re.sub(r'[\W_]+', '', text[:prefix_end])
    offset = _aligned_wake_offset(text, prefix_end, alignment)
    if offset is None:
        # Without token timing, utterance onset is usable only for a leading wake.
        if prefix:
            return state
        offset = pre_roll_bytes / 2 / SAMPLE_RATE
    onset_us = int((start_ts + offset) * 1_000_000)
    selected = [(angle, begin, end) for angle, begin, end in windows
                if (begin >= 1_000_000_000_000_000 and begin < end
                    and end - begin <= 3_000_000
                    and begin < onset_us + 500_000 and end > onset_us
                    and math.isfinite(angle) and -180 < angle <= 180)]
    if not selected:
        return state
    x = sum(math.cos(math.radians(angle)) for angle, _, _ in selected) / len(selected)
    y = sum(math.sin(math.radians(angle)) for angle, _, _ in selected) / len(selected)
    if math.hypot(x, y) < 0.5:
        return state
    angle = math.degrees(math.atan2(y, x))
    if abs(angle + 180) < 1e-6 or abs(angle - 180) < 1e-6:
        angle = 180
    angle = round(angle, 2)
    if angle == -180:
        angle = 180
    if angle == 0:
        angle = 0
    return {"speaker_direction_state": "valid",
            "speaker_direction": f"{angle:g}°, {DIRECTION_ANGLE_CONVENTION}",
            "speaker_direction_window_start_us": min(begin for _, begin, _ in selected),
            "speaker_direction_window_end_us": max(end for _, _, end in selected)}


def _resolve_asr_inputs(args: dict) -> tuple[str, str]:
    """Pick the audio and direction inputs by topic name.

    The direction input is the topic whose path has a `sound_direction`
    segment — the name Bumi's card publishes on. Everything else is a
    candidate for audio. Connection order never decides: a canvas wired
    direction-first must resolve the same as audio-first.
    """
    topics = args.get("input_topics") or []
    if not topics and args.get("input_topic"):
        topics = [args["input_topic"]]

    def _is_direction(topic: str) -> bool:
        return "sound_direction" in [seg for seg in str(topic).split("/") if seg]

    audio = next((t for t in topics if not _is_direction(t)), "")
    direction = next((t for t in topics if _is_direction(t)), "")
    return audio, direction


def _asr_topics_in(audio_topic: str = "", direction_topic: str = "") -> list[dict]:
    return [{"topic": audio_topic, "format": AUDIO_FORMAT, "desc": "mic audio input"},
            {"topic": direction_topic, "format": "sensor/sound-direction",
             "desc": "sound direction input"}]


_ASR_PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

# `robot_voice` carries transitions, not a stream: a lost `speech: false` is
# never made up for by the next message. RELIABLE, which matches
# echo_cancellation's RELIABLE writer.
_ASR_EVENT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)
# `dialogue_control` is written by agent-core, whose QoS this side does not
# own. A BEST_EFFORT reader matches either kind of writer; a RELIABLE one would
# silently never match a BEST_EFFORT writer.
_ASR_CONTROL_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

# Suffixes of the dialogue side topics. Found by convention, like
# asr_background: `<audio input>/robot_voice` is what echo_cancellation
# publishes beside its cleaned output; dialogue_control hangs off this card's
# own output topic. Session state needs no topic of its own: every in-session
# utterance on `<asr>` carries `session_id` / `session_opened_by` /
# `dialogue`, which is all agent-core reads.
ROBOT_VOICE_SUFFIX = "/robot_voice"
DIALOGUE_CONTROL_SUFFIX = "/dialogue_control"

TOOLS = [
    {
        "name": "asr",
        "type": "processor",
        "multiInstance": True,
        "description": "ASR — start/stop speech recognition or get status",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "stop", "info", "config"],
                    "description": "Action to perform"
                },
                "input_topic": {
                    "type": "string",
                    "description": "ROS2 audio topic (e.g. /hostname/mic/audio, required for action=start)"
                },
            },
            "required": ["action"]
        },
        "configSchema": {
            "type": "object",
            "properties": {
                # The two paraformers and zipformer-en were dropped for accuracy;
                # REMOVED_ASR_MODELS maps a card still holding one onto its
                # replacement rather than letting it fail to resolve.
                "asr_model":     {"type": "string", "enum": ["x-asr-zh-en", "parakeet-en", "sensevoice-small", "whisper-turbo-q5", "qwen3-asr-q5"], "description": "ASR model. Whisper Turbo Q5 and Qwen3-ASR Q5 require GPU, download on first start, and have no token timing for precise wake direction", "default": "sensevoice-small", "scope": "shared"},
                # The per-model language fields (`whisper_language`, ...) are
                # generated from ASR_MODELS rows and inserted here, right after
                # asr_model, by _insert_language_fields() below the registry.
                # Which weights each device loads is in ASR_MODELS; only models
                # with a verified gpu entry list one, so x-show-when hides this
                # field for the rest rather than offering a choice that would be
                # rejected. Keep the list in sync with ASR_MODELS — the unit test
                # test_asr_device_registry.py asserts they match.
                #
                # Hiding the field does not clear it: the form still submits the
                # value selected for the previous model. `config` therefore
                # degrades a carried-over device to cpu instead of rejecting it,
                # and only rejects a device the request actually changed.
                "device":        {"type": "string", "enum": ["cpu", "gpu"],
                                  "description": "Inference device. Supported precision and memory "
                                                 "depend on the model; Whisper Turbo Q5 and Qwen3-ASR Q5 require GPU",
                                  "default": "cpu", "scope": "shared",
                                  "x-show-when": {"asr_model": ["parakeet-en", "qwen3-asr-q5", "sensevoice-small", "whisper-turbo-q5"]}},
                # `kws` (a second sherpa KeywordSpotter on the raw audio) was
                # removed; REMOVED_TRIGGER_MODES migrates cards still set to it.
                "trigger_mode":  {"type": "string", "enum": ["vad", "asr_kws", "asr_kws_dialogue"], "description": "Trigger mode (vad = always listen, asr_kws = ASR + phoneme matching, asr_kws_dialogue = 唤醒后连续对话：唤醒或机器人说完话后一段时间内不用再叫唤醒词)", "default": "asr_kws", "scope": "shared"},
                "asr_kws_keyword": {"type": "string", "description": "唤醒词文本（如'小范小范'、'little fancy'）", "scope": "shared", "x-show-when": {"trigger_mode": ["asr_kws", "asr_kws_dialogue"]}},
                "asr_kws_threshold": {"type": "number", "description": "音素匹配阈值（0-1，越小越严格，推荐0.3）", "default": 0.3, "scope": "shared", "x-show-when": {"trigger_mode": ["asr_kws", "asr_kws_dialogue"]}},
                # 连续对话（design v3 §3）。会话截止 = 最后一次活动 + dialogue_active_s；
                # 活动 = 唤醒词、会话里任何人说的话、机器人说完话。机器人出声期间不会过期。
                # 时钟逻辑在 plugins/asr_dialogue.py，纯函数、单测覆盖。
                "dialogue_active_s": {"type": "integer", "title": "连续对话时长（秒）", "description": "从最后一次活动（唤醒、有人说话、机器人说完话）算起，多少秒内不用再叫唤醒词。5–300", "default": dialogue.DEFAULT_ACTIVE_S, "minimum": dialogue.ACTIVE_S_MIN, "maximum": dialogue.ACTIVE_S_MAX, "scope": "shared", "x-show-when": {"trigger_mode": "asr_kws_dialogue"}},
                "dialogue_open_on_robot_speech": {"type": "boolean", "title": "机器人开口也打开会话", "description": "没有会话时，机器人开始说话（包括主动开口）也打开一个，这样可以直接打断它、接它的话。需要回声消除卡在 ASR 上游（它发布 <topic>/robot_voice）", "default": dialogue.DEFAULT_OPEN_ON_ROBOT_SPEECH, "scope": "shared", "x-show-when": {"trigger_mode": "asr_kws_dialogue"}},
                "dialogue_wake_grace_ms": {"type": "integer", "title": "只叫唤醒词时等后半句（毫秒）", "description": "只说了唤醒词时，等这么久看后半句来不来；来了就把后半句当作唤醒的那句发，没来就发【唤醒】", "default": dialogue.DEFAULT_WAKE_GRACE_MS, "scope": "shared", "x-show-when": {"trigger_mode": "asr_kws_dialogue"}},
                "vad_threshold": {"type": "number", "description": "VAD speech threshold (0-1, higher = stricter)", "default": 0.5, "scope": "shared"},
                "vad_silence_ms":{"type": "integer", "description": "Silence duration (ms) before sentence end", "default": 400, "scope": "shared"},
                "vad_pre_roll_ms":{"type": "integer", "description": "Audio retained before detected speech (ms)", "default": 500, "scope": "shared"},
                # 默认开，理由是两种失败的代价不对称：开着而操作员不想要，结果只是
                # 一条没人读的 topic（loopback DDS，出不了这台机器，不连线就什么也
                # 不会发生）；关着而操作员想要，结果是他在画布上连好了线、什么都看
                # 不到、也不知道为什么 —— 而那正是这个开关被要求加上来的起因。
                # trigger_mode=vad 时这条路径根本不会被走到。
                "publish_background": {"type": "boolean", "description": "把没有唤醒词的话语发到 <topic>/asr_background（priority 0，供后台 subagent 分析旁边听到的对话）。关掉就回到以前的行为：未触发的句子直接丢弃。注意这条 topic **要在画布上连到 decision_core 才会进 LLM** —— 只打开开关不连线，等于只发不收", "default": True, "scope": "shared"},
                # SenseVoice 的解码结果本来就带情绪 / 音频事件 / 语种（见
                # SherpaOnnxSenseVoiceAdapter.transcribe_rich），以前整段丢掉只
                # 留 text。打开它不加载模型、不多一次推理 —— 只是别再扔掉。
                # 默认开，且无信息的取值（NEUTRAL / Speech / EMO_UNKNOWN）会被
                # 压掉，所以普通一句话只多出一个 lang 字段。
                # 只对 sensevoice-small 有意义：别的模型的结果里没有这些字段，
                # 开着也只是调一个返回空 dict 的默认实现。
                "emit_audio_tags": {"type": "boolean", "description": "Include detected language in ASR output. SenseVoice also provides audio-event metadata; Whisper Turbo and Qwen3-ASR provide language only", "default": True, "scope": "shared", "x-show-when": {"asr_model": ["sensevoice-small", "whisper-turbo-q5", "qwen3-asr-q5"]}},
                # 默认 **关**，而上面那个默认开。不是保守，是实测：Orin 6 上 351
                # 段真机语音里 340 段是 NEUTRAL/EMO_UNKNOWN，剩下 11 段基本是错的
                # （「小范小范，你好呀。」→ SAD，出现三次；「我的断网了？」→ HAPPY）。
                # 一个挂在愉快问候上的 "emotion": "SAD" 比没有这个字段更糟 —— LLM
                # 会据此改口气。开关留着，因为换一批说话人/换个场景也许不一样，而
                # 要量就得能打开；但默认值要对得起测出来的东西。见 README。
                "emit_emotion": {"type": "boolean", "description": "把 SenseVoice 的语音情绪（HAPPY/SAD/ANGRY…）也发出来。默认关：351 段真机语音实测，97% 是 NEUTRAL/EMO_UNKNOWN，剩下 3% 基本是误判（「你好呀」被判成 SAD），开着会让 LLM 按错的语气回应。要真的做情绪识别应该上 emotion2vec+ 独立卡片", "default": False, "scope": "shared", "x-show-when": {"asr_model": ["sensevoice-small"], "emit_audio_tags": [True]}},
                "save_vad_segments": {"type": "boolean", "description": "Save VAD segments as WAV to /opt/embodied/models/vad_segments/", "default": True, "scope": "shared"},
                "max_saved_segments": {"type": "integer", "description": "Max saved VAD segments (oldest deleted when exceeded)", "default": 1000, "scope": "shared"},
            },
            "required": []
        },
        "topic_in":  [{"format": AUDIO_FORMAT, "desc": "mic audio input"},
                      {"format": "sensor/sound-direction", "desc": "sound direction input"}],
        # 两条输出。第二条是未触发唤醒词的话语，带 priority 0 —— 它**不会自动流
        # 到 LLM**：agent-core 订阅的是画布上连进 decision_core 入口的 topic
        # （api/mcp_manage.py 的 all_topics 来自那次 start 调用的参数），不是这里
        # 声明的 topic_out。要用它就得在画布上连一根线。
        # desc 要能把两个口分开 —— 画布上未解析时显示的就是这里的文字，两条都写
        # "data/json" 的话端口之间没有任何区别可言。
        "topic_out": [
            {"format": "data/json", "desc": "识别结果（被唤醒词触发的话）"},
            {"format": "data/json", "desc": "未触发唤醒词的话语（priority 0，走后台 subagent）"},
        ],
    }
]


# ── WAV helper ────────────────────────────────────────────────────────────────

def _asr_topics_out(input_topic: str, publish_background: bool = True) -> list[dict]:
    """ASR 的两条输出 topic，一处构造。

    之前 `info` 里手抄了四份，而 `_status_dict` 是第五份 —— 加第二条输出时只改了
    `_status_dict`（info 根本不用它），于是卡片按静态声明画了两个输出口，运行时
    只解析出一个，第二个永远显示「未解析」。这就是四份手抄的代价。

    `desc` 不能留空：画布上解析后的端口显示的是这里的 desc，空字符串会让两个口
    都只剩一个 `data/json`，看不出哪个是哪个。
    """
    if not input_topic:
        return []
    out = [{"topic": f"{input_topic}/asr", "format": "data/json",
            "desc": "识别结果（被唤醒词触发的话）"}]
    note = "" if publish_background else "（publish_background 已关，当前不发）"
    out.append({"topic": f"{input_topic}/asr_background", "format": "data/json",
                "desc": f"未触发唤醒词的话语，priority 0，走后台 subagent{note}"})
    return out


def _pcm16_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sample_rate); w.writeframes(pcm)
    return buf.getvalue()



# ── ASR Adapters ──────────────────────────────────────────────────────────────

# SenseVoice 的解码结果里那三个 tag 的「没说出什么」取值。
#
# 这些值要被压掉，而不是照发。payload 里每个 key 都要被塞进 L4 trigger 让 LLM 读
# 一遍，而每一句都挂一个 `"emotion": "NEUTRAL"` 是让它为零信息付 token —— 更糟的
# 是它会把「模型没判断出情绪」读成「这个人语气平淡」，那是两件不同的事。
# 同理 `Speech`：说话这件事由 text 本身证明，不需要一个字段重复一遍。
# `withitn` / `woitn` 是 ITN 开关的回显，连信息都不是。
#
# `lang` 不在这里：它每次都有值，而值本身就是信息（中/英/日/韩/粤），见
# `_audio_tag_fields`。
_UNINFORMATIVE_AUDIO_TAGS = frozenset({
    "EMO_UNKNOWN", "UNKNOWN", "NEUTRAL",
    "Speech", "Event_UNK", "withitn", "woitn",
})

_TAG_RE = re.compile(r"<\|(.*?)\|>")


def _strip_tag(raw: str) -> str:
    """`<|HAPPY|>` → `HAPPY`。不是 tag 形状的原样返回（去空白）。"""
    text = (raw or "").strip()
    match = _TAG_RE.fullmatch(text)
    return (match.group(1) if match else text).strip()


def _audio_tag_fields(lang: str = "", emotion: str = "",
                      event: str = "", include_emotion: bool = False) -> dict:
    """把 SenseVoice 的三个 tag 变成要合进 payload 的字段。

    没信息的值不进 payload —— 理由见 `_UNINFORMATIVE_AUDIO_TAGS`。所以一句语气
    平淡的普通话只多出 `{"lang": "zh"}`，笑了才会多出 `audio_event`。

    `include_emotion` 默认 **False**，因为 351 段真机语音实测下来这一项是噪音而
    不是稀疏信号 —— 见 README「语音情绪和音频事件」。打开它是操作员的选择。

    `event` 叫 `audio_event` 而不是 `event`：agent-core 那边 `event` 是触发器/
    事件总线的词（`src/event/llm.py`、`config['event']`），payload 里再出现一个
    同名 key 只会让读日志的人以为是同一件事。
    """
    fields = {}
    pairs = [("lang", lang), ("audio_event", event)]
    if include_emotion:
        pairs.insert(1, ("emotion", emotion))
    for key, raw in pairs:
        value = _strip_tag(raw)
        if not value or value in _UNINFORMATIVE_AUDIO_TAGS:
            continue
        fields[key] = value
    return fields


class SherpaOnnxSenseVoiceAdapter(ASRAdapter):
    """Offline non-autoregressive ASR using SenseVoice-Small (zh/en/ja/ko/cantonese).

    Extremely fast inference (10s audio in ~70ms). Best for Chinese-English
    code-switching scenarios. Uses sherpa_onnx.OfflineRecognizer.
    """

    def __init__(self, model_dir: str, device: str = "cpu", num_threads: int = 2):
        from utils.onnx_provider import pick_weights, provider_for_device

        import sherpa_onnx
        # The gpu bundle ships fp16 (fastest here); the cpu bundle ships int8.
        # fp32 is listed as a middle fallback for a hand-assembled directory.
        # fp16 on CUDA is NOT transcript-identical — see the note on the
        # sensevoice gpu entry in ASR_MODELS.
        names = ("model.fp16.onnx", "model.onnx", "model.int8.onnx") \
            if device == "gpu" else \
            ("model.int8.onnx", "model.onnx")
        model_path = pick_weights(model_dir, *names)
        tokens_path = os.path.join(model_dir, "tokens.txt")
        provider = provider_for_device(device, (model_path,))

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model_path,
            tokens=tokens_path,
            num_threads=num_threads,
            provider=provider,
            use_itn=True,
            language="auto",
        )
        log.info(f"[asr] sherpa-onnx sensevoice adapter loaded: model={model_path}, "
                 f"device={device}, provider={provider}")

    def transcribe(self, wav_bytes: bytes, language: str) -> str:
        return self.transcribe_rich(wav_bytes, language)[0]


    def transcribe_rich(self, wav_bytes: bytes, language: str,
                        include_emotion: bool = False) -> tuple[str, dict]:
        """一次解码，文字和 tag 一起拿。

        `emotion` / `event` / `lang` 是 SenseVoice 的前几个输出 token，sherpa 在
        把它们从 text 里剥掉的同时填进了 result 的这三个字段。也就是说这些信息
        **本来就已经算出来了**，以前只是被 `return text` 扔掉：这里不加载任何
        模型、不多跑一次推理、不多占一字节显存。
        """
        text, tags, _ = self.transcribe_aligned(wav_bytes, language, include_emotion)
        return text, tags

    def transcribe_aligned(self, wav_bytes: bytes, language: str,
                           include_emotion: bool = False) -> tuple[str, dict, dict]:
        import io as _io, wave as _wave
        with _wave.open(_io.BytesIO(wav_bytes)) as wf:
            pcm = wf.readframes(wf.getnframes())
        n = len(pcm) // 2
        samples = struct.unpack(f'<{n}h', pcm)
        float_samples = [s / 32768.0 for s in samples]
        # Pad 500ms silence at the end to avoid last-token truncation
        float_samples += [0.0] * int(SAMPLE_RATE * 0.5)

        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, float_samples)
        self._recognizer.decode_streams([stream])
        result = stream.result
        # getattr 而不是直接取：这三个字段是 sherpa 的 C++ binding 给的，换个
        # 版本少一个就会让 ASR 整条路径抛异常。少一个 tag 不值得让机器人听不见。
        tags = _audio_tag_fields(
            lang=getattr(result, "lang", "") or "",
            emotion=getattr(result, "emotion", "") or "",
            event=getattr(result, "event", "") or "",
            include_emotion=include_emotion)
        alignment = {'tokens': list(getattr(result, 'tokens', ()) or ()),
                     'timestamps': list(getattr(result, 'timestamps', ()) or ()),
                     'duration_s': n / SAMPLE_RATE}
        return result.text.strip(), tags, alignment


class SherpaOnnxNemoCtcAdapter(ASRAdapter):
    """Offline NeMo FastConformer CTC (English-only Parakeet).

    Uses sherpa_onnx.OfflineRecognizer.from_nemo_ctc, which has been in the
    pinned sherpa-onnx 1.13.6 all along — no new runtime is involved.

    The point of this adapter is noise robustness, not another language option.
    It replaces zipformer-en, which was trained on LibriSpeech's 960 h of clean
    read speech — the wrong distribution for a robot whose microphone always
    carries cooling-fan noise, and why that entry is gone.
    Parakeet's training set is ~1.7 M h of diverse audio with non-speech
    material deliberately mixed in, and it emits punctuation and capitalisation.

    English-only by construction: `language` is accepted for interface
    compatibility and ignored, exactly as every other adapter here does.
    """

    def __init__(self, model_dir: str, device: str = "cpu", num_threads: int = 2):
        from utils.onnx_provider import pick_weights, provider_for_device

        import sherpa_onnx
        # cpu-only entry today, but keep the same device-ordered preference the
        # other offline adapters use so a hand-assembled gpu directory works.
        names = ("model.fp16.onnx", "model.onnx", "model.int8.onnx") \
            if device == "gpu" else \
            ("model.int8.onnx", "model.onnx")
        model_path = pick_weights(model_dir, *names)
        tokens_path = os.path.join(model_dir, "tokens.txt")
        provider = provider_for_device(device, (model_path,))

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model_path,
            tokens=tokens_path,
            num_threads=num_threads,
            provider=provider,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
        )
        log.info(f"[asr] sherpa-onnx nemo-ctc adapter loaded: model={model_path}, "
                 f"device={device}, provider={provider}")

    def transcribe(self, wav_bytes: bytes, language: str) -> str:
        return self.transcribe_aligned(wav_bytes, language)[0]

    def transcribe_aligned(self, wav_bytes: bytes, language: str,
                           include_emotion: bool = False) -> tuple[str, dict, dict]:
        import io as _io, wave as _wave
        with _wave.open(_io.BytesIO(wav_bytes)) as wf:
            pcm = wf.readframes(wf.getnframes())
        n = len(pcm) // 2
        samples = struct.unpack(f'<{n}h', pcm)
        float_samples = [s / 32768.0 for s in samples]

        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, float_samples)
        self._recognizer.decode_streams([stream])
        result = stream.result
        alignment = {'tokens': list(getattr(result, 'tokens', ()) or ()),
                     'timestamps': list(getattr(result, 'timestamps', ()) or ()),
                     'duration_s': n / SAMPLE_RATE}
        return result.text.strip(), {}, alignment


class SherpaOnnxXASRAdapter(ASRAdapter):
    """Offline X-ASR transducer with general robot-domain hotword biasing."""

    def __init__(self, model_dir: str, device: str = "cpu", num_threads: int = 2):
        from plugins.x_asr import XASRAdapter

        self._delegate = XASRAdapter(model_dir, device, num_threads)

    def transcribe(self, wav_bytes: bytes, language: str) -> str:
        return self._delegate.transcribe(wav_bytes, language)

    def transcribe_aligned(self, wav_bytes: bytes, language: str,
                           include_emotion: bool = False) -> tuple[str, dict, dict]:
        text, alignment = self._delegate.transcribe_aligned(wav_bytes, language)
        return text, {}, alignment


# ASR model registry.
#
# `devices` maps the config's `device` value to the weights that device loads.
# Quantised weights are the right choice on the CPU and the wrong one on the GPU
# (ONNX Runtime's CUDA provider has no int8 kernels and falls back per node), so
# the two devices generally want different files — which is the whole reason this
# is a table rather than one directory per model. `download` is the
# model_downloader key; `gpu` entries are size/SHA256-pinned bundles fetched with
# ensure_gpu_model, `cpu` entries are the legacy archives fetched with ensure_model.
#
# A `gpu` entry is only listed after that (model, device) pair was benchmarked AND
# its transcripts were read. Speed and self-consistency are not sufficient
# evidence: streaming paraformer fp16 on CUDA was fast, identical across thread
# counts, and emitted nothing but `</s>`. See utils/onnx_provider.py for the
# measurements and perception/README.md for the admission checklist.
WHISPER_MODEL = "whisper-turbo-q5"
QWEN3_MODEL = "qwen3-asr-q5"

ASR_MODELS = {
    WHISPER_MODEL: {
        "label": "Whisper Turbo Q5 (multilingual, GPU)",
        "adapter": WhisperTurboAdapter,
        # Saved on robots under this key; renaming it drops their choice.
        "language": {"field": "whisper_language", "title": "Whisper 识别语种"},
        "devices": {"gpu": {"dir": WHISPER_TURBO_MODEL_DIR, "dtype": "q5_0",
                            "runtime": "whisper.cpp"}},
    },
    QWEN3_MODEL: {
        "label": "Qwen3-ASR 0.6B Q5 (multilingual, GPU)",
        "adapter": Qwen3ASRAdapter,
        "language": {"field": "qwen3_language", "title": "Qwen3 识别语种"},
        "devices": {"gpu": {"dir": QWEN3_ASR_MODEL_DIR, "dtype": "q5_k_m",
                            "runtime": "transcribe.cpp"}},
    },
    "x-asr-zh-en": {
        "label": "X-ASR Bilingual (zh+en, offline transducer)",
        "adapter": SherpaOnnxXASRAdapter,
        "devices": {
            # No gpu entry: measured 0.80x on CUDA at matched threads. Its bundle
            # is mixed precision (int8 encoder+joiner, fp32 decoder) and the int8
            # parts are enough to make the GPU lose.
            "cpu": {"download": "asr_x_asr", "dtype": "int8",
                    "dir": "/models/sherpa-onnx/x-asr-zh-en"},
        },
    },
    "parakeet-en": {
        "label": "Parakeet CTC 110M (en only, offline, noise-robust)",
        "adapter": SherpaOnnxNemoCtcAdapter,
        "devices": {
            "cpu": {"download": "asr_parakeet_en", "dtype": "int8",
                    "dir": "/models/sherpa-onnx/parakeet-en"},
            # fp32, measured on BOTH lines — Orin5 (jp5.11) and Orin6 (jp6.1) —
            # against the int8 cpu entry, 6 runs each, first discarded as warmup:
            #
            #   7.43 s clip:  56/57 ms cuda vs 275/271 ms cpu   → ~4.9x
            #   0.99 s clip:  26/29 ms cuda vs  52/ 51 ms cpu   → ~2.0x
            #
            # The short clip wins less because fixed per-call overhead dominates,
            # which is the shape most robot utterances have — budget for ~2x, not
            # ~5x. Transcripts were read, not just timed: all six configurations
            # (fp32/cuda, fp32/cpu, int8/cpu on each line) returned byte-identical
            # text, stable across repeats. That check is not ceremony — sensevoice
            # fp16 on CUDA is fast, self-consistent, and silently returns an empty
            # transcript for some inputs. This model shows no such failure.
            #
            # Cold start on CUDA is ~2.1 s on jp5.11 (466 ms on jp6.1) against
            # ~290 ms on cpu; _warmup_adapter already absorbs that at load time.
            # The ~2 GB of RAM a CUDA context costs, ~1.4 GB of it unreturnable,
            # applies here as much as to any gpu entry — see README.
            "gpu": {"download": "asr_parakeet_en_gpu", "dtype": "fp32",
                    "dir": "/models/sherpa-onnx/parakeet-en-gpu"},
        },
    },
    "sensevoice-small": {
        "label": "SenseVoice Small (zh+en+ja+ko+yue)",
        "adapter": SherpaOnnxSenseVoiceAdapter,
        "devices": {
            "cpu": {"download": "asr_sensevoice", "dtype": "int8",
                    "dir": "/models/sherpa-onnx/sensevoice"},
            # fp16: 344 ms vs 416 ms for fp32 on CUDA, and half the size.
            #
            # KNOWN DEFECT, not fixed here: fp16 under the CUDA provider returns an
            # **empty** transcript for some inputs. Reproduced deterministically
            # (5/5) on the KWS bundle's own en_0.wav, 6.6 s of clear English at
            # 0.535 FS, while en_1.wav and all seven Chinese files decode
            # identically to cpu. Isolated to the provider, not the weights: the
            # same model.fp16.onnx on the *cpu* provider transcribes en_0
            # correctly. Present on both lines — onnxruntime-gpu 1.16.0 (jp5.11)
            # and 1.18.1 (jp6.1) — so it is not a property of either wheel.
            #
            # An earlier comment here claimed fp16 was "transcript-identical to
            # fp32 on both providers". It is not, and the failure mode is silent:
            # an empty transcript is indistinguishable from silence, so the
            # utterance is simply lost. Weigh that against the ~7x latency win
            # before turning `device: gpu` on for this model.
            "gpu": {"download": "asr_sensevoice_gpu", "dtype": "fp16",
                    "dir": "/models/sherpa-onnx/sensevoice-gpu"},
        },
    },
}

DEFAULT_ASR_MODEL = "sensevoice-small"

# Models that used to be in the registry, and what a card configured for one
# now gets instead.
#
# paraformer-zh-en / paraformer-offline / zipformer-en were dropped for
# accuracy, not for size or speed. The two bilingual paraformers are strictly
# worse than sensevoice-small on the same audio, and zipformer-en is
# LibriSpeech — 960 h of clean read speech, the wrong distribution for a
# microphone that always carries cooling-fan noise, which is exactly what
# parakeet-en was added for.
#
# This map is not optional politeness. A card's `asr_model` lives in
# agent-core's config DB on each robot, so an upgrade cannot rewrite it; a
# removed name that resolves to nothing makes `config` return an error and the
# card comes up `state: error` after the next restart, on every deployment that
# had picked one. Resolve instead, and say so in the log.
def _language_fields() -> dict[str, tuple[str, dict[str, str]]]:
    """`{config key: (model, options)}` for models that choose their own language.

    A model opts in with a `language` entry in its ASR_MODELS row; the options
    are its adapter's LANGUAGE_OPTIONS. Every other model recognizes in the
    card's shared `language`.
    """
    return {row["language"]["field"]: (name, row["adapter"].LANGUAGE_OPTIONS)
            for name, row in ASR_MODELS.items() if "language" in row}


def _insert_language_fields(tools: list[dict]) -> None:
    """Add one language field per such model to the asr configSchema.

    TOOLS is built before ASR_MODELS exists, so the fields are inserted here,
    directly after `asr_model`, where the form shows them.
    """
    fields = {
        row["language"]["field"]: {
            "type": "string", "title": row["language"]["title"],
            "oneOf": [{"const": value, "title": title}
                      for value, title in row["adapter"].LANGUAGE_OPTIONS.items()],
            "default": "auto", "scope": "shared",
            "x-show-when": {"asr_model": name},
        }
        for name, row in ASR_MODELS.items() if "language" in row
    }
    for tool in tools:
        props = tool.get("configSchema", {}).get("properties", {})
        if "asr_model" not in props:
            continue
        ordered = {}
        for key, value in props.items():
            ordered[key] = value
            if key == "asr_model":
                ordered.update(fields)
        props.clear()
        props.update(ordered)


_insert_language_fields(TOOLS)


REMOVED_ASR_MODELS = {
    "paraformer-zh-en":   "sensevoice-small",
    "paraformer-offline": "sensevoice-small",
    "zipformer-en":       "parakeet-en",
}


def resolve_asr_model(name: str) -> str:
    """Map a removed model name onto its replacement; pass others through."""
    replacement = REMOVED_ASR_MODELS.get(name)
    if replacement is None:
        return name
    log.warning(
        f"[asr] '{name}' was removed from the model registry (accuracy); "
        f"using '{replacement}' instead. Update the card to silence this."
    )
    return replacement


# Trigger modes. `vad` = transcribe everything; `asr_kws` = transcribe
# everything and gate on the *transcript* matching a wake word phonetically.
TRIGGER_MODES = ("vad", "asr_kws", "asr_kws_dialogue")
DEFAULT_TRIGGER_MODE = "asr_kws"
# The modes that match a wake word. `asr_kws_dialogue` is `asr_kws` plus a
# session after the wake word (or after the robot speaks) in which no wake word
# is needed — see plugins/asr_dialogue.py.
KWS_TRIGGER_MODES = ("asr_kws", "asr_kws_dialogue")
DIALOGUE_TRIGGER_MODE = "asr_kws_dialogue"

# `kws` ran a second sherpa KeywordSpotter on the raw audio, with its own
# zipformer bundle and its own `waiting_wake` state in the VAD worker. Removed:
# it was a whole extra model and gate to maintain for the same job `asr_kws`
# already does on text that has to be transcribed anyway.
#
# Same reasoning as REMOVED_ASR_MODELS — the value lives in each robot's own
# config DB and no upgrade can rewrite it. But this one degrades worse than a
# card error if left unmapped: an unrecognised `trigger_mode` falls through to
# `vad`, which is **always listening**. A robot that was wake-word gated would
# silently start responding to every utterance in the room. So it maps to
# `asr_kws`, and the wake word comes across with it.
REMOVED_TRIGGER_MODES = {"kws": "asr_kws"}


def _wake_word_from_kws_keywords(kws_cfg: dict) -> str:
    """Recover a plain-text wake word from a `kws`-mode keyword spec.

    KWS keywords are written as tokens plus an optional display form —
    ``"x iǎo f àn x iǎo f àn @小范小范"`` or
    ``"▁FA N C Y ▁RO B O T @FANCY_ROBOT"``. Only the part after ``@`` is real
    text; the tokens are for the spotter's lexicon and mean nothing to a
    phonemizer. Without a usable one, return '' and let the caller warn —
    guessing by stripping spaces out of the token side would produce a wake
    word nobody can say.
    """
    for raw in (kws_cfg.get('keywords') or []):
        _, sep, display = str(raw).partition('@')
        if sep and display.strip():
            return display.strip().replace('_', ' ')
    return ''


def _as_bool(value) -> bool:
    """Config booleans arrive as JSON bools from the dashboard, as strings from
    hand-written calls. `bool("false")` is True, hence this."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def resolve_trigger_mode(mode: str, kws_cfg: dict = None) -> str:
    """Map a removed trigger mode onto its replacement; pass others through.

    When `kws` becomes `asr_kws` and no `asr_kws_keyword` is configured, the
    old KWS wake word is carried over in place — otherwise asr_kws would find
    no keyword and fall back to `vad`, i.e. always-on.
    """
    replacement = REMOVED_TRIGGER_MODES.get(mode)
    if replacement is None:
        return mode
    if kws_cfg is not None and not kws_cfg.get('asr_kws_keyword'):
        carried = _wake_word_from_kws_keywords(kws_cfg)
        if carried:
            kws_cfg['asr_kws_keyword'] = carried
            log.warning(
                f"[asr] trigger_mode '{mode}' was removed; using '{replacement}' "
                f"with the wake word carried over from kws_keywords: '{carried}'"
            )
            return replacement
        log.error(
            f"[asr] trigger_mode '{mode}' was removed and no wake word could be "
            f"recovered from kws_keywords ({kws_cfg.get('keywords')!r}). "
            f"'{replacement}' with no keyword falls back to always-on VAD — set "
            f"asr_kws_keyword on this card."
        )
        return replacement
    log.warning(f"[asr] trigger_mode '{mode}' was removed; using '{replacement}'")
    return replacement


def asr_models_supporting(device: str) -> list[str]:
    """Model names whose registry entry has weights for this device."""
    return sorted(name for name, info in ASR_MODELS.items()
                  if device in info["devices"])


_REGISTRY_DIRS = {spec["dir"]
                  for info in ASR_MODELS.values()
                  for spec in info["devices"].values()}


def _usable_device(model_name: str, device: str) -> str:
    """The device `model_name` will really load on: the one asked for if it has
    weights there, else cpu, else the only device it has (Whisper is gpu-only)."""
    devices = ASR_MODELS.get(model_name, {}).get("devices", {})
    if not devices or device in devices:
        return device
    return "cpu" if "cpu" in devices else next(iter(devices))


def _model_dir_for(cfg: dict, spec: dict) -> str:
    """Honour an explicit `model_dir`, unless it is another entry's default.

    config.yaml ships a `model_dir` for the one bundle it was written for. Carrying
    that path over to a different model — or to the same model's other device —
    would download the wrong weights into it. Same intent as the pre-`device`
    guard, extended across devices.
    """
    requested = cfg.get('model_dir')
    if not requested or (requested in _REGISTRY_DIRS and requested != spec["dir"]):
        return spec["dir"]
    return requested


def _build_asr_adapter(cfg: dict, on_status=None) -> Optional[ASRAdapter]:
    """Build the configured adapter, optionally reporting progress.

    `on_status(text)` is called as the build moves between its two genuinely
    different waits — fetching ~100-800 MB of weights over the network, and
    loading them into memory (plus a warmup inference). Collapsing both into one
    "loading" made the dashboard say "Downloading model..." for the whole build,
    including the part where nothing was downloading, and it never said how far
    along the download was. Callers that don't care pass nothing.
    """
    from utils.onnx_provider import normalize_device

    def _status(text: str) -> None:
        if on_status is None:
            return
        try:
            on_status(text)
        except Exception as error:  # pragma: no cover - defensive
            log.debug(f"[asr] status callback failed: {error}")

    model_name = resolve_asr_model(cfg.get('asr_model', DEFAULT_ASR_MODEL))
    model_info = ASR_MODELS.get(model_name)
    if not model_info:
        log.warning(f"[asr] unknown model '{model_name}', falling back to "
                    f"{DEFAULT_ASR_MODEL}")
        model_name = DEFAULT_ASR_MODEL
        model_info = ASR_MODELS[model_name]

    device = normalize_device(cfg.get('device'), cfg.get('hw_provider'))
    if device not in model_info["devices"]:
        # Degrade rather than refuse to boot: a baked config.yaml asking for a
        # device this model has no verified weights for should still come up on
        # CPU. The `config` action validates up front and reports the error there,
        # where someone is watching.
        log.warning("[asr] model '%s' has no '%s' weights — it was either measured "
                    "slower there or never verified. Using %s. Models with %s "
                    "support: %s", model_name, device, _usable_device(model_name, device),
                    device, ", ".join(asr_models_supporting(device)) or "(none)")
        device = _usable_device(model_name, device)
    spec = model_info["devices"][device]

    model_dir = _model_dir_for(cfg, spec)
    if "download" in spec:
        _status(f"正在获取模型 '{model_name}' ({device}) …")
        # Same callback on both paths. The gpu bundles are the largest downloads in
        # the stack — parakeet's fp32 weights are 437 MB and took 81 s on an Orin —
        # and until this was threaded through, the gpu branch showed the static
        # "正在获取模型" line above for that entire time, which an operator reads as
        # hung. (Note this only fires while bytes are moving: an already-verified
        # bundle returns in ~2 s and the caller never sees a percentage.)
        from utils.model_progress import fetch_status
        _on_progress, _on_stage = fetch_status(
            None if on_status is None else _status, model_name)
        if device == "gpu":
            # Size/SHA256-pinned: these are the largest downloads in the stack.
            from utils.model_downloader import ensure_gpu_model
            ensure_gpu_model(spec["download"], model_dir, progress_cb=_on_progress)
        else:
            from utils.model_downloader import ensure_model
            # The cpu weights arrive as an archive, so this path has a second wait
            # after 100%: stage_cb is what stops the card freezing on the last
            # percentage while a 229 MB tarball unpacks.
            ensure_model(spec["download"], model_dir, progress_cb=_on_progress,
                         stage_cb=_on_stage)

    num_threads = int(cfg.get('num_threads', 2))
    _status(f"正在加载模型 '{model_name}' 到内存 …")
    adapter = model_info["adapter"](model_dir, device, num_threads)
    adapter.prepare(_status)
    if cfg.get('warmup', True):
        _status(f"正在预热模型 '{model_name}' …")
        _warmup_adapter(adapter, model_name, device)
    return adapter


def _silence_wav(seconds: float = 1.0) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b'\x00\x00' * int(SAMPLE_RATE * seconds))
    return buf.getvalue()


def _warmup_adapter(adapter: ASRAdapter, model_name: str, device: str) -> None:
    """Decode one second of silence so the first real utterance is not the one
    that pays initialisation.

    On CUDA the first inference measured 1777 ms against a 77 ms steady state —
    lazy kernel loading, cuDNN autotuning and the memory pool all land on it. That
    is precisely the utterance an operator notices, because it arrives right after
    the model finished loading. Warming up here moves the cost inside the `loading`
    window the dashboard is already showing.

    Best-effort: a model that cannot decode silence is not necessarily broken (and
    would fail loudly on the first real utterance anyway), so a failure here is
    logged and does not stop the plugin from coming up.
    """
    t0 = time.monotonic()
    try:
        adapter.transcribe(_silence_wav(), 'zh-CN')
    except Exception as error:  # noqa: BLE001
        log.warning("[asr] warmup of %s on %s failed: %s", model_name, device, error)
        return
    log.info("[asr] warmup: %s on %s took %.0f ms", model_name, device,
             (time.monotonic() - t0) * 1000)


# ── VAD Worker Process ────────────────────────────────────────────────────────

def _vad_worker(pcm_q: multiprocessing.Queue, result_q: multiprocessing.Queue,
                stop_evt: multiprocessing.Event,
                backend: str, threshold: float, silence_ms: int,
                save_vad_segments: bool = False, max_saved_segments: int = 1000,
                pre_roll_ms: int = 500, log_level: int = logging.INFO,
                heartbeat=None):
    """Runs in a child process — sherpa-onnx ONNX VAD.

    Pipeline: Audio → VAD → utterance output. Every completed utterance is
    emitted; wake-word gating is `asr_kws`, which lives downstream in
    `_worker_inner` and works on the *transcript*, not on the audio.

    There used to be a second gate here: a sherpa KeywordSpotter running on the
    raw audio (`trigger_mode: kws`), with its own model and its own
    `waiting_wake` state. It has been removed — see REMOVED_TRIGGER_MODES.
    """
    # A spawned child gets a fresh interpreter and does not inherit the parent's
    # sys.stdout object, so the atomic writer has to be reinstalled here.
    try:
        from utils import logsafe
        logsafe.install(check_fd=False)
    except Exception:
        pass

    # This runs in a spawned child, which has no handlers of its own — so
    # basicConfig is right here. The level comes from the parent rather than
    # being hardcoded to DEBUG: this is the per-audio-frame path, and a child
    # quietly logging at DEBUG while the parent is at INFO was the single
    # largest log-volume amplifier in the stack.
    logging.basicConfig(level=log_level, format='%(asctime)s [%(name)s] %(levelname)s %(message)s',
                        datefmt='%H:%M:%S')
    _log = logging.getLogger("asr.vad_worker")

    # ── Initialize VAD ──
    import sherpa_onnx
    from utils.model_downloader import ensure_model

    vad_model_dir = '/models/sherpa-onnx/vad'
    ensure_model("vad", vad_model_dir)
    vad_model_path = os.path.join(vad_model_dir, "silero_vad.onnx")

    vad_config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=vad_model_path,
            threshold=threshold,
            min_silence_duration=silence_ms / 1000.0,
            min_speech_duration=0.1,
            window_size=512,
            max_speech_duration=VAD_MAX_SPEECH_S,
        ),
        sample_rate=SAMPLE_RATE,
        num_threads=1,
        # CPU on purpose, even when the image has the CUDA-enabled wheel and ASR
        # runs on the GPU: silero VAD infers one 512-sample window at a time, so
        # a CUDA session pays a kernel launch plus a H2D/D2H copy per 32 ms of
        # audio for a model small enough to finish on one core. It would also
        # hold a second CUDA context in this child process. Only ASR, KWS and
        # hold a second CUDA context in this child process. Only ASR and the
        # sherpa TTS engine follow `device`.
        provider="cpu",
    )
    vad = sherpa_onnx.VoiceActivityDetector(
        vad_config, buffer_size_in_seconds=VAD_BUFFER_S)
    pre_roll_samples = max(0, int(SAMPLE_RATE * pre_roll_ms / 1000))
    silence_samples = max(0, int(SAMPLE_RATE * silence_ms / 1000))
    # One second past the longest segment the VAD can hand us, so pre_roll()
    # can still address the samples just before a maximum-length segment.
    pcm_history = PcmHistory(SAMPLE_RATE * (VAD_BUFFER_S + 1))
    capture_history = deque()
    _log.info(
        f"[vad-worker] sherpa-onnx VAD initialized (threshold={threshold}, "
        f"silence_ms={silence_ms}, pre_roll_ms={pre_roll_ms})"
    )

    speech_buf = b''
    start_ts = None
    end_ts = None
    utterance_pre_roll_bytes = 0
    utterance_capture_trusted = True
    _was_speaking = False  # Track speech onset for hook notification

    _log.info(f"[vad-worker] process started (pid={os.getpid()}, backend=sherpa_onnx)")
    audio_count = 0

    # VAD segment saving
    _VAD_SEG_DIR = '/models/vad_segments'

    def _save_segment_pcm(pcm_bytes):
        """Save raw PCM bytes as WAV."""
        try:
            _write_segment(pcm_bytes)
        except Exception:
            pass

    def _segment_path():
        """A path no existing segment occupies.

        The name carries wall-clock milliseconds, and _save_segment is called
        from inside the wake-wait drain loop — several segments get written
        back-to-back well within one millisecond, and wave.open(..., 'wb')
        truncates, so without a suffix the earlier audio is silently lost.
        """
        stamp = int(time.time() * 1000)
        path = os.path.join(_VAD_SEG_DIR, f"seg_{stamp}.wav")
        if not os.path.exists(path):
            return path
        for n in range(1, 1000):
            alt = os.path.join(_VAD_SEG_DIR, f"seg_{stamp}_{n}.wav")
            if not os.path.exists(alt):
                return alt
        return path

    def _enforce_retention():
        """Prune to max_saved_segments, counting what is on disk.

        The old gate was an in-process counter `>= max_saved_segments`, but it was
        initialised per VAD worker *process* — every ASR restart reset it to 0,
        so a robot that restarts ASR regularly never pruned at all (observed:
        5590 files with max_saved_segments=1000). Also filter the listing: it
        used to feed raw os.listdir() to os.remove(), which would delete any
        unrelated file that happened to live in this directory.
        """
        try:
            names = [f for f in os.listdir(_VAD_SEG_DIR)
                     if f.startswith('seg_') and f.endswith('.wav')]
        except OSError:
            return
        if len(names) <= max_saved_segments:
            return
        # Fixed-width 13-digit epoch-ms keeps ASCII order == chronological order
        # until year 2286, so a plain sort is correct here.
        names.sort()
        for old in names[:len(names) - max_saved_segments]:
            try:
                os.remove(os.path.join(_VAD_SEG_DIR, old))
            except OSError:
                pass

    def _write_segment(pcm_bytes):
        import wave as _wave
        os.makedirs(_VAD_SEG_DIR, exist_ok=True)
        with _wave.open(_segment_path(), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm_bytes)
        _enforce_retention()

    while not stop_evt.is_set():
        if heartbeat is not None:
            heartbeat.value = time.monotonic()
        try:
            audio_item = pcm_q.get(timeout=1)
            pcm, ts = audio_item[:2]
            capture_trusted = len(audio_item) <= 2 or bool(audio_item[2])
        except Exception:
            continue

        audio_count += 1
        if audio_count == 1:
            _log.info(f"[vad-worker] first audio chunk received! len={len(pcm)}")

        # Convert PCM bytes to float samples
        n = len(pcm) // 2
        if n < 160:
            continue
        import struct as _struct
        samples = _struct.unpack(f'<{n}h', pcm)
        float_samples = [s / 32768.0 for s in samples]

        # Feed VAD
        chunk_start = pcm_history.total_samples
        pcm_history.append(pcm[:n * 2])
        capture_history.append((chunk_start, pcm_history.total_samples, capture_trusted))
        while capture_history and capture_history[0][1] <= pcm_history.start_sample:
            capture_history.popleft()
        vad.accept_waveform(float_samples)

        # Detect speech onset → notify main thread for on_hearing hook
        _is_speaking = vad.is_speech_detected()
        if _is_speaking and not _was_speaking:
            result_q.put(("speech_start", ts, ts))
        _was_speaking = _is_speaking

        # Collect completed VAD segments.
        # The VAD only reports a segment after min_silence_duration of
        # trailing silence has elapsed, and that silence is not part of
        # seg.samples. A trusted capture stamp marks the first sample;
        # advance to the chunk end before rewinding the trailing silence.
        # Arrival-time fallback and legacy queue items retain their old anchor.
        # Rewind it, the same way
        # PcmHistory.pre_roll() rewinds by silence_samples to locate the
        # segment start in the sample domain.
        chunk_end_ts = ts + n / SAMPLE_RATE if len(audio_item) > 2 and capture_trusted else ts
        seg_end_ts = chunk_end_ts - silence_samples / SAMPLE_RATE
        while not vad.empty():
            seg = vad.front
            seg_pcm = _struct.pack(f'<{len(seg.samples)}h',
                                   *[int(max(-32768, min(32767, s * 32768))) for s in seg.samples])
            segment_start = getattr(seg, 'start', None)
            if segment_start is None:
                segment_start = max(0, pcm_history.total_samples - len(seg.samples) - silence_samples)
            segment_end = segment_start + len(seg.samples)
            # VAD reports speech after it has heard enough samples. Use the
            # completed segment's range so early speech counts too. The current
            # chunk anchors seg_end_ts, so its timestamp must also be trusted.
            utterance_capture_trusted &= capture_trusted and bool(capture_history) and (
                capture_history[0][0] <= segment_start and
                capture_history[-1][1] >= segment_end and
                all(trusted for begin, end, trusted in capture_history
                    if begin < segment_end and end > segment_start))
            # `is None`, not falsy: a legitimate start_ts of 0.0 would
            # otherwise be re-stamped.
            if start_ts is None:
                pre_pcm = pcm_history.pre_roll(
                    getattr(seg, 'start', None),
                    len(seg.samples),
                    pre_roll_samples,
                    silence_samples,
                )
                start_ts = seg_end_ts - (len(pre_pcm) + len(seg_pcm)) / 2 / SAMPLE_RATE
                speech_buf = pre_pcm + seg_pcm
                # Per *utterance*, not per segment: pre-roll is only prepended to
                # the first segment of an utterance, and the later ones append to
                # the same buffer.
                utterance_pre_roll_bytes = len(pre_pcm)
            else:
                pre_pcm = b''
                speech_buf += seg_pcm
            end_ts = seg_end_ts
            vad.pop()

            # Output the segment as an utterance
            if len(speech_buf) > SAMPLE_RATE:  # >500ms
                _log.info(
                    f"[vad-worker] utterance complete, len={len(speech_buf)} bytes, "
                    f"pre_roll_bytes={len(pre_pcm)}"
                )
                if save_vad_segments:
                    _save_segment_pcm(speech_buf)
                # 第四项是这一段开头有多少字节是 pre-roll。对 ASR 它是有益的
                # （不吃字头），对声纹 embedding 它是污染：vad_pre_roll_ms 默认
                # 500，而一个 1.5 秒的段里 500 毫秒是静音或别人的尾音，占三分之
                # 一。消费侧用它把 pre-roll 剥掉再算 embedding，transcribe 仍然
                # 吃完整的 buffer。
                #
                # 必须从这里传出去：speech_buf 是 pre_pcm + seg_pcm 拼好的，
                # 父进程看不出边界在哪。不传的话，调 vad_pre_roll_ms 会改变声纹
                # 识别率，而没有人会想到去那里找。
                result_q.put((speech_buf,
                              seg_end_ts if start_ts is None else start_ts,
                              seg_end_ts if end_ts is None else end_ts,
                              utterance_pre_roll_bytes,
                              utterance_capture_trusted))
                speech_buf = b''
                start_ts = None
                end_ts = None
                utterance_pre_roll_bytes = 0
                utterance_capture_trusted = True

    _log.info("[vad-worker] process exiting")


# ── ROS2 Node ─────────────────────────────────────────────────────────────────

# The VAD worker beats at least once a second, audio or not. Silence is how a
# crash is noticed: a process that aborted is still "alive" until the kernel has
# finished dumping its core, which took 24 minutes on a U1 (2.4 GB via apport).
VAD_HEARTBEAT_LIMIT_S = 10.0
# The first restart is immediate; repeated ones back off up to this.
VAD_RESTART_MAX_DELAY_S = 60.0
# A worker that lasted this long clears the count of earlier failures.
VAD_HEALTHY_S = 60.0


class _ASRNode(Node):
    def __init__(self, input_topic: str, adapter: Optional[ASRAdapter], language: str,
                 vad_backend: str = 'sherpa_onnx', vad_threshold: float = SPEECH_THRESH, vad_silence_ms: int = 400,
                 kws_cfg: dict = None, node_suffix: str = '',
                 save_vad_segments: bool = False, max_saved_segments: int = 1000,
                 vad_pre_roll_ms: int = 500, speaker=None,
                 publish_background: bool = True,
                 emit_audio_tags: bool = True,
                 emit_emotion: bool = False, direction_topic: str = ''):
        node_name = f"asr_{node_suffix}" if node_suffix else "asr"
        super().__init__(node_name)
        self._input_topic  = input_topic
        self._direction_topic = direction_topic
        self._direction_sub = None
        self._direction_windows = deque(maxlen=DIRECTION_HISTORY_MAX_EVENTS)
        self._direction_lock = threading.Lock()
        self._output_topic = f"{input_topic}/asr"
        # 第二条输出：KWS 未触发的话语。独立 topic 而不是同一条带 priority 0，
        # 这样它在 ring buffer / raw_input_info / 画布上有自己的 source 和自己的
        # 节流桶，不和「对机器人说的话」混在一起。
        self._background_topic = f"{input_topic}/asr_background"
        self._adapter  = adapter
        self._language = language
        self.state     = "idle"
        self._sub      = None
        self._pub      = self.create_publisher(String, self._output_topic, _ASR_PUB_QOS)
        self._background_pub = self.create_publisher(
            String, self._background_topic, _ASR_PUB_QOS)
        # asr_kws_dialogue. The session lives on the node, not the worker, so a
        # config hot-reload (stop → sync → start) keeps an open session; what
        # closes it is spelled out in ASRPlugin (keyword / mode change, stop).
        self._control_topic = f"{self._output_topic}{DIALOGUE_CONTROL_SUFFIX}"
        self._robot_voice_topic = f"{input_topic}{ROBOT_VOICE_SUFFIX}"
        self._robot_voice_sub = None
        self._control_sub = None
        # Guards the session, the robot-voice history and the counters below.
        # Taken by the worker thread and by the executor threads running the
        # robot_voice / dialogue_control callbacks; held across the publish of
        # whatever the session decided, so utterances leave in the order they
        # were decided in.
        self._dialogue_lock = threading.Lock()
        self._dialogue = dialogue.DialogueSession()
        self._robot_voice = dialogue.RobotVoiceHistory()
        self._dialogue_mode = False
        self._robot_voice_msgs = 0
        self._robot_voice_last: Optional[dict] = None
        self._control_msgs = 0
        # The session's start/end transitions, newest last, for `info` and the
        # log. Not published: see DIALOGUE_CONTROL_SUFFIX.
        self._session_events: deque = deque(maxlen=20)
        # VAD runs in a separate process to avoid GIL contention
        self._vad_backend = vad_backend
        self._vad_threshold = vad_threshold
        self._vad_silence_ms = vad_silence_ms
        self._vad_pre_roll_ms = vad_pre_roll_ms
        # The SpeakerRecognitionPlugin, or None. Optional on purpose: an
        # utterance with no identity is a complete, publishable result, and ASR
        # must never fail or stall because voiceprints are unavailable.
        self._speaker = speaker
        # Whether to publish what the robot heard but was not addressed by.
        # The publisher itself is always created: creating it lazily would mean
        # a config flip could not take effect without restarting the node, and a
        # ROS publisher with no subscriber costs nothing.
        self._publish_background_enabled = bool(publish_background)
        # 情绪 / 音频事件 / 语种是否进 payload。关掉就回到以前的行为：只发 text。
        self._emit_audio_tags = bool(emit_audio_tags)
        # 情绪单独一个开关，默认关 —— 实测它是噪音，见 configSchema 里的说明。
        self._emit_emotion = bool(emit_emotion)
        self._kws_cfg = kws_cfg or {}
        self._save_vad_segments = save_vad_segments
        self._max_saved_segments = max_saved_segments
        self._pcm_queue: Optional[multiprocessing.Queue] = None
        self._utterance_queue: Optional[multiprocessing.Queue] = None
        self._vad_stop: Optional[multiprocessing.Event] = None
        self._vad_proc: Optional[multiprocessing.Process] = None
        self._vad_heartbeat = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._first_chunk_event = threading.Event()
        # Created here rather than in _start_inner so request_stop() can always
        # set it, and so the worker thread cannot reach it before it exists.
        self._worker_ready = threading.Event()
        # Serialises start/stop on this node. RLock because _start_inner calls
        # _teardown() while already holding it.
        self._lifecycle_lock = threading.RLock()
        self._audio_contract_warns: dict = {}

    def start(self) -> dict:
        with self._lifecycle_lock:
            # "starting" counts as taken: _start_inner blocks up to 15s waiting
            # for the first audio chunk, and a second start slipping in during
            # that window would build a second subscription and a second VAD
            # process on this same node.
            if self.state in ("running", "starting"):
                return self._status_dict()
            if not self._adapter:
                return {"state": "error", "message": "ASR adapter not configured"}
            try:
                return self._start_inner()
            except Exception as e:
                log.error(f"[asr] start failed: {e}", exc_info=True)
                self.state = "error"
                return {"state": "error", "message": str(e)}

    def _start_inner(self) -> dict:
        from audio_msgs.msg import AudioChunk
        # Belt and braces: never let a second subscription or VAD process exist
        # on one node. If the plugin-level guard ever regresses, this turns a
        # silent duplicate-pipeline leak into a logged restart.
        if (self._vad_proc is not None or self._sub is not None
                or (self._worker_thread is not None and self._worker_thread.is_alive())):
            log.warning(
                f"[asr] stale pipeline on {self._input_topic} "
                f"(vad_pid={getattr(self._vad_proc, 'pid', None)}, sub={self._sub is not None}) "
                f"— tearing down before restart"
            )
            self._teardown()
        log.info(f"[asr] subscribing to topic={self._input_topic}, publishing to={self._output_topic}")
        self._first_chunk_event = threading.Event()
        self._worker_ready = threading.Event()
        self._sub = self.create_subscription(AudioChunk, self._input_topic, self._audio_cb, _LOW_LAT_QOS)
        if self._direction_topic:
            self._direction_sub = self.create_subscription(
                String, self._direction_topic, self._direction_cb, _LOW_LAT_QOS)
        # Created once and left for destroy_node(), unlike the two above:
        # recreating a subscription on a node the executor is spinning can wedge
        # it (the callback never fires again while everything looks healthy),
        # and a config hot-reload does exactly stop → start. Only once the card
        # is first started in asr_kws_dialogue, so the other modes subscribe to
        # exactly what they did before.
        if (self._robot_voice_sub is None
                and self._kws_cfg.get('trigger_mode') == DIALOGUE_TRIGGER_MODE):
            self._robot_voice_sub = self.create_subscription(
                String, self._robot_voice_topic, self._robot_voice_cb, _ASR_EVENT_QOS)
        if self._control_sub is None and self._robot_voice_sub is not None:
            self._control_sub = self.create_subscription(
                String, self._control_topic, self._dialogue_control_cb, _ASR_CONTROL_QOS)
        self._start_pipeline()
        self.state = "starting"
        log.info("[asr] waiting for first audio chunk...")
        # Block until first audio chunk arrives or stop() cancels (timeout to avoid infinite hang)
        got_chunk = self._first_chunk_event.wait(timeout=10)
        if self._stop_event.is_set():
            self.state = "idle"
            return {"state": "idle"}
        if not got_chunk:
            log.warning("[asr] timeout waiting for first audio chunk (10s), starting anyway")
        # Wait for worker to finish initialization (IPA precompute etc.)
        self._worker_ready.wait(timeout=5)
        if self.state == "error":
            return {"state": "error", "message": "ASR worker failed to initialize (check logs)"}
        self.state = "running"
        threading.Thread(target=self._watch_vad, args=(self._stop_event,),
                         daemon=True, name="asr_vad_watch").start()
        log.info("[asr] started, receiving audio data")
        return self._status_dict()

    def _start_pipeline(self) -> None:
        """Start the VAD process, the transcription thread and their queues.

        Shared by start() and by _watch_vad(). The ROS subscription is not part
        of it: recreating one on a spinning node can wedge it.
        """
        # A fresh event, not .clear(): the previous worker thread still holds a
        # reference to the old one.
        self._stop_event = threading.Event()
        self._pcm_queue = multiprocessing.Queue(maxsize=1000)
        self._utterance_queue = multiprocessing.Queue(maxsize=100)
        self._vad_stop = multiprocessing.Event()
        # 0 until the worker enters its loop: loading the model does not count.
        self._vad_heartbeat = multiprocessing.Value('d', 0.0, lock=False)
        proc = multiprocessing.Process(
            target=_vad_worker,
            args=(self._pcm_queue, self._utterance_queue, self._vad_stop,
                  self._vad_backend, self._vad_threshold, self._vad_silence_ms,
                  self._save_vad_segments, self._max_saved_segments,
                  self._vad_pre_roll_ms, log.getEffectiveLevel(),
                  self._vad_heartbeat),
            daemon=True, name="vad_worker",
        )
        proc.start()
        self._vad_proc = proc
        log.info(f"[asr] VAD worker process started (pid={proc.pid})")
        # Transcription worker thread (reads from utterance_queue)
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def _vad_fault(self) -> Optional[str]:
        """Why the VAD worker needs replacing, or None. Call under _lifecycle_lock."""
        if self._vad_proc is None:
            return "is not running"
        if self._vad_proc.exitcode is not None:
            return f"died (exitcode={self._vad_proc.exitcode})"
        beat = self._vad_heartbeat.value
        silent = time.monotonic() - beat
        if beat and silent > VAD_HEARTBEAT_LIMIT_S:
            return f"has not responded for {silent:.0f}s"
        return None

    def _watch_vad(self, stop_event: threading.Event) -> None:
        """Replace the VAD worker whenever it dies or hangs, until stop().

        Never gives up: without it the robot looks healthy but hears nothing,
        and nobody is told. `state` is "error" for as long as it is down.
        """
        failures, started = 0, time.monotonic()
        while not stop_event.wait(1.0):
            with self._lifecycle_lock:
                if stop_event.is_set():
                    return
                fault = self._vad_fault()
                if fault:
                    self.state = "error"
            if not fault:
                if time.monotonic() - started >= VAD_HEALTHY_S:
                    failures = 0
                continue
            delay = min(VAD_RESTART_MAX_DELAY_S, 2.0 ** failures) if failures else 0.0
            failures += 1
            log.error(f"[asr] VAD worker {fault}; restart #{failures} in {delay:.0f}s")
            # Wait on the still-unset event, so a stop() during the back-off
            # ends the watch instead of being undone by the restart.
            if stop_event.wait(delay):
                return
            with self._lifecycle_lock:
                if stop_event.is_set():
                    return
                if self._vad_proc is not None and self._vad_proc.is_alive():
                    # Hung or still dumping core: only SIGKILL ends either.
                    self._vad_proc.kill()
                self._stop_pipeline()
                # Before the start: a worker thread that fails to initialise sets
                # "error" itself, and that must stick.
                self.state = "running"
                try:
                    self._start_pipeline()
                except Exception as e:
                    self.state = "error"
                    log.error(f"[asr] VAD worker restart failed: {e}", exc_info=True)
                stop_event, started = self._stop_event, time.monotonic()

    def request_stop(self) -> None:
        """Signal cancellation without blocking. Safe from any thread, idempotent.

        stop() must call this *before* taking _lifecycle_lock: _start_inner holds
        that lock for up to 15s waiting on the first audio chunk, and it can only
        honour a cancellation if _stop_event is already set by the time its wait
        returns. Blocking on the lock first would let start() sail through to
        "running" and leave a pipeline nobody asked for.
        """
        for event in (self._stop_event, self._first_chunk_event, self._worker_ready):
            try:
                event.set()
            except Exception:
                pass
        if self._vad_stop is not None:
            try:
                self._vad_stop.set()
            except Exception:
                pass

    def stop(self) -> dict:
        self.request_stop()
        with self._lifecycle_lock:
            self._teardown()
            self.state = "idle"
            return {"state": "idle"}

    def _teardown(self) -> None:
        """Release every handle this node owns. Idempotent."""
        # Stop subscription first to prevent new audio_cb calls
        if self._sub:
            try:
                self.destroy_subscription(self._sub)
            except Exception:
                pass  # may already be invalid
            self._sub = None
        if self._direction_sub:
            self.destroy_subscription(self._direction_sub)
            self._direction_sub = None
        with self._direction_lock:
            self._direction_windows.clear()
        self._stop_pipeline()

    def _stop_pipeline(self) -> None:
        """Undo _start_pipeline(). Idempotent."""
        self.request_stop()
        # Cancel feeder threads immediately — avoids BrokenPipeError spam
        for q in (self._pcm_queue, self._utterance_queue):
            if q:
                try:
                    q.cancel_join_thread()
                    q.close()
                except Exception:
                    pass
        if self._vad_proc is not None:
            if self._vad_proc.is_alive():
                self._vad_proc.join(timeout=5)
                if self._vad_proc.is_alive():
                    log.warning(f"[asr] VAD worker pid={self._vad_proc.pid} ignored stop, terminating")
                    self._vad_proc.terminate()
                    self._vad_proc.join(timeout=2)
                    if self._vad_proc.is_alive():
                        # A worker wedged inside sherpa-onnx survives SIGTERM.
                        # main only sent terminate() and never joined, so such a
                        # worker leaked for the life of the container.
                        log.warning(f"[asr] VAD worker pid={self._vad_proc.pid} ignored SIGTERM, killing")
                        self._vad_proc.kill()
                        self._vad_proc.join(timeout=2)
            try:
                self._vad_proc.close()
            except Exception:
                pass
            self._vad_proc = None
        if self._worker_thread is not None:
            if self._worker_thread.is_alive():
                self._worker_thread.join(timeout=3)
            self._worker_thread = None
        self._pcm_queue = None
        self._utterance_queue = None
        self._vad_stop = None

    def _direction_cb(self, msg) -> None:
        try:
            data = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if (not isinstance(data, dict) or data.get('state') != 'fresh'
                or data.get('angle_convention') != DIRECTION_ANGLE_CONVENTION):
            return
        begin, end = data.get('audio_window_start_us'), data.get('audio_window_end_us')
        angle = data.get('angle_deg')
        if (type(angle) not in (int, float) or type(begin) is not int or type(end) is not int
                or begin < 1_000_000_000_000_000 or end <= begin
                or end - begin > 3_000_000 or not math.isfinite(angle)
                or not -180 < angle <= 180):
            return
        with self._direction_lock:
            self._direction_windows.append((angle, begin, end))
            while (self._direction_windows
                   and self._direction_windows[0][2] < end - DIRECTION_HISTORY_S * 1_000_000):
                self._direction_windows.popleft()

    def _audio_cb(self, msg):
        if self._stop_event.is_set():
            return
        # Signal first chunk arrival to unblock start()
        if not self._first_chunk_event.is_set():
            self._first_chunk_event.set()
        pcm = self._check_audio_contract(getattr(msg, 'format', '') or '', bytes(msg.data))
        if not pcm:
            return
        ts  = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if ts < 1e9:  # header.stamp not set by publisher
            ts = time.time()
        try:
            self._pcm_queue.put_nowait((pcm, ts, msg.header.stamp.sec >= 1_000_000_000))
        except Exception:
            pass  # drop if severely behind

    def _warn_audio_contract(self, key: str, detail: str) -> None:
        """Warn on the first violation of a kind, then every 500th one.

        A misbehaving mic driver publishes ~30 chunks/s, so an unthrottled
        warning would bury the log.
        """
        n = self._audio_contract_warns.get(key, 0) + 1
        self._audio_contract_warns[key] = n
        if n == 1 or n % 500 == 0:
            log.warning(f"[asr] audio contract violated on {self._input_topic}: {detail} "
                        f"(occurrence {n}) — see perception/README.md")

    def _check_audio_contract(self, fmt: str, pcm: bytes) -> bytes:
        """Validate the documented AudioChunk contract, return usable PCM.

        Only the 16-bit alignment is corrected: a chunk with an odd byte count
        makes the VAD worker's struct.unpack() raise, killing the subprocess and
        taking ASR to the error state. Format and chunk size are reported but
        left alone — undersized chunks are the most common cause of "ASR hears
        audio but never emits text", and dropping them here would change the
        behaviour of producers that work today.
        """
        if fmt not in _AUDIO_FORMAT_ALIASES:
            self._warn_audio_contract(
                'format', f"format={fmt!r}, expected {AUDIO_FORMAT!r}")

        if len(pcm) % 2:
            self._warn_audio_contract(
                'align', f"{len(pcm)} bytes is not 16-bit aligned, truncating")
            pcm = pcm[:len(pcm) // 2 * 2]

        if len(pcm) and len(pcm) < MIN_CHUNK_BYTES:
            self._warn_audio_contract(
                'size', f"{len(pcm)}-byte chunk is below the {MIN_CHUNK_BYTES}-byte "
                        f"minimum, VAD may never emit a segment")

        return pcm

    # ── 声纹：并发计算，带 timeout 的收集 ────────────────────────────────

    # 等声纹结果的上限。实测 p90 是 118-192 ms，所以 1 秒是 5-10 倍余量。
    # **裸 join 是不行的**：ASR 的发布路径今天不可能被声纹拖死，加了 join 之后就
    # 可能 —— 一次 compute() 卡住就等于 ASR 永久不再发任何东西。超时就不带身份
    # 发出去、打日志，让那个孤儿线程自己跑完（结果丢弃，短命线程不漏）。
    _IDENTIFY_TIMEOUT_S = 1.0

    def _start_identify(self, utterance: bytes, pre_roll_bytes: int):
        """在一个线程里开始算声纹，立刻返回句柄。拿不到 speaker 时返回 None。

        剥掉 pre-roll 再算：那 500 ms 对 ASR 有益（不吃字头），对一个 1.5 秒的段
        里的 embedding 是三分之一的污染。transcribe 仍然吃完整的 buffer。
        """
        speaker = self._speaker
        if speaker is None:
            return None
        pcm = utterance
        if 0 < pre_roll_bytes < len(utterance):
            pcm = utterance[pre_roll_bytes:]
        box: dict = {}

        def run() -> None:
            # 线程内兜底：异常不能让线程带着它死掉导致 box 永远空着而上面还在等
            # —— identify_pcm 自己已经不抛了，这一层是防它以后变。
            try:
                box['fields'] = speaker.identify_pcm(
                    pcm, source=self._input_topic)
            except Exception as error:  # noqa: BLE001
                log.debug(f"[asr] speaker identify raised: {error}")

        thread = threading.Thread(target=run, name='asr-speaker', daemon=True)
        thread.start()
        return thread, box

    def _collect_identity(self, handle) -> dict:
        """等那个线程，最多 _IDENTIFY_TIMEOUT_S，返回要合并进 payload 的字段。"""
        if handle is None:
            return {}
        thread, box = handle
        thread.join(timeout=self._IDENTIFY_TIMEOUT_S)
        if thread.is_alive():
            log.warning(
                f"[asr] speaker identify exceeded {self._IDENTIFY_TIMEOUT_S}s; "
                f"publishing without an identity")
            return {}
        fields = box.get('fields') or {}
        # speech_duration_s 是声纹侧的质量信息（够不够长、是不是多说话人都靠它
        # 解释），但 audio_duration_ms 已经在 payload 里，两个表达同一件事只会
        # 让 LLM 困惑。保留声纹自己的 key，丢掉重复的那个。
        fields.pop('speech_duration_s', None)
        return fields

    def _publish_background(self, text: str, start_ts, end_ts,
                           utterance: bytes, speaker_fields: dict,
                           audio_tags: Optional[dict] = None) -> None:
        """旁边听到、但没在跟机器人说的话。

        `priority: 0` 是路由的全部机制：`collector._extract_priority` 读 JSON 里
        的 priority **优先于**按 source 匹配，所以这条即使 source 里含 `asr`
        也会落进 bg buffer 而不是打断主 agent。

        `log_type: true` 是第二件必需的事。bg 管道原本只服务仪表读数，对它们
        「最新值取代旧值」是对的；对话不是读数，丢一条就永久丢了。这个标记让
        collector 对这条 source 改成追加并渲染全部条目，而不是 1 秒内替换、只给
        最后一条。没有它的话这条 topic 能发出去、看起来工作，而一场 30 秒的旁人
        对话到 subagent 面前只剩最后半句。

        永不抛：这条路径是附带收益，不能让它影响 ASR 的主输出。
        """
        if not self._publish_background_enabled:
            return
        try:
            payload = {
                "text": text,
                "background": True,
                "priority": 0,
                "log_type": True,
                "audio_start_ts": start_ts,
                "audio_end_ts": end_ts,
                "audio_duration_ms": int(len(utterance) / 32),
                **(speaker_fields or {}),
                # 旁边那个人的情绪和笑声/哭声，对后台 subagent 和前台一样是信息
                # —— 「谁在房间里、在干什么」这件事上甚至更是。
                **(audio_tags or {}),
            }
            message = String()
            message.data = json.dumps(payload, ensure_ascii=False)
            self._background_pub.publish(message)
            log.info(f"[asr] background {text!r}")
        except Exception as error:  # noqa: BLE001
            log.debug(f"[asr] publish background failed: {error}")

    # ── asr_kws_dialogue ─────────────────────────────────────────────────

    def _utterance_payload(self, text: str, start_ts, end_ts, utterance: bytes,
                           kws_triggered: bool, spans: list, direction_fields: dict,
                           speaker_fields: dict, audio_tags: dict) -> dict:
        """The `<asr>` payload every mode publishes. One construction, so the
        dialogue fields are *added to* it and never a second copy of it."""
        return {"text": text, "audio_start_ts": start_ts,
                "audio_end_ts": end_ts, "asr_complete_ts": time.time(),
                "audio_duration_ms": int(len(utterance) / 32),
                "text_length": len(text),
                "priority": 1,
                "kws_triggered": kws_triggered,
                "spans": spans,
                **direction_fields,
                # 空值不进来：plugins/speaker.py 只返回带信息的 key，
                # 所以这里直接合并。`"speaker_profile": {}` 这种东西
                # LLM 要为它付 token 而拿不到信息，还会让它以为「这个
                # 人有 profile，只是空的」。
                **speaker_fields,
                # 同一条规则：SenseVoice 判断不出情绪时这里什么都不加，
                # 而不是加一个 NEUTRAL —— 见 _UNINFORMATIVE_AUDIO_TAGS。
                **audio_tags}

    def _publish_json(self, publisher, payload: dict, what: str) -> None:
        try:
            message = String()
            message.data = json.dumps(payload, ensure_ascii=False)
            publisher.publish(message)
        except Exception as error:  # noqa: BLE001 - never take the worker down
            log.warning(f"[asr] publish {what} failed: {error}")

    def _dialogue_apply(self, actions: list) -> None:
        """Publish what the session decided. Caller holds `_dialogue_lock`."""
        for kind, item in actions:
            if kind == dialogue.ACTION_SESSION:
                self._session_events.append(dict(item))
                log.info(f"[asr] dialogue session {item['event']}: {item}")
            elif kind == dialogue.ACTION_WAKE_ONLY:
                payload = dict(item.get("payload") or {
                    "text": dialogue.WAKE_ONLY_TEXT, "priority": 1,
                    "kws_triggered": True, "wake_only": True})
                payload["session_id"] = item.get("session_id")
                payload["session_opened_by"] = item.get("opened_by")
                self._publish_json(self._pub, payload, "wake-only")
                log.info(f"[asr] wake word alone → {dialogue.WAKE_ONLY_TEXT}")

    def _dialogue_publish(self, text: str, wake: bool, start_ts, end_ts,
                          utterance: bytes, pre_roll_bytes: int, spans: list,
                          direction_fields: dict, speaker_fields: dict,
                          audio_tags: dict) -> bool:
        """Route one transcribed utterance through the session.

        `text` is what follows the wake word when `wake`, else the whole
        transcript. Returns False when the utterance is outside any session —
        the caller then sends it to asr_background exactly as asr_kws does.
        """
        # Pre-roll stripped: "did the person start talking within the grace"
        # is about the speech, not the 500 ms of room tone VAD prepends.
        speech_start = start_ts + pre_roll_bytes / 2 / SAMPLE_RATE
        wake_only = wake and not text.strip()
        with self._dialogue_lock:
            robot_speaking = self._robot_voice.overlaps(speech_start, end_ts)
            payload = self._utterance_payload(
                dialogue.WAKE_ONLY_TEXT if wake_only else text, start_ts, end_ts,
                utterance, wake, spans, direction_fields, speaker_fields, audio_tags)
            if wake_only:
                payload["wake_only"] = True
                payload["robot_speaking"] = robot_speaking
            outcome = self._dialogue.on_utterance(
                start_ts, end_ts, wake=wake, wake_only=wake_only,
                speech_start=speech_start, payload=payload if wake_only else None)
            self._dialogue_apply(outcome.actions)
            if outcome.route == dialogue.ROUTE_BACKGROUND:
                return False
            if outcome.route == dialogue.ROUTE_HOLD:
                log.info(f"[asr] wake word alone, waiting "
                         f"{int(self._dialogue.wake_grace_s * 1000)} ms for the rest")
                return True
            if outcome.route == dialogue.ROUTE_WAKE:
                payload["kws_triggered"] = True
                merged = (outcome.merged or {}).get("payload") or {}
                # Followed a bare wake word: the wake's own direction is the
                # one that says where the person is.
                for key, value in merged.items():
                    if key.startswith("speaker_direction") and key not in payload:
                        payload[key] = value
            payload["session_id"] = outcome.session_id
            payload["session_opened_by"] = outcome.opened_by
            payload["robot_speaking"] = robot_speaking
            if outcome.route == dialogue.ROUTE_DIALOGUE:
                payload["dialogue"] = True
                payload["kws_triggered"] = False
                payload["priority"] = 1
            self._publish_json(self._pub, payload, "dialogue utterance")
        log.info(f"[asr] {outcome.route} [{outcome.session_id}] {payload['text']!r}")
        return True

    def _utterance_queue_drained(self) -> bool:
        try:
            return self._utterance_queue.empty()
        except Exception:  # noqa: BLE001 - a closed queue: nothing is waiting
            return True

    def _dialogue_tick(self) -> None:
        with self._dialogue_lock:
            self._dialogue_apply(self._dialogue.tick(time.time()))

    def _dialogue_wait_s(self) -> float:
        """How long the worker may block on its queue before the next tick is due."""
        with self._dialogue_lock:
            due = self._dialogue.next_due()
        if due is None:
            return 1.0
        return max(0.05, min(1.0, due - time.time()))

    def _robot_voice_cb(self, msg) -> None:
        try:
            data = json.loads(msg.data)
            speech = data["speech"]
            t = float(data["t"])
        except (ValueError, TypeError, KeyError):
            return
        if not isinstance(speech, bool) or not math.isfinite(t):
            return
        with self._dialogue_lock:
            self._robot_voice_msgs += 1
            self._robot_voice_last = {"speech": speech, "t": t}
            self._robot_voice.add(speech, t)
            if self._dialogue_mode:
                self._dialogue_apply(
                    self._dialogue.on_robot_voice(speech, t, time.time()))

    def _dialogue_control_cb(self, msg) -> None:
        try:
            data = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict) or data.get("op") != "end":
            return
        session_id = data.get("session_id") or None
        with self._dialogue_lock:
            self._control_msgs += 1
            if self._dialogue_mode:
                self._dialogue_apply(self._dialogue.end(
                    "control", time.time(), session_id=session_id))

    def dialogue_end(self, reason: str) -> None:
        """Close an open session (config / stop). Safe from any thread; never raises.

        Also stops feeding the session until a worker starts again in this
        mode: otherwise a robot_voice callback landing between this close and
        the restart that applies the new config would open a session under
        the old one, which nothing would ever tick or close.
        """
        try:
            with self._dialogue_lock:
                self._dialogue_mode = False
                self._dialogue_apply(self._dialogue.end(reason, time.time()))
        except Exception as error:  # noqa: BLE001
            log.warning(f"[asr] closing the dialogue session failed: {error}")

    def dialogue_configure(self, kws_cfg: dict) -> None:
        with self._dialogue_lock:
            self._dialogue.configure(
                kws_cfg.get('dialogue_active_s'),
                kws_cfg.get('dialogue_open_on_robot_speech'),
                kws_cfg.get('dialogue_wake_grace_ms'))

    def dialogue_info(self) -> dict:
        with self._dialogue_lock:
            info = {"mode_active": self._dialogue_mode,
                    "robot_voice_topic": self._robot_voice_topic,
                    "robot_voice_messages": self._robot_voice_msgs,
                    "robot_voice_last": (dict(self._robot_voice_last)
                                         if self._robot_voice_last else None),
                    "recent_session_events": list(self._session_events),
                    "control_topic": self._control_topic,
                    "control_messages": self._control_msgs,
                    **self._dialogue.snapshot()}
        if not info["robot_voice_messages"]:
            info["robot_voice_note"] = (
                f"还没收到 {self._robot_voice_topic} 的消息：会话只按人声和唤醒词计时，"
                f"机器人说话既不会打开会话、也不会让会话保持。要它生效，把回声消除卡"
                f"接在 ASR 上游（麦克风 → 回声消除 → ASR）")
        return info

    def _worker(self):
        try:
            self._worker_inner()
        except Exception as e:
            log.error(f"[asr] worker fatal error: {e}", exc_info=True)
            self.state = "error"
            self._worker_ready.set()

    def _worker_inner(self):
        # Held locally: _watch_vad replaces both, and a thread still busy with
        # its last utterance must then finish and exit, not join the new pipeline.
        stop_event, utterances = self._stop_event, self._utterance_queue
        # Pre-compute keyword IPA if in asr_kws mode
        _kws_triggered = False  # track whether current utterance was KWS-triggered
        trigger_mode = resolve_trigger_mode(
            self._kws_cfg.get('trigger_mode', DEFAULT_TRIGGER_MODE), self._kws_cfg)
        keyword_ipa = None
        asr_kws_threshold = float(self._kws_cfg.get('asr_kws_threshold', 0.3))
        if trigger_mode in KWS_TRIGGER_MODES:
            kw_text = self._kws_cfg.get('asr_kws_keyword', '')
            if kw_text:
                keyword_ipa = _text_to_ipa(kw_text)
                log.info(f"[asr] {trigger_mode} mode: keyword='{kw_text}' ipa={keyword_ipa} threshold={asr_kws_threshold}")
            else:
                log.warning(f"[asr] {trigger_mode} mode but no keyword configured, falling back to vad mode")
                trigger_mode = 'vad'
        # asr_kws_dialogue: asr_kws plus a session in which no wake word is
        # needed. Without a keyword it degrades to vad like asr_kws, and so
        # stops being a dialogue mode too.
        in_dialogue = trigger_mode == DIALOGUE_TRIGGER_MODE
        with self._dialogue_lock:
            self._dialogue.configure(
                self._kws_cfg.get('dialogue_active_s'),
                self._kws_cfg.get('dialogue_open_on_robot_speech'),
                self._kws_cfg.get('dialogue_wake_grace_ms'))
            if in_dialogue and not self._dialogue_mode:
                # robot_voice kept arriving while the session was not fed.
                self._dialogue.sync_robot_voice(self._robot_voice.speaking, time.time())
            if not in_dialogue:
                # Nothing would tick a session left open in another mode.
                self._dialogue_apply(self._dialogue.end("config", time.time()))
            self._dialogue_mode = in_dialogue

        # Signal that worker init is complete
        self._worker_ready.set()

        while not stop_event.is_set():
            if in_dialogue and self._utterance_queue_drained():
                # Expiry and the wake-only grace must be noticed with nothing
                # said, so they are checked on every idle pass, and the queue
                # wait below is cut short when one falls due sooner than 1 s.
                # Only when idle: an utterance still queued behind a slow
                # transcription is judged by its own start time when it comes
                # out, and a tick run first would close the session it belongs
                # to (or flush the wake word it follows) on the wall clock.
                self._dialogue_tick()
            try:
                item = utterances.get(
                    timeout=self._dialogue_wait_s() if in_dialogue else 1)
                # Handle speech onset signal from VAD worker
                if len(item) >= 2 and item[0] == "speech_start":
                    if in_dialogue:
                        # Holds the session until this speech's utterance is
                        # transcribed and judged by its own start time.
                        with self._dialogue_lock:
                            self._dialogue.on_speech_start(float(item[1]))
                    try:
                        import urllib.request as _urllib_req
                        import json as _json_hook
                        _hook_req = _urllib_req.Request(
                            "https://localhost:15678/api/hooks/fire",
                            data=_json_hook.dumps({"hook": "on_hearing"}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST"
                        )
                        import ssl as _ssl
                        _ctx = _ssl.create_default_context()
                        _ctx.check_hostname = False
                        _ctx.verify_mode = _ssl.CERT_NONE
                        _urllib_req.urlopen(_hook_req, timeout=2, context=_ctx)
                    except Exception as _he:
                        log.debug(f"[asr] fire on_hearing failed: {_he}")
                    continue
                utterance, start_ts, end_ts = item[:3]
                # Fourth element since speaker recognition: how many leading
                # bytes are VAD pre-roll. Tolerate its absence so a mismatched
                # pair of worker/parent (a hot-copied file, a rolling restart)
                # degrades to "no pre-roll known" instead of raising.
                pre_roll_bytes = int(item[3]) if len(item) > 3 else 0
                trusted_audio = bool(item[4]) if len(item) > 4 else False
                with self._direction_lock:
                    windows = list(self._direction_windows)
            except Exception:
                continue
            try:
                wav   = _pcm16_to_wav(utterance)

                # 性能 span 记录
                _spans = []
                # 声纹和 transcribe **并发**，不是串行相加。实测（25 段真实语音
                # × 3 轮，串并交替以消掉负载漂移）：
                #
                #   ASR 单跑 p50   215 ms (jp5.11) / 232 ms (jp6.1)
                #   声纹单跑 p50    86 ms          / 102 ms
                #   串行           299 ms          / 334 ms
                #   并行           218 ms          / 239 ms   ← 净增 2-7 ms
                #
                # 并行只比 max(两者) 高 2-7 ms，即几乎完全重叠：sherpa 在推理里
                # 放了 GIL，6 核跑 2+2 线程在 vop/OCR/TTS 都在的情况下仍有余量。
                _identity = self._start_identify(utterance, pre_roll_bytes)
                _t0 = time.time()
                alignment = None
                aligned_transcribe = getattr(self._adapter, 'transcribe_aligned', None)
                if self._direction_topic and callable(aligned_transcribe):
                    text, _audio_tags, alignment = aligned_transcribe(
                        wav, self._language, self._emit_emotion)
                    if not self._emit_audio_tags:
                        _audio_tags = {}
                elif self._emit_audio_tags:
                    text, _audio_tags = self._adapter.transcribe_rich(
                        wav, self._language, self._emit_emotion)
                else:
                    text = self._adapter.transcribe(wav, self._language)
                    _audio_tags = {}
                _spans.append({"span": "asr_transcribe", "component": "perception",
                               "start_ts": _t0, "end_ts": time.time(),
                               "meta": {"audio_ms": int(len(utterance) / 32)}})
                # 收声纹结果。**必须在 kws 门之前**，而且分成两件事：
                #   - 记录在场（record_sighting，在 identify 内部做）：每段无条件；
                #   - 身份进 payload：只有实际 publish 的那条才附加。
                # trigger_mode 默认是 asr_kws，没有唤醒词的句子在下面直接
                # continue 且永不 publish。只挂在 publish 路径上的话，出现记录里
                # 就只有说过唤醒词的人，而「谁在房间里待过」这个能力基本是空的。
                # 额外成本为零：transcribe 本来也在门前对每段都跑。
                _speaker_fields = self._collect_identity(_identity)
                if not text.strip():
                    if in_dialogue:
                        with self._dialogue_lock:
                            self._dialogue.on_empty_utterance()
                    continue

                direction_fields = {}
                # ASR-based keyword spotting
                if trigger_mode in KWS_TRIGGER_MODES and keyword_ipa:
                    _t1 = time.time()
                    text_ipa, text_char_ends = _text_to_ipa(
                        text, with_positions=True)
                    _spans.append({"span": "kws_phonemize", "component": "perception",
                                   "start_ts": _t1, "end_ts": time.time(),
                                   "meta": {"text": text[:20]}})

                    _t2 = time.time()
                    matched, end_pos = _find_keyword_in_ipa(text_ipa, keyword_ipa, asr_kws_threshold)
                    _spans.append({"span": "kws_match", "component": "perception",
                                   "start_ts": _t2, "end_ts": time.time(),
                                   "meta": {"matched": matched}})

                    log.info(f"[asr] asr_kws: text='{text}' ipa={text_ipa} dist_matched={matched} end={end_pos}")
                    if not matched:
                        # 没有唤醒词 —— 不是对机器人说的，所以不进主 agent。但也
                        # 不是没有用：旁边说的话里有间接指令、和当前任务相关的
                        # 信息、值得记住的事实。发到独立 topic 上、标 priority 0，
                        # agent-core 的 collector 据此送后台 subagent（priority
                        # 字段优先于 source 匹配，见 collector._extract_priority）。
                        # asr_kws_dialogue: inside a session it is published
                        # to the main topic instead (dialogue: true).
                        if not (in_dialogue and self._dialogue_publish(
                                text, False, start_ts, end_ts, utterance,
                                pre_roll_bytes, _spans, {}, _speaker_fields,
                                _audio_tags)):
                            self._publish_background(text, start_ts, end_ts,
                                                    utterance, _speaker_fields,
                                                    _audio_tags)
                        continue
                    direction_fields = _wake_direction_fields(
                        text, text_char_ends, end_pos, len(keyword_ipa),
                        start_ts, pre_roll_bytes, windows,
                        bool(self._direction_topic), trusted_audio, alignment)
                    # Extract text after keyword
                    remaining = _text_after_phoneme(text, text_char_ends, end_pos)
                    log.info(f"[asr] asr_kws TRIGGERED: '{text}' → '{remaining}'")
                    if in_dialogue:
                        # Unlike asr_kws, a bare wake word is not dropped: it
                        # opens a session and, if nothing follows within the
                        # grace, is published as 【唤醒】.
                        self._dialogue_publish(
                            remaining, True, start_ts, end_ts, utterance,
                            pre_roll_bytes, _spans, direction_fields,
                            _speaker_fields, _audio_tags)
                        continue
                    _kws_triggered = True
                    if not remaining.strip():
                        continue
                    text = remaining

                _kws_was_triggered = _kws_triggered
                _kws_triggered = False
                self._kws_triggered = False
                result = self._utterance_payload(
                    text, start_ts, end_ts, utterance, _kws_was_triggered,
                    _spans, direction_fields, _speaker_fields, _audio_tags)
                msg = String(); msg.data = json.dumps(result, ensure_ascii=False)
                self._pub.publish(msg)
                log.info(f"[asr] {text!r}")
            except Exception as e:
                log.error(f"[asr] transcribe error: {e}", exc_info=True)

    def _status_dict(self) -> dict:
        return {
            "state":     self.state,
            "topic_in": _asr_topics_in(self._input_topic, self._direction_topic),
            "topic_out": _asr_topics_out(
                self._input_topic, self._publish_background_enabled),
        }


# ── Plugin ────────────────────────────────────────────────────────────────────

class ASRPlugin:
    PREFIX = "asr"

    def __init__(self, plugin_cfg: dict, executor, speaker=None):
        from utils.onnx_provider import normalize_device
        self._language     = plugin_cfg.get('language', 'zh-CN')
        # Per-model recognition language, keyed by its config field.
        self._model_languages = {}
        for field, (_, options) in _language_fields().items():
            value = plugin_cfg.get(field, 'auto')
            if value not in options:
                log.warning("[asr] unknown saved %s %r; using auto", field, value)
                value = 'auto'
            self._model_languages[field] = value
        self._asr_model    = plugin_cfg.get('asr_model', DEFAULT_ASR_MODEL)
        # Mirrors what _build_asr_adapter resolved, including its fall back to cpu
        # for a model with no weights for the requested device, so `info` and the
        # next `config` comparison report what is actually loaded.
        self._device       = normalize_device(plugin_cfg.get('device'),
                                             plugin_cfg.get('hw_provider'))
        self._device = _usable_device(self._asr_model, self._device)
        self._plugin_cfg   = plugin_cfg
        self._loading      = False
        self._load_error   = None
        # The (model, device) the loader thread should end up on. Written under
        # _nodes_lock by every config request; a request that lands mid-load
        # supersedes the one in flight rather than being dropped.
        self._load_target  = (self._asr_model, self._device)
        # start requests that arrived while a model was loading, by node key.
        # `start` answers those with `state: loading` rather than blocking for
        # the whole download, so the loader thread has to run them afterwards.
        self._pending_starts: dict[str, dict] = {}
        # What the current load is actually doing, for `info`/`start`/`config` to
        # report. One string, set from the loader thread and read from MCP worker
        # threads — a plain attribute assignment is atomic enough for that and
        # needs no lock.
        self._load_status  = ""
        self._adapter      = _build_asr_adapter(plugin_cfg)
        vad_cfg            = plugin_cfg.get('vad', {})
        self._vad_backend  = vad_cfg.get('model', 'sherpa_onnx') or 'sherpa_onnx'
        self._vad_threshold = float(vad_cfg.get('threshold', SPEECH_THRESH))
        self._vad_silence_ms = int(vad_cfg.get('silence_ms', 400))
        # Still called `kws` in config.yaml for continuity — it now carries only
        # the asr_kws settings (trigger_mode / asr_kws_keyword / threshold).
        self._kws_cfg      = plugin_cfg.get('kws', {})
        self._kws_cfg['trigger_mode'] = resolve_trigger_mode(
            self._kws_cfg.get('trigger_mode', DEFAULT_TRIGGER_MODE), self._kws_cfg)
        # On by default: the saved segments are the only way to audit what the VAD
        # actually handed the recogniser when a transcription looks wrong. Bounded
        # by _max_saved_segments — see _enforce_retention(), which unlike the
        # previous per-process counter actually prunes.
        self._publish_background_enabled = bool(
            plugin_cfg.get('publish_background', True))
        self._emit_audio_tags = bool(plugin_cfg.get('emit_audio_tags', True))
        self._emit_emotion = bool(plugin_cfg.get('emit_emotion', False))
        self._save_vad_segments = bool(plugin_cfg.get('save_vad_segments', True))
        self._max_saved_segments = int(plugin_cfg.get('max_saved_segments', 1000))
        self._vad_pre_roll_ms = int(vad_cfg.get('pre_roll_ms', 500))
        # plugins/speaker.SpeakerRecognitionPlugin, or None. main.py builds it
        # first and hands it over; see the comment there. Held as a plain
        # attribute rather than looked up: the identity is computed on the PCM
        # this plugin already has, which is below the ASR adapter, so it is
        # independent of which ASR model is loaded and survives a model switch.
        self._speaker = speaker
        self._nodes: dict[str, _ASRNode] = {}           # key = instance_id
        # main.py serves MCP over ThreadingHTTPServer, so start/stop/config can
        # run concurrently on this plugin. Guards read-modify-write of _nodes
        # only — never held across node.start()/stop() or a model load, because
        # start() blocks up to 15s and a stop queued behind it could no longer
        # cancel it. See perception/README.md § Plugin Concurrency.
        self._nodes_lock = threading.RLock()
        self._executor = executor
        log.info(f"[asr] plugin init: model={self._asr_model}, device={self._device}, "
                 f"vad={self._vad_backend}, threshold={self._vad_threshold}, "
                 f"silence_ms={self._vad_silence_ms}, pre_roll_ms={self._vad_pre_roll_ms}, "
                 f"trigger_mode={self._kws_cfg['trigger_mode']}")

    def get_tools(self) -> list:
        return TOOLS

    def _dispose_node(self, node: _ASRNode, key: str = "",
                      reason: str = "stop") -> dict:
        """Stop a node and release its ROS endpoints.

        An open dialogue session is closed first, while the publisher still
        exists, so agent-core is told why the session ended rather than left
        waiting for an end that never comes.

        Takes the node itself rather than a key: the caller unlinks it from
        _nodes first, and an already-orphaned node is by definition not in there.
        destroy_node() matters — without it the publisher and the ROS node name
        outlive the node object, so a later start on the same key collides with
        a still-registered ghost.
        """
        result = {"state": "idle"}
        node.dialogue_end(reason)
        try:
            result = node.stop()
        except Exception:
            log.error(f"[asr] node.stop() failed while disposing '{key}'", exc_info=True)
        try:
            self._executor.remove_node(node)
        except Exception as error:
            log.warning(f"[asr] failed to remove ROS node '{key}': {error}")
        try:
            node.destroy_node()
        except Exception as error:
            log.warning(f"[asr] failed to destroy ROS node '{key}': {error}")
        return result

    def _dialogue_mode_configured(self) -> bool:
        return self._kws_cfg.get('trigger_mode') == DIALOGUE_TRIGGER_MODE

    def _dialogue_fields(self, node: _ASRNode) -> dict:
        """`dialogue` block for info — only in asr_kws_dialogue, so other modes'
        info is what it was."""
        if not self._dialogue_mode_configured():
            return {}
        return {"dialogue": node.dialogue_info()}

    def _node_desc(self, node: _ASRNode) -> str:
        desc = "ASR service — converts audio/pcm-16k to text"
        if not self._dialogue_mode_configured():
            return desc
        info = node.dialogue_info()
        if not info.get("robot_voice_messages"):
            return (desc + "；唤醒后连续对话：没收到 robot_voice，只按人声计时"
                           "（回声消除卡要接在 ASR 上游）")
        if info.get("session_id"):
            return desc + f"；连续对话进行中（{info.get('opened_by')}）"
        return desc + "；唤醒后连续对话"

    def _recognition_language(self) -> str:
        own = ASR_MODELS.get(self._asr_model, {}).get("language")
        return self._model_languages[own["field"]] if own else self._language

    def _sync_cfg(self, node: _ASRNode) -> None:
        """Push current shared plugin config into an existing node."""
        node._adapter = self._adapter
        node._language = self._recognition_language()
        node._vad_backend = self._vad_backend
        node._vad_threshold = self._vad_threshold
        node._vad_silence_ms = self._vad_silence_ms
        node._vad_pre_roll_ms = self._vad_pre_roll_ms
        node._kws_cfg = self._kws_cfg
        node._save_vad_segments = self._save_vad_segments
        node._max_saved_segments = self._max_saved_segments
        # Live, no restart: the publisher exists either way, so the flag is the
        # only thing that has to change. `save_vad_segments` above is applied the
        # same way and for the same reason.
        node._publish_background_enabled = self._publish_background_enabled
        node._emit_audio_tags = self._emit_audio_tags
        node._emit_emotion = self._emit_emotion

    def _load_model_async(self, model_name: str):
        """Download and load ASR model in a background thread.

        The latest request wins. An in-flight load used to be a reason to drop
        the new one, which lost every switch made while a model was downloading:
        on Orin5 a `config {parakeet-en}` started the cpu download, the operator
        then picked gpu, and that second request updated `_device` but never
        reloaded — so the card came up on the cpu weights while both the plugin
        and the dashboard reported gpu. Instead the loader re-reads the target
        after each attempt and goes round again if it changed.
        """
        import threading
        def _do_load():
            while True:
                with self._nodes_lock:
                    model, device = self._load_target
                try:
                    log.info(f"[asr] downloading/loading model '{model}' ({device})...")
                    adapter = _build_asr_adapter(
                        {**self._plugin_cfg, 'asr_model': model, 'device': device},
                        on_status=lambda text: setattr(self, "_load_status", text))
                    error = None
                except Exception as e:
                    log.error(f"[asr] failed to load model '{model}': {e}", exc_info=True)
                    adapter, error = None, str(e)
                with self._nodes_lock:
                    if self._load_target != (model, device):
                        # Superseded while we were loading — drop this result,
                        # including its error, and load what was asked for last.
                        log.info("[asr] load of '%s' (%s) superseded by '%s' (%s)",
                                 model, device, *self._load_target)
                        if adapter is not None:
                            adapter.release()
                        continue
                    if adapter is not None:
                        self._adapter = adapter
                        self._plugin_cfg['asr_model'] = model
                        self._plugin_cfg['device'] = device
                        log.info(f"[asr] model '{model}' ready")
                    self._load_error = error
                    self._load_status = ""
                    self._loading = False
                    # Left in place, not popped: `info` reports a pending start
                    # as still loading, and the poller watching this card reads
                    # `idle` as "cancelled". Each is dropped once it has run.
                    deferred = list(self._pending_starts.items())
                break
            # Starts that arrived while the model was loading. `start` answered
            # them with `state: loading` instead of blocking, so running them is
            # now this thread's job — the caller only polls `info` and would
            # read a plugin that never started as a cancelled one.
            for key, start_args in deferred:
                try:
                    if error is None:
                        log.info("[asr] running the start deferred behind the load "
                                 "of '%s'", model)
                        self.dispatch("asr", start_args)
                except Exception as e:
                    log.error(f"[asr] deferred start failed: {e}", exc_info=True)
                finally:
                    with self._nodes_lock:
                        if self._pending_starts.get(key) is start_args:
                            del self._pending_starts[key]

        with self._nodes_lock:
            self._load_target = (model_name, self._device)
            if self._loading:
                log.info("[asr] load in flight; queueing '%s' (%s) as the new target",
                         model_name, self._device)
                return
            self._loading = True
            self._load_error = None
            self._load_status = f"正在准备模型 '{model_name}' …"
        threading.Thread(target=_do_load, daemon=True, name="asr_model_loader").start()

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action") if name == "asr" else name
        instance_id = args.get("instance_id", "")

        if action == "info":
            input_topic, direction_topic = _resolve_asr_inputs(args)
            # Report loading/error state at plugin level. A start that is still
            # queued behind the load counts as loading too: the caller polling
            # this reads anything else as final, and `idle` in that window would
            # be reported as a cancelled card moments before the node comes up.
            #
            # **These still report their topics.** The output topics are derived
            # from `input_topic`, which the caller just handed us — a loading
            # card knows perfectly well where it is going to publish. Returning
            # nothing here failed the *wiring* check rather than the card:
            # start-project resolves every connection from the upstream card's
            # info(), so on a cold model `asr -> decision_core` came back
            # 「连线缺少 topic」 and rolled the whole project back. Starting it a
            # second time worked, because by then the model was warm — which is
            # exactly the shape of bug that gets written off as a flake.
            if self._loading or self._pending_starts:
                return {
                    "name": "ASR", "manufacture": "Embodied", "model": self._asr_model,
                    "state": "loading",
                    "topic_in": _asr_topics_in(input_topic, direction_topic),
                    "topic_out": _asr_topics_out(
                        input_topic, self._publish_background_enabled),
                    "desc": self._load_status or f"正在加载模型 '{self._asr_model}' …",
                }
            if self._load_error:
                return {
                    "name": "ASR", "manufacture": "Embodied", "model": self._asr_model,
                    "state": "error",
                    "topic_in": _asr_topics_in(input_topic, direction_topic),
                    "topic_out": _asr_topics_out(
                        input_topic, self._publish_background_enabled),
                    "desc": f"Model load failed: {self._load_error}",
                }
            # Snapshot under the lock: info is a heartbeat probe and iterating
            # the live dict can raise "dictionary changed size" mid-start.
            with self._nodes_lock:
                node = self._nodes.get(instance_id) if instance_id else None
                nodes_snapshot = list(self._nodes.values())
            if instance_id and node is not None:
                return {
                    "name": "ASR", "manufacture": "Embodied", "model": "asr",
                    "state": node.state,
                    "topic_in": _asr_topics_in(node._input_topic, node._direction_topic),
                    "topic_out": _asr_topics_out(
                        node._input_topic, node._publish_background_enabled),
                    "desc": self._node_desc(node),
                    **self._dialogue_fields(node),
                }
            if instance_id:
                # Instance requested but not running — return inferred topics for this instance only.
                # Do NOT fall through to aggregate path (which would mix in other instances' topics).
                return {
                    "name": "ASR", "manufacture": "Embodied", "model": "asr",
                    "state": "idle",
                    "topic_in": _asr_topics_in(input_topic, direction_topic),
                    "topic_out": _asr_topics_out(
                        input_topic, self._publish_background_enabled),
                    "desc": "ASR service — converts audio/pcm-16k to text",
                }
            # Aggregate info for all instances (no instance_id = ping/overview only)
            if nodes_snapshot:
                topics_in = [port for n in nodes_snapshot
                             for port in _asr_topics_in(n._input_topic, n._direction_topic)]
                topics_out = [t for n in nodes_snapshot
                              for t in _asr_topics_out(
                                  n._input_topic, n._publish_background_enabled)]
                states = list(set(n.state for n in nodes_snapshot))
                state = "running" if "running" in states else states[0] if states else "idle"
            else:
                topics_in = _asr_topics_in(input_topic, direction_topic)
                topics_out = _asr_topics_out(
                    input_topic, self._publish_background_enabled)
                state = "idle"
            chosen = next((n for n in nodes_snapshot if n.state == "running"),
                          nodes_snapshot[0] if nodes_snapshot else None)
            return {
                "name": "ASR", "manufacture": "Embodied", "model": "asr",
                "state": state,
                "topic_in": topics_in,
                "topic_out": topics_out,
                "desc": (self._node_desc(chosen) if chosen is not None
                         else "ASR service — converts audio/pcm-16k to text"),
                **(self._dialogue_fields(chosen) if chosen is not None else {}),
            }

        elif action == "start":
            if self._loading:
                # Short grace wait, then hand back. A warm model is ready within
                # a second or two, and waiting for it keeps `start` synchronous
                # the way callers expect. A cold one takes minutes — blocking for
                # that pinned an MCP worker thread and, worse, left the operator
                # staring at a bare spinner: `state: loading` is what makes the
                # dashboard poll `info` and relay the download/load phase text,
                # and it could not do that while this call had not returned.
                #
                # Handing back means this start has to be remembered, not
                # dropped: the caller polls `info` and takes anything that is no
                # longer `loading` as the final answer, so a plugin that came
                # back idle would be read as "start cancelled".
                deadline = time.monotonic() + MODEL_LOAD_GRACE_S
                while self._loading:
                    if time.monotonic() > deadline:
                        with self._nodes_lock:
                            self._pending_starts[instance_id or
                                                 args.get("input_topic", "")] = dict(args)
                        return {"state": "loading", "asr_model": self._asr_model,
                                "message": (self._load_status or
                                            f"模型 '{self._asr_model}' 仍在加载")}
                    time.sleep(0.1)
            if self._load_error:
                return {"state": "error", "message": f"Model failed to load: {self._load_error}"}
            if not self._adapter:
                return {"state": "error", "message": "ASR model not loaded"}
            input_topic, direction_topic = _resolve_asr_inputs(args)
            if not input_topic:
                raise ValueError("input_topic is required")
            try:
                self._adapter.prepare()
            except Exception as error:
                log.error("[asr] %s failed to prepare: %s", self._asr_model, error, exc_info=True)
                return {"state": "error", "message": f"Model failed to start: {error}"}
            node_key = instance_id or input_topic
            # Atomic get-or-create. Two concurrent starts used to both pass a
            # bare `not in` check and each build an _ASRNode with the same ROS
            # node name; the dict kept only the last, orphaning a live node whose
            # subscription and VAD subprocess nothing could ever stop.
            with self._nodes_lock:
                node = self._nodes.get(node_key)
                if node is None:
                    node = _ASRNode(input_topic, self._adapter, self._recognition_language(),
                                    self._vad_backend, self._vad_threshold, self._vad_silence_ms,
                                    kws_cfg=self._kws_cfg,
                                    node_suffix=node_key.replace('/', '_').replace('-', '_'),
                                    save_vad_segments=self._save_vad_segments,
                                    max_saved_segments=self._max_saved_segments,
                                    vad_pre_roll_ms=self._vad_pre_roll_ms,
                                    speaker=self._speaker,
                                    publish_background=self._publish_background_enabled,
                                    emit_audio_tags=self._emit_audio_tags,
                                    emit_emotion=self._emit_emotion,
                                    direction_topic=direction_topic)
                    try:
                        self._executor.add_node(node)
                    except Exception:
                        node.destroy_node()
                        raise
                    self._nodes[node_key] = node
                else:
                    # Sync latest config into existing node before restart
                    self._sync_cfg(node)
                    if node._direction_topic != direction_topic:
                        node.stop()
                        node._direction_topic = direction_topic
            # Outside the lock on purpose: node.start() blocks up to 15s, and the
            # node is already registered, so a concurrent stop can find it, set
            # its _stop_event, and have start() roll itself back to idle.
            result = node.start()
            if result.get("state") == "error":
                with self._nodes_lock:
                    if self._nodes.get(node_key) is node:
                        del self._nodes[node_key]
                self._dispose_node(node, node_key)
            return result

        elif action == "stop":
            with self._nodes_lock:
                # A start deferred behind a model load has to be dropped here
                # too, or it fires minutes after the operator stopped the card.
                if instance_id:
                    keys = [instance_id] if instance_id in self._nodes else []
                    self._pending_starts.pop(instance_id, None)
                else:
                    # Stop all instances (backward compat / project stop)
                    keys = list(self._nodes.keys())
                    self._pending_starts.clear()
                nodes = [(k, self._nodes.pop(k)) for k in keys]
            # request_stop() before disposing: it is non-blocking and unblocks an
            # in-flight start() so _dispose_node does not sit behind it.
            for _, node in nodes:
                node.request_stop()
            result = {"state": "idle"}
            for key, node in nodes:
                result = self._dispose_node(node, key)
            with self._nodes_lock:
                idle = not self._nodes and not self._pending_starts
            if idle and self._adapter is not None:
                self._adapter.release()
            if instance_id:
                return result
            if keys:
                return {"state": "idle", "stopped_instances": keys}
            return {"state": "idle"}

        elif action == "config":
            cfg = {k: v for k, v in args.items() if k not in ('action', 'instance_id') and v is not None and v != ''}
            languages = {}
            for field, (_, options) in _language_fields().items():
                value = cfg.get(field, self._model_languages[field])
                if value not in options:
                    return {"status": "error", "asr_model": self._asr_model,
                            "message": f"Unknown {field} {value!r}; "
                                       f"available: {', '.join(options)}"}
                languages[field] = value
            self._model_languages.update(languages)
            self._plugin_cfg.update(languages)
            # Shared config update
            self._language = cfg.get('language', self._language)
            if 'vad_threshold' in cfg:
                self._vad_threshold = float(cfg['vad_threshold'])
            if 'vad_silence_ms' in cfg:
                self._vad_silence_ms = int(cfg['vad_silence_ms'])
            # kws_keywords is still read — not to run a KeywordSpotter, but so a
            # card submitting the old pair (trigger_mode: kws + kws_keywords)
            # has its wake word available for resolve_trigger_mode to carry over.
            # A session is opened by *this* wake word in *this* mode; change
            # either and it ends (reason "config"). Anything else in the form —
            # including the dialogue knobs — keeps it, applied live.
            dialogue_identity = (self._kws_cfg.get('trigger_mode'),
                                 self._kws_cfg.get('asr_kws_keyword'))
            if 'kws_keywords' in cfg:
                self._kws_cfg['keywords'] = [cfg['kws_keywords']]
            if 'trigger_mode' in cfg:
                self._kws_cfg['trigger_mode'] = resolve_trigger_mode(
                    cfg['trigger_mode'], self._kws_cfg)
            if 'asr_kws_keyword' in cfg:
                self._kws_cfg['asr_kws_keyword'] = cfg['asr_kws_keyword']
            if 'asr_kws_threshold' in cfg:
                self._kws_cfg['asr_kws_threshold'] = float(cfg['asr_kws_threshold'])
            if 'dialogue_active_s' in cfg:
                self._kws_cfg['dialogue_active_s'] = dialogue.clamp_active_s(
                    cfg['dialogue_active_s'])
            if 'dialogue_open_on_robot_speech' in cfg:
                self._kws_cfg['dialogue_open_on_robot_speech'] = _as_bool(
                    cfg['dialogue_open_on_robot_speech'])
            if 'dialogue_wake_grace_ms' in cfg:
                self._kws_cfg['dialogue_wake_grace_ms'] = dialogue.clamp_grace_ms(
                    cfg['dialogue_wake_grace_ms'])
            with self._nodes_lock:
                all_nodes = list(self._nodes.values())
            for node in all_nodes:
                # Live on every node, running or not; the hot-reload below
                # re-reads them as well.
                node.dialogue_configure(self._kws_cfg)
                if dialogue_identity != (self._kws_cfg.get('trigger_mode'),
                                         self._kws_cfg.get('asr_kws_keyword')):
                    node.dialogue_end("config")
            if 'publish_background' in cfg:
                self._publish_background_enabled = bool(cfg['publish_background'])
            if 'emit_audio_tags' in cfg:
                self._emit_audio_tags = bool(cfg['emit_audio_tags'])
            if 'emit_emotion' in cfg:
                self._emit_emotion = bool(cfg['emit_emotion'])
            if 'save_vad_segments' in cfg:
                self._save_vad_segments = bool(cfg['save_vad_segments'])
            if 'max_saved_segments' in cfg:
                self._max_saved_segments = int(cfg['max_saved_segments'])
            if 'vad_pre_roll_ms' in cfg:
                self._vad_pre_roll_ms = int(cfg['vad_pre_roll_ms'])
            # Model or device switch — either one changes which weights are loaded,
            # so both go through the same background reload. Validated together
            # because a request can change both at once, and whether a device is
            # allowed depends on the model.
            from utils.onnx_provider import normalize_device
            # Resolve before validating, so a card still holding a removed name
            # reconfigures onto the replacement instead of erroring out.
            new_model = resolve_asr_model(cfg.get('asr_model', self._asr_model))
            new_device = (normalize_device(cfg['device']) if 'device' in cfg
                          else self._device)
            if new_model not in ASR_MODELS:
                return {"status": "error", "asr_model": self._asr_model,
                        "message": f"Unknown asr_model '{new_model}'; "
                                   f"available: {', '.join(sorted(ASR_MODELS))}"}
            if new_device not in ASR_MODELS[new_model]["devices"]:
                # Two different situations reach here, and only one of them is a
                # user error.
                #
                # The device field is hidden by `x-show-when` for models with no
                # gpu weights, but the form still submits whatever was selected
                # last — so switching from a gpu-capable model to a cpu-only one
                # carries a stale `device: gpu` that nobody asked for. Rejecting
                # that is worse than useless: the dashboard issues `start`
                # regardless of the config result, so the card came up on the
                # OLD model while the operator believed they had switched.
                # Observed on Orin5: a parakeet-en request was rejected for
                # `device: gpu`, and the transcripts that followed were
                # sensevoice-small's.
                #
                # So: a device the caller did not touch degrades to cpu, loudly.
                # A device the caller explicitly asked for is still rejected —
                # a request for gpu that quietly runs on cpu is how a "GPU is not
                # faster" bug report gets written.
                device_requested = ('device' in cfg
                                    and normalize_device(cfg['device']) != self._device)
                if device_requested:
                    supported = asr_models_supporting(new_device)
                    return {"status": "error",
                            "asr_model": self._asr_model, "device": self._device,
                            "message": (
                                f"Model '{new_model}' has no '{new_device}' weights — it "
                                f"was either measured slower there or never verified. "
                                f"Models with {new_device} support: "
                                f"{', '.join(supported) or '(none)'}")}
                log.warning("[asr] model '%s' has no '%s' weights and the request did "
                            "not ask to change device — carrying over the previous "
                            "value would fail, so using %s.", new_model, new_device,
                            _usable_device(new_model, new_device))
                new_device = _usable_device(new_model, new_device)

            if (new_model, new_device) != (self._asr_model, self._device):
                # Stop all running nodes first
                with self._nodes_lock:
                    nodes = [(k, self._nodes.pop(k)) for k in list(self._nodes.keys())]
                for _, node in nodes:
                    node.request_stop()
                for key, node in nodes:
                    self._dispose_node(node, key, reason="config")
                if self._adapter is not None:
                    self._adapter.release()
                self._asr_model = new_model
                self._device = new_device
                self._plugin_cfg['device'] = new_device
                self._load_model_async(self._asr_model)
                return {"status": "loading", "asr_model": self._asr_model,
                        "device": self._device,
                        "message": self._load_status or
                                   f"正在切换到模型 '{self._asr_model}' ({self._device})"}
            # Hot-reload: stop running nodes, apply new config, restart automatically
            with self._nodes_lock:
                was_running = [(key, node) for key, node in self._nodes.items()
                               if node.state == "running"]
            for _, node in was_running:
                node.stop()
            # Sync updated config into nodes and restart
            for key, node in was_running:
                self._sync_cfg(node)
                node.start()
            if self._loading:
                # Nothing about the model changed, but one is still coming down
                # the wire. Reporting "configured" here ended the dashboard's
                # progress text mid-download and left it on a bare spinner.
                return {"status": "loading", "asr_model": self._asr_model,
                        "device": self._device,
                        "message": self._load_status or
                                   f"正在加载模型 '{self._asr_model}' ({self._device})"}
            return {"status": "configured", "asr_model": self._asr_model,
                    **self._model_languages}

        return None


# ── VAD test helper (called by /vad/test HTTP endpoint) ───────────────────────

def _vad_segment_sync(audio_bytes: bytes, model: str = 'silero',
                      threshold: float = 0.5, silence_ms: int = 800) -> list:
    """Run VAD on raw WAV bytes, return list of {start, end, wav} dicts."""
    import io, wave, struct, base64 as _b64, collections as _col

    SAMPLE_RATE = 16000
    USE_WEBRTC  = (model == 'webrtc')
    CHUNK_SAMPLES = 480 if USE_WEBRTC else 512
    CHUNK_BYTES   = CHUNK_SAMPLES * 2
    SILENCE_FRAMES = max(1, int(silence_ms / (1000 * CHUNK_SAMPLES / SAMPLE_RATE)))

    # Convert to WAV if needed via ffmpeg, then decode
    import subprocess as _sp
    try:
        with wave.open(io.BytesIO(audio_bytes)):
            pass  # already valid WAV
    except Exception:
        try:
            r = _sp.run(
                ['ffmpeg', '-i', 'pipe:0', '-ar', '16000', '-ac', '1', '-f', 'wav', 'pipe:1'],
                input=audio_bytes, capture_output=True, timeout=15,
            )
            if r.returncode == 0:
                audio_bytes = r.stdout
        except FileNotFoundError:
            pass  # no ffmpeg, try parsing as-is

    try:
        with wave.open(io.BytesIO(audio_bytes)) as wf:
            orig_rate = wf.getframerate()
            orig_ch   = wf.getnchannels()
            orig_sw   = wf.getsampwidth()
            pcm_raw   = wf.readframes(wf.getnframes())
    except Exception:
        raise ValueError('无法解析音频文件，请上传 WAV 格式（或安装 ffmpeg 支持其他格式）')

    n_samples = len(pcm_raw) // orig_sw
    if orig_sw == 2:
        samples = list(struct.unpack(f'<{n_samples}h', pcm_raw))
    elif orig_sw == 1:
        samples = [(b - 128) * 256 for b in pcm_raw]
    else:
        raise ValueError(f'不支持的采样位深: {orig_sw * 8}bit')

    if orig_ch > 1:
        samples = samples[::orig_ch]

    if orig_rate != SAMPLE_RATE:
        ratio   = SAMPLE_RATE / orig_rate
        new_len = int(len(samples) * ratio)
        resampled = []
        for i in range(new_len):
            pos = i / ratio
            lo  = int(pos)
            hi  = min(lo + 1, len(samples) - 1)
            resampled.append(int(samples[lo] + (samples[hi] - samples[lo]) * (pos - lo)))
        samples = resampled

    pcm16 = struct.pack(f'<{len(samples)}h', *samples)

    # Load VAD engine
    if USE_WEBRTC:
        import webrtcvad
        vad_engine = webrtcvad.Vad()
        vad_engine.set_mode(min(3, int(threshold * 4)))
        def is_speech(chunk):
            try: return vad_engine.is_speech(chunk, SAMPLE_RATE)
            except Exception: return False
    else:
        # Same Silero VAD the streaming worker uses, via sherpa-onnx's ONNX
        # runtime rather than the PyTorch `silero-vad` package — one model file,
        # one runtime, no torch on this path.
        import sherpa_onnx
        from utils.model_downloader import ensure_model

        vad_model_dir = '/models/sherpa-onnx/vad'
        ensure_model("vad", vad_model_dir)
        # min_silence_duration is deliberately short: the loop below owns
        # segmentation via SILENCE_FRAMES. Passing silence_ms here too would
        # make sherpa hold the segment open for silence_ms *before* the loop
        # starts counting its own, doubling every segment's trailing silence.
        vad_engine = sherpa_onnx.VoiceActivityDetector(
            sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=os.path.join(vad_model_dir, "silero_vad.onnx"),
                    threshold=threshold,
                    min_silence_duration=0.1,
                    min_speech_duration=0.1,
                    window_size=CHUNK_SAMPLES,
                    max_speech_duration=VAD_MAX_SPEECH_S,
                ),
                sample_rate=SAMPLE_RATE,
                num_threads=1,
                # CPU on purpose — same reasoning as the _vad_worker VAD above:
                # per-window inference is too small to amortise a CUDA session.
                provider="cpu",
            ),
            buffer_size_in_seconds=VAD_BUFFER_S,
        )

        def is_speech(chunk):
            n = len(chunk) // 2
            float_samples = [s / 32768.0 for s in struct.unpack(f'<{n}h', chunk)]
            vad_engine.accept_waveform(float_samples)
            return vad_engine.is_speech_detected()

    preroll: _col.deque = _col.deque(maxlen=8)
    state = 'idle'
    speech_buf = []
    silence_count = 0
    start_s = end_s = 0.0
    segments = []
    chunk_dur = CHUNK_BYTES / 2 / SAMPLE_RATE

    def _flush_segment():
        utterance = b''.join(speech_buf)
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE)
            wf.writeframes(utterance)
        segments.append({'start': round(start_s, 3), 'end': round(end_s, 3),
                         'wav': _b64.b64encode(buf.getvalue()).decode()})

    for i in range(0, len(pcm16), CHUNK_BYTES):
        chunk = pcm16[i:i + CHUNK_BYTES]
        if len(chunk) < CHUNK_BYTES:
            break
        ts = i / 2 / SAMPLE_RATE

        if state == 'idle':
            preroll.append(chunk)

        if is_speech(chunk):
            if state == 'idle':
                pr = list(preroll)
                speech_buf = pr[:-1]
                start_s = ts - chunk_dur * (len(pr) - 1)
                preroll.clear()
            state = 'speaking'
            silence_count = 0
            speech_buf.append(chunk)
            end_s = ts
        elif state == 'speaking':
            speech_buf.append(chunk)
            silence_count += 1
            end_s = ts
            if silence_count >= SILENCE_FRAMES:
                _flush_segment()
                speech_buf = []; silence_count = 0
                state = 'idle'; start_s = end_s = 0.0

    if state == 'speaking' and speech_buf:
        _flush_segment()

    return segments
