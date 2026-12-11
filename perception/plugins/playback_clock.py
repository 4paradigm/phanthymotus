"""When this robot was audibly speaking — shared inside the perception process.

ASR's follow-up window needs it, for two questions:

- **When did the robot finish answering?** "You may reply without the wake word"
  only makes sense counted from the end of the robot's answer. An answer takes
  6–10 s on U1 (LLM plus speech), so a window counted from the person's question
  had to be long, and a long window let the room's chatter through (U1 front
  desk, 12-09).
- **Was the robot speaking while this was said?** Then it may be its own voice
  coming back through the microphone: U1 heard its own "刘简恺，您好" as a
  visitor saying "刘建凯，你好" and greeted back.

Two writers, both best-effort:

- `echo_cancellation`, from its reference stream — what actually reached the
  speaker, so the accurate one.
- `tts`, as it publishes frames. It runs ~1 s ahead of the speaker, so on its own
  it is approximate; it is what a robot without echo cancellation has.

Times are wall-clock seconds (`time.time()`), the clock ASR stamps utterances with.
"""

from __future__ import annotations

import threading
import time

# Spans closer than this are one stretch of speech (frame gaps, chunk jitter).
_JOIN_GAP_S = 0.5
# How much history to keep. Utterances are judged within seconds of being heard.
_KEEP_S = 120.0

_lock = threading.Lock()
_spans: list[list[float]] = []      # [start, end], ascending, non-overlapping


def mark(start: float, end: float | None = None) -> None:
    """Record that the robot was audible from `start` to `end` (wall clock)."""
    end = start if end is None else end
    if end < start:
        start, end = end, start
    with _lock:
        if _spans and start <= _spans[-1][1] + _JOIN_GAP_S:
            last = _spans[-1]
            last[0] = min(last[0], start)
            last[1] = max(last[1], end)
        else:
            _spans.append([start, end])
        horizon = end - _KEEP_S
        while _spans and _spans[0][1] < horizon:
            _spans.pop(0)


def overlaps(start: float, end: float, margin_s: float = 0.3) -> bool:
    """Was the robot audible at any point in [start - margin, end + margin]?"""
    with _lock:
        return any(s <= end + margin_s and e >= start - margin_s for s, e in _spans)


def last_end_before(t: float) -> float:
    """End of the latest stretch of speech that finished by `t`; 0.0 if none."""
    with _lock:
        ends = [e for _, e in _spans if e <= t]
    return max(ends, default=0.0)


def reset() -> None:
    """Forget everything (tests)."""
    with _lock:
        _spans.clear()


def now() -> float:
    return time.time()
