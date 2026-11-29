"""Immutable exposure samples and bounded lookup. Times here are source nanoseconds."""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class CompensatedObservation:
    """Measured registration for policy input; outgoing motion still needs a swept-space proof."""

    capture_ms: int
    reference_ms: int
    deadline_ms: int
    source_key: tuple
    revision: int
    capture_pose: object
    reference_pose: object
    shift_error: float = 0.
    turn_error: float = 0.


@dataclass(frozen=True, eq=False)
class FrozenSample(Mapping):
    _data: Mapping

    def __init__(self, values):
        object.__setattr__(self, "_data", MappingProxyType({key: _store(value) for key, value in values.items()}))

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        return _read(self._data[key])

    def __reduce__(self):
        return type(self), (dict(self),)

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class _ArrayValue:
    """Own only immutable bytes and layout. Each reader receives a private header."""

    pixels: bytes
    shape: tuple
    dtype: np.dtype

    @classmethod
    def capture(cls, value):
        owner = value
        while isinstance(owner, np.ndarray):
            owner = owner.base
        if not (isinstance(owner, bytes) and value.flags.c_contiguous and len(owner) == value.nbytes):
            owner = value.tobytes()
        return cls(owner, value.shape, value.dtype)

    def view(self):
        return np.frombuffer(self.pixels, dtype=self.dtype).reshape(self.shape)


def _store(value):
    if isinstance(value, FrozenSample):
        return value
    if isinstance(value, Mapping):
        return FrozenSample(value)
    if isinstance(value, np.ndarray):
        return _ArrayValue.capture(value)
    if isinstance(value, (list, tuple)):
        return tuple(_store(item) for item in value)
    return value


def _read(value):
    if isinstance(value, _ArrayValue):
        return value.view()
    if isinstance(value, tuple):
        return tuple(_read(item) for item in value)
    return value


def freeze(value):
    return _read(_store(value))


def _array_bytes(value):
    if isinstance(value, _ArrayValue):
        return len(value.pixels)
    if isinstance(value, FrozenSample):
        return sum(_array_bytes(item) for item in value._data.values())
    if isinstance(value, tuple):
        return sum(_array_bytes(item) for item in value)
    return 0


class DepthHistory:
    def __init__(self, *, retain_ms: int, max_frames: int | None = None, max_bytes: int = 64 * 1024**2):
        if retain_ms <= 0 or (max_frames is not None and max_frames <= 0) or max_bytes <= 0:
            raise ValueError("positive retention and capacity required")
        self.retain_ns = retain_ms * 10**6
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.bytes_used = 0
        self._frames = {}
        self._sizes = {}
        self._discarded = {}

    def add(self, depth: dict) -> None:
        key, ns = depth["source_key"], depth["source_stamp_ns"]
        if type(ns) is not int or ns <= self._discarded.get(key, 0) or (key, ns) in self._frames:
            return
        self._frames[key, ns] = freeze(depth)
        self._sizes[key, ns] = _array_bytes(self._frames[key, ns])
        self.bytes_used += self._sizes[key, ns]
        newest = max(stamp for source, stamp in self._frames if source == key)
        for index in tuple(self._frames):
            if index[0] == key and newest - index[1] > self.retain_ns:
                self._discard(index)
        self._limit()

    def _limit(self):
        while (self.bytes_used > self.max_bytes or
               self.max_frames is not None and len(self._frames) > self.max_frames):
            first_source = next(iter(self._frames))[0]
            oldest = min(i for i in self._frames if i[0] == first_source)
            self._discard(oldest)

    def _discard(self, index):
        source, ns = index
        self._discarded[source] = max(ns, self._discarded.get(source, 0))
        if len(self._discarded) > (self.max_frames or 64):
            del self._discarded[next(iter(self._discarded))]
        self.bytes_used -= self._sizes.pop(index)
        del self._frames[index]

    def expire(self, now_ms):
        for index, frame in tuple(self._frames.items()):
            receipt = frame.get("frame_id")
            if receipt is not None and (now_ms - receipt) * 10**6 > self.retain_ns:
                self._discard(index)

    def revise(self, old, replacement):
        index = old["source_key"], old["source_stamp_ns"]
        if self._frames.get(index) is old:
            self._frames[index] = freeze(replacement)
            size = _array_bytes(self._frames[index])
            self.bytes_used += size - self._sizes[index]
            self._sizes[index] = size
            self._limit()
            return self._frames.get(index)
        return None

    def newest_between(self, source_key, first_ns, last_ns):
        stamps = (ns for key, ns in self._frames if key == source_key and first_ns <= ns <= last_ns)
        newest = max(stamps, default=None)
        return self._frames.get((source_key, newest))

    def match(self, source_key: tuple, source_stamp_ns: int, *, max_delta_ns: int, after_ns: int = 0) -> Mapping | None:
        exact = self._frames.get((source_key, source_stamp_ns)) if source_stamp_ns > after_ns else None
        if exact is not None or max_delta_ns <= 0:
            return exact
        stamps = (ns for key, ns in self._frames if key == source_key and ns > after_ns and abs(ns - source_stamp_ns) <= max_delta_ns)
        closest = min(stamps, key=lambda ns: (abs(ns - source_stamp_ns), ns), default=None)
        return self._frames.get((source_key, closest))

    def clear(self) -> None:
        self._frames.clear()
        self._sizes.clear()
        self.bytes_used = 0
        self._discarded.clear()
