"""Immutable exposure samples and bounded lookup. Times here are source nanoseconds."""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True, eq=False)
class FrozenSample(Mapping):
    _data: Mapping

    def __init__(self, values):
        object.__setattr__(self, "_data", MappingProxyType({key: freeze(value) for key, value in values.items()}))

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        return self._data[key]

    def __reduce__(self):
        return type(self), (dict(self),)

    def __deepcopy__(self, memo):
        return self


def freeze(value):
    if isinstance(value, FrozenSample):
        return value
    if isinstance(value, Mapping):
        return FrozenSample(value)
    if isinstance(value, np.ndarray):
        owner = value
        while isinstance(owner, np.ndarray):
            owner = owner.base
        if isinstance(owner, bytes) and not value.flags.writeable:
            return value
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


class DepthHistory:
    def __init__(self, *, retain_ms: int, max_frames: int):
        if retain_ms <= 0 or max_frames <= 0:
            raise ValueError("positive retention and capacity required")
        self.retain_ns = retain_ms * 10**6
        self.max_frames = max_frames
        self._frames = {}
        self._discarded = {}

    def add(self, depth: dict) -> None:
        key, ns = depth["source_key"], depth["source_stamp_ns"]
        if type(ns) is not int or ns <= self._discarded.get(key, 0) or (key, ns) in self._frames:
            return
        self._frames[key, ns] = freeze(depth)
        newest = max(stamp for source, stamp in self._frames if source == key)
        for index in tuple(self._frames):
            if index[0] == key and newest - index[1] > self.retain_ns:
                self._discard(index)
        if len(self._frames) > self.max_frames:
            first_source = next(iter(self._frames))[0]
            oldest = min(i for i in self._frames if i[0] == first_source)
            self._discard(oldest)

    def _discard(self, index):
        source, ns = index
        self._discarded[source] = max(ns, self._discarded.get(source, 0))
        if len(self._discarded) > self.max_frames:
            del self._discarded[next(iter(self._discarded))]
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
            return self._frames[index]
        return None

    def match(self, source_key: tuple, source_stamp_ns: int, *, max_delta_ns: int) -> Mapping | None:
        exact = self._frames.get((source_key, source_stamp_ns))
        if exact is not None or max_delta_ns <= 0:
            return exact
        stamps = (ns for key, ns in self._frames if key == source_key and abs(ns - source_stamp_ns) <= max_delta_ns)
        closest = min(stamps, key=lambda ns: (abs(ns - source_stamp_ns), ns), default=None)
        return self._frames.get((source_key, closest))

    def clear(self) -> None:
        self._frames.clear()
        self._discarded.clear()
