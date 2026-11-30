"""Receipt windows, command history, and immutable source-indexed exposure samples."""
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
import math
from threading import Lock
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class ReceiptDependency:
    acquisition_key: object
    received_ms: int
    received_tick_ms: int
    allowed_age_ms: int


@dataclass(frozen=True)
class WireWindow:
    obs_stamp_ms: int
    stamp_ms: int
    ttl_ms: int
    expires_ms: int
    expires_tick_ms: int


def legacy_wire_window(dependencies, *, now_ms, now_tick_ms, driver_age_ms,
                       admission_end_ms, admission_end_tick_ms, ttl_cap_ms, fixed_ends=()):
    """Intersect original receipt and plan budgets in both clocks at packet construction."""
    limits = (now_ms, now_tick_ms, driver_age_ms, admission_end_ms, admission_end_tick_ms, ttl_cap_ms)
    if any(type(v) is not int or v < 0 for v in limits):
        return None
    ttl = min(ttl_cap_ms, admission_end_ms - now_ms, admission_end_tick_ms - now_tick_ms)
    receipts = {}
    for dep in dependencies:
        if (type(dep.received_ms) is not int or not 0 < dep.received_ms <= now_ms
                or type(dep.received_tick_ms) is not int or not 0 <= dep.received_tick_ms <= now_tick_ms
                or type(dep.allowed_age_ms) is not int):
            return None
        age = min(driver_age_ms, dep.allowed_age_ms)
        original = receipts.get(dep.acquisition_key)
        receipt = dep.received_ms, dep.received_tick_ms, age
        if original is not None:
            receipt = tuple(min(a, b) for a, b in zip(original, receipt))
        receipts[dep.acquisition_key] = receipt
    for wall, tick, age in receipts.values():
        ttl = min(ttl, wall + age - now_ms, tick + age - now_tick_ms)
    for wall, tick in fixed_ends:
        if type(wall) is not int or type(tick) is not int:
            return None
        ttl = min(ttl, wall - now_ms, tick - now_tick_ms)
    if not receipts or ttl <= 0:
        return None
    return WireWindow(min(row[0] for row in receipts.values()), now_ms, ttl, now_ms + ttl, now_tick_ms + ttl)


@dataclass(frozen=True)
class MotionBounds:
    distance_m: float
    turn_rad: float
    unknown_ms: int


@dataclass(frozen=True)
class PublishedCommands:
    rows: tuple
    unknown_until_ms: int

    def bounds(self, start_ms, end_ms, *, max_linear, max_angular, braking=None):
        """Bound travel and accumulated turn without assuming a write was executed.

        Overlapping watchdog windows include every possible command. A braking
        tail, when supplied, retains its initial rate for the whole stop time.
        Uncovered or evicted intervals get the configured chassis speed bounds.
        """
        if end_ms < start_ms:
            raise ValueError("end precedes start")
        cutoff = self.unknown_until_ms
        if cutoff and braking is not None:
            cutoff += math.ceil(1000 * max(max_linear / braking[0], max_angular / braking[1]))
        starts = {}
        edges = {start_ms, end_ms}
        for stamp, twist, hold in self.rows:
            linear, angular = math.hypot(*twist[:2]), abs(twist[2])
            if braking is not None:
                hold += math.ceil(1000 * max(linear / braking[0], angular / braking[1]))
            first, last = max(start_ms, cutoff, stamp), min(end_ms, hold)
            if first < last:
                starts.setdefault(first, []).append((last, linear, angular))
                edges.update((first, last))
        linear_rates, yaw_rates = [], []
        distance = turn = 0.
        unknown = 0
        for first, last in pairwise(sorted(edges)):
            for until, linear, angular in starts.get(first, ()):
                heappush(linear_rates, (-linear, until))
                heappush(yaw_rates, (-angular, until))
            for rates in (linear_rates, yaw_rates):
                while rates and rates[0][1] <= first:
                    heappop(rates)
            dt = (last - first) / 1000
            if linear_rates:
                distance -= dt * linear_rates[0][0]
                turn -= dt * yaw_rates[0][0]
            else:
                distance += dt * max_linear
                turn += dt * max_angular
                unknown += last - first
        return MotionBounds(distance, turn, unknown)


class PublishedCommandHistory:
    def __init__(self, retain_ms=2500, max_commands=4096):
        if retain_ms <= 0 or max_commands <= 0:
            raise ValueError("positive history retention and capacity required")
        self._retain_ms = retain_ms
        self._capacity = max_commands
        self._rows = deque()
        self._unknown_until = 0
        self._lock = Lock()

    def record(self, stamp_ms, twist, hold_until_ms):
        if hold_until_ms < stamp_ms or len(twist) != 3 or not all(math.isfinite(v) for v in twist):
            raise ValueError("invalid published command or watchdog window")
        with self._lock:
            if self._rows and stamp_ms < self._rows[-1][0]:
                self._unknown_until = max(self._unknown_until, max(row[2] for row in self._rows))
                self._rows.clear()
            self._rows.append((stamp_ms, tuple(twist), hold_until_ms))
            cutoff = stamp_ms - self._retain_ms
            while self._rows and (len(self._rows) > self._capacity or self._rows[0][2] < cutoff):
                self._unknown_until = max(self._unknown_until, self._rows.popleft()[2])

    def snapshot(self):
        with self._lock:
            return PublishedCommands(tuple(self._rows), self._unknown_until)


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
