"""Preview-only geometry reuse. Neither deadlines nor policy decisions are cached."""
from collections import deque
import hashlib
from pathlib import Path
import threading
import time
import weakref

from . import depth, policy
from .canvas24 import Canvas24, Budget24


class Budget26(Budget24):
    """Do not spend a whole remaining lease waiting for a second refresh."""
    def delay(self, now, stamps, elapsed, objects):
        wait = super().delay(now, stamps, elapsed, objects)
        if wait <= 0 or not self.deadline or elapsed < 10:
            return wait
        oldest = min(stamps)
        left = self.deadline - now
        age = max(now, self.earliest_wall) - oldest
        # Only a pair that advances the observation deadline substantially
        # can break the wait. Keep one 50 ms slot plus 15 ms headroom.
        # Never issue a repeat when the limiting frame hasn't advanced.
        if (0 < left <= 25 and wait >= left - 3 and 130 <= age <= 135
                and oldest + 200 - self.deadline >= 30):
            self.current["early_refresh"] = True
            return 0
        return wait


def map_policy():
    # This exact policy always uses the full map when present. An unknown
    # policy or a summary input retains the original band computation.
    try:
        raw = Path(policy.__file__).read_bytes().replace(b"\r\n", b"\n")
    except (TypeError, AttributeError, OSError):
        return False
    return hashlib.sha256(raw).hexdigest() == "a3b6e3c3ad48da09c8a3236ac5e6891d7086bb490ff0d0778b7d69a555b54b7a"


class Geometry:
    """One immutable frame per result. A busy producer never blocks a decision."""
    def __init__(self):
        self.cached = None
        self.lock = threading.Lock()
        self.hits = 0
        self.races = 0
        self.computations = 0

    def lookup(self, frame, key):
        result = self.cached
        if result and result[0]() is frame and result[1] == key:
            return result[2]

    def get(self, frame, key, compute, *, optional=False):
        result = self.lookup(frame, key)
        if result is not None:
            self.hits += 1
            return result
        # Background preparation is expendable. Never join an unbounded
        # worker on a missed deadline, even if its input is identical.
        if not self.lock.acquire(False):
            if optional:
                return None
            self.races += 1
            return compute()
        try:
            result = self.lookup(frame, key)
            if result is None:
                result = compute()
                self.computations += 1
                self.cached = weakref.ref(frame), key, result
            return result
        finally:
            self.lock.release()


class Canvas26(Canvas24):
    def __init__(self, nav):
        self.full_map = (map_policy() and not nav._binding.get("depth_summary")
                         and nav._binding.get("depth_map") is not None)
        self.corridors = Geometry()
        self.points = Geometry()
        super().__init__(nav)
        self.clock = Budget26()

    def reset(self):
        super().reset()
        self.recent = deque(maxlen=20)
        self.inputs = (deque(maxlen=20), deque(maxlen=20))

    def prepare(self, channel, stamp):
        super().prepare(channel, stamp)
        with self.source_lock:
            self.inputs[channel].append(stamp)

    def _loop(self):
        # Only this preview's decision thread opts in. The separate
        # DeskSession and all unbound depth calls follow their normal path.
        depth._projection.canvas26 = self
        try:
            super()._loop()
        finally:
            del depth._projection.canvas26

    def project(self, frame, fov, optional=False):
        def compute():
            points, _ = depth._project_obstacles(frame, fov)
            points.setflags(write=False)
            return points
        return self.points.get(frame, fov, compute, optional=optional)

    def clearance(self, frame, width, fov, reference, optional=False):
        return self.corridors.get(frame, (width, fov, reference),
            lambda: depth._corridor_uncached(frame, half_width_m=width,
                half_fov_rad=fov, reference_m=reference), optional=optional)

    def _prepare_projection(self):
        item = self._frame()
        if item is None:
            return
        frame, stamp, fov = item
        # Opposite order to the foreground, which asks for clearance first.
        points = self.project(frame, fov, optional=True)
        current = self._frame()
        if (points is None or not current or current[0] is not frame or current[1:] != item[1:]
                or self.pending.is_set() or self.clock.closed.is_set()):
            return
        self.prepared = weakref.ref(frame), stamp, fov, points
        config = self.nav._config
        self.clearance(frame, policy._keepout_m(config), fov, config.obstacle_stop_m, optional=True)

    def resolve(self):
        start = time.perf_counter_ns()
        super().resolve()
        elapsed = time.perf_counter_ns() - start
        cur = self.clock.current
        cur["resolve_ns"] = cur.get("resolve_ns", 0) + elapsed

    def sent(self, msg, stamps):
        stamps = stamps or {}
        previous = self.previous
        super().sent(msg, stamps)
        cur = self.clock.current
        self.recent.append(dict(seq=msg["seq"], t=msg["stamp_ms"],
            early_refresh=cur.get("early_refresh",False),
            objects=stamps.get("objects_ms"), depth=stamps.get("depth_ms"),
            snapshot=stamps.get("snapshot_ms"), previous_deadline=previous[0] if previous else None,
            wake_late_ms=cur.get("wake_late_ms"), wait_ms=cur.get("frame_wait_ms"),
            resolve_ms=round(cur.get("resolve_ns",0)/1e6,3),
            gate_ms=cur.get("output_wait_ms"), before_publish=stamps.get("before_publish"),
            published_ms=stamps.get("after_publish")))

    def describe(self):
        result = super().describe()
        if getattr(self,"park29",None) is not None:
            result["park29"]=self.park29.info()
        with self.source_lock:
            inputs = [list(q) for q in self.inputs]
        result.update(mode="canvas26-preview", full_map=self.full_map, recent_packets=list(self.recent),
                      input_ms=dict(zip(("objects", "depth"),inputs)),
                      geometry={name:dict(hits=g.hits, races=g.races, computed=g.computations)
                                for name,g in (("corridor",self.corridors),("projection",self.points))})
        return result
