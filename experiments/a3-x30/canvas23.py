"""Canvas preview only. The ROS callbacks keep their original clocks and geometry."""
from dataclasses import replace
from collections import Counter, deque
import threading
import time

from .desk_timing import Budget21, ms, wait_for
from . import policy as policy

ROUTE = "/a3_016_verify/canvas22/cmd"
RGB = "/agibot_a3/camera_chest_front_d457_rgb"


def check_route(topic, desc):
    if not isinstance(desc, dict):
        return False
    rate = desc.get("rate") or {}
    limits = desc.get("limits") or {}
    return (isinstance(rate,dict) and isinstance(limits,dict)
            and topic == ROUTE and desc.get("dry_run") is True
            and rate.get("max_obs_age_ms") == 200 and rate.get("watchdog_ms") == 300
            and rate.get("expected_hz") == rate.get("max_hz") == 20
            and limits.get("upper") == [.2, 0, 0, 0, 0, 0]
            and limits.get("lower") == [-.2, 0, 0, 0, 0, 0])


class CanvasBudget(Budget21):
    def __init__(self):
        super().__init__()
        self.costs = deque(maxlen=32)

    def delay(self, now, stamps, elapsed, objects):
        wait = super().delay(now, stamps, elapsed, objects)
        if (wait <= 0 or not self.deadline or min(stamps)+200 <= self.deadline
                or max(now,self.earliest_wall)-min(stamps) >= 130):
            return wait
        # Reduce optional alignment after a slow decision. Never shorten
        # a mandatory refresh and never use a measured time as a new stamp.
        reserve = max(self.reserve_ms, min(50, max(self.costs, default=0)+10))
        return min(wait, max(0,self.deadline-now-reserve))


class ArrivalHold:
    """A near target cannot authorize forward motion again in the same preview."""
    def __init__(self):
        self.latched = False

    def filter(self, state, decision, limit, stamps, now):
        if decision.status in (policy.FAILED, policy.STUCK):
            return replace(decision, values=[0.0]*6) if any(decision.values or ()) else decision
        if not state.target:
            return decision
        close = decision.distance_m is not None and decision.distance_m <= limit
        arriving = decision.status == policy.ARRIVED
        if not self.latched and not close and not arriving:
            return decision
        if state.arrived and arriving and decision.values is None:
            return decision  # terminal tick after the zero command
        self.latched = True
        track = state.tracker.track
        fresh = stamps and all(0 < stamps[k] <= now < stamps[k] + 200
                               for k in ("objects_ms", "depth_ms"))
        if (arriving and close and fresh and track and track.observed
                and track.state == "confirmed" and track.range_known
                and not state.tracker.bearing_only_on_reused_depth
                and decision.values is not None and not any(decision.values)):
            return decision
        state.arrived = False
        return replace(decision, values=[0.0]*6, status=policy.BLIND,
                       reason="停车区保持零速，等待当前目标重新确认及原生到达判定")


class Canvas23:
    def __init__(self, nav):
        self.nav = nav
        self.clock = CanvasBudget()
        self.decode_lock = threading.Lock()
        self.pending = threading.Event()
        self.threads = []
        self.fault = ""
        self.source_lock = threading.Lock()
        self.last_input = [None,None]
        self.max_input = [0,0]
        self.reset()

    def cancel(self):
        # Called with the Navi lock. Do not reset the minimum write interval.
        self.hold = ArrivalHold()
        self.clock.deadline = None
        self.previous = None
        self.clock.wake.set()

    def reset(self):
        self.cancel()
        self.minimum = None
        self.counts = Counter()
        self.worst = None
        with self.source_lock:
            self.last_input = [None,None]
            self.max_input = [0,0]

    def prepare(self, channel, stamp):
        with self.source_lock:
            last = self.last_input[channel]
            if last is not None:
                self.max_input[channel] = max(self.max_input[channel], stamp-last)
            self.last_input[channel] = stamp
        self.clock.arrival(channel, stamp)
        if channel == 1:
            self.pending.set()
        self.clock.wake.set()

    def resolve(self):
        # The original decoder installs a result only if raw bytes still match.
        # Keep paired depth, optical calibration and stale-frame checks intact.
        with self.decode_lock:
            if not self.clock.closed.is_set():
                self.nav._decode_current_depth()

    def _decode(self):
        while not self.clock.closed.is_set():
            self.pending.wait()
            self.pending.clear()
            self.resolve()

    def _loop(self):
        c, n = self.clock, self.nav
        due = time.perf_counter_ns()
        while not c.closed.is_set():
            left = due - time.perf_counter_ns()
            if left > 0:
                wait_for(c.closed, left/1e9)
                continue
            start = time.perf_counter_ns()
            c.current = {"wake_late_ms": round(max(0,start-due)/1e6,3)}
            while not c.closed.is_set():
                c.wake.clear()
                with n._obs_lock:
                    depth = n._depth_ms
                    if n._depth_header_host_time and n._depth_source_ms:
                        depth = min(depth, n._depth_source_ms)
                    stamps = n._objects_ms, depth
                    objects = n._objects
                    c.depth_ready = n._depth_map is not None and n._depth_raw is None
                elapsed = (time.perf_counter_ns()-start)/1e6
                if (not c.deadline or n._state.pending_stop is not None
                        or not n._state.target or self.hold.latched):
                    break
                delay = c.delay(ms(), stamps, elapsed, objects)
                if delay <= 0:
                    break
                wait_for(c.wake, delay/1000)
            if c.closed.is_set():
                return
            begin = time.perf_counter_ns()
            c.current["frame_wait_ms"] = round((begin-start)/1e6,2)
            n._tick()
            c.costs.append(round((time.perf_counter_ns()-begin)/1e6))
            due = max(begin+50_000_000, c.earliest_ns-c.lead_ms*1_000_000)

    def start(self):
        n = self.nav
        if not (check_route(n._topic, n._descriptor) and n._config.max_obs_age_ms == 200
                and n._ttl_ms == 100 and n._rate_hz == 20 and n._timer is None
                and n._binding.get("objects") == RGB+"/objects"
                and n._binding.get("depth_map") == RGB+"/visual_depth"
                and not n._binding.get("depth_summary") and not self.threads):
            raise ValueError("X23 仅支持指定双路同源 RGB 画布预览及 20 Hz、200 ms 预览接收端")
        def guarded(fn):
            try:
                fn()
            except Exception as exc:
                self.fault = repr(exc)
                self.signal()
                with n._lock:
                    n._last_error = "X23 worker: "+self.fault
                    self.zero("worker_fault")
        self.pending.set()
        for fn in (self._decode, self._loop):
            worker = threading.Thread(target=guarded, args=(fn,), daemon=True,
                                      name="canvas23"+fn.__name__)
            worker.start()
            self.threads.append(worker)

    def signal(self):
        self.clock.closed.set()
        self.clock.wake.set()
        self.pending.set()

    def close(self):
        self.signal()
        for t in self.threads:
            if t is not threading.current_thread():
                t.join()

    def before_send(self, message):
        if not any(message["values"]):
            return None
        reason = self.clock.before_check()
        if reason or self.fault or self.clock.closed.is_set():
            return reason or "preview clock stopped"
        if (not check_route(self.nav._topic, self.nav._descriptor)
                or self.nav._config.max_obs_age_ms != 200 or message["ttl_ms"] != 100):
            return "preview descriptor changed"
        if self.hold.latched:
            return "arrival hold"
        return None

    def sent(self, msg, stamps):
        now = ms()
        previous = self.previous
        self.clock.emitted(msg)
        if not any(msg["values"]):
            self.previous = None
            self.counts["zero"] += 1
            return
        self.counts["nonzero"] += 1
        if previous:
            deadline, seq, source = previous
            left = deadline-now
            self.counts["intervals"] += 1
            if left <= 0:
                self.counts["gaps_"+source] += 1
            if self.minimum is None or left < self.minimum:
                self.minimum = left
                self.worst = [seq, msg["seq"], source, self.clock.current.get("frame_wait_ms")]
        source = "TTL"
        if msg["obs_stamp_ms"]+200 < msg["stamp_ms"]+msg["ttl_ms"]:
            source = "depth" if stamps["depth_ms"] < stamps["objects_ms"] else "objects"
        self.previous = self.clock.deadline, msg["seq"], source

    def describe(self):
        with self.source_lock:
            gaps = dict(zip(("objects","depth"), self.max_input))
        return dict(mode="canvas23-preview", hold=self.hold.latched,
                    fault=self.fault, min_sender_ms=self.minimum, worst=self.worst,
                    max_input_gap_ms=gaps, counts=dict(self.counts))
