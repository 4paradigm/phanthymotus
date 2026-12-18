"""Read-only A3 observation timing probe. No velocity publisher or driver start."""
import math
import json
import sys
import threading
import time
import urllib.request
import uuid
from collections import Counter
from bisect import bisect_right


def ms():
    return time.time_ns() // 1000000


from collections import deque


def _numbers(values, size):
    return (isinstance(values,(list,tuple)) and len(values)==size and
            all(type(v) in (int,float) and math.isfinite(v) for v in values))


def _same_desk(ref, item):
    x,y=ref["position"]
    u,v=item["position"]
    if abs(x-u)>.08 or abs(y-v)>.12:
        return False
    a,b,c,d=ref["bbox"]
    e,f,g,h=item["bbox"]
    area=max(0,min(c,g)-max(a,e))*max(0,min(d,h)-max(b,f))
    return area>0 and area>=.5*((c-a)*(d-b)+(g-e)*(h-f)-area)


class CenterDesk:
    """Bind to a fixed box after warm-up. Never switch to a different box."""
    def __init__(self):
        self.anchor=None
        self.recent=deque(maxlen=5)

    def bind(self):
        frames=list(self.recent)
        if len(frames)!=5 or not all(frames) or not all(_same_desk(frames[-1],v) for v in frames):
            raise RuntimeError("最近 5 帧正前方桌子不稳定，保持场景静止")
        self.anchor=frames[-1]
        return self.anchor

    def choose(self, desks):
        for o in desks:
            if (not _numbers(o.get("position"),2) or not _numbers(o.get("bbox"),4)
                    or any(abs(v)>1 for v in o["position"])):
                return None,"invalid"
            a,b,c,d=o["bbox"]
            if not (0<=a<c and 0<=b<d):
                return None,"invalid"
        center=[o for o in desks if abs(o["position"][0])<=.15]
        if len(center)!=1:
            return None,"ambiguous" if center else "missing"
        main=center[0]
        left,_,right,_=main["bbox"]
        for o in desks:
            if o is main:
                continue
            x=o["position"][0]
            # A second desk is allowed only well outside the central region
            # and fully disjoint horizontally on the corresponding side.
            if not ((x>=.50 and o["bbox"][0]>right) or (x<=-.50 and o["bbox"][2]<left)):
                return None,"ambiguous"
        if self.anchor is not None and not _same_desk(self.anchor,main):
            return None,"changed"
        return main,"side" if len(desks)>1 else "single"

    def select(self,payload):
        objects=payload.get("objects")
        valid=isinstance(objects,list) and all(isinstance(o,dict) for o in objects)
        if not valid:
            objects=[]
        desks=[o for o in objects if o.get("name")=="desk"]
        chosen,reason=self.choose(desks) if valid else (None,"invalid")
        self.recent.append(chosen)
        view=[o for o in objects if o.get("name")!="desk" or o is chosen]
        return dict(payload,objects=view,count=len(view),desk_gate=reason,desk_raw=len(desks))


def wait_for(event, seconds):
    if sys.platform != "win32":
        event.wait(seconds)
        return
    # Windows Event.wait can round the timeout to a coarse timer tick.
    # Use the high resolution sleep clock in the desktop integration test.
    end = time.perf_counter()+seconds
    while not event.is_set():
        left = end-time.perf_counter()
        if left<=0:
            return
        time.sleep(min(.002,left))


def wait_budget_ms(now, stamps, deadline, waited):
    # An estimate from these timestamps cannot extend the previous slot.
    # Wait at most one more tick, including all partial/duplicate callbacks.
    if (deadline is None or not all(stamps) or max(stamps) > now
            or min(stamps) + 200 > deadline):
        return 0
    return max(0, 50 - waited)


class ProbeClock:
    """One independent decision thread. Never catch up with a burst of ticks."""
    def __init__(self):
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.finishing = threading.Event()
        self.worker = None
        self.failure = None
        self.deadline = None
        self.current = {}

    def start(self, nav, sink_type):
        if (self.worker or type(nav._publisher) is not sink_type or nav._timer is not None
                or not nav.bound_session() or nav._rate_hz != 20
                or nav._ttl_ms != 100 or nav._config.max_obs_age_ms != 200):
            raise RuntimeError("仅允许内存预览，频率或时限不符")
        self.worker = threading.Thread(target=self._loop,args=(nav,sink_type),
                                       name="memory-20hz",daemon=True)
        self.worker.start()

    def close(self):
        self.closed.set()
        self.wake.set()
        if self.worker is not None:
            self.worker.join(timeout=3)
            if self.worker.is_alive():
                raise RuntimeError("内存时钟未退出")
        if self.failure:
            raise RuntimeError("内存时钟异常") from self.failure

    def emitted(self, message):
        if any(message["values"]):
            self.deadline = min(message["stamp_ms"]+message["ttl_ms"],
                                message["obs_stamp_ms"]+200)
        else:
            self.deadline = None

    def delay(self, now, stamps, elapsed, objects):
        return wait_budget_ms(now, stamps, self.deadline, elapsed)

    def _loop(self, nav, sink_type):
        try:
            due = time.perf_counter_ns()
            while not self.closed.is_set() and not self.finishing.is_set():
                left = due-time.perf_counter_ns()
                if left > 0:
                    wait_for(self.closed,left/1e9)
                    continue
                arrived = time.perf_counter_ns()
                waited = False
                plans = []
                while not self.closed.is_set():
                    # Clear before reading to avoid missing the notification
                    # between reading the two stamps and going to sleep.
                    self.wake.clear()
                    with nav._obs_lock:
                        stamps = nav._objects_ms, nav._depth_ms
                        self.depth_ready=nav._depth_map is not None and nav._depth_raw is None
                        objects = nav._objects
                    elapsed = (time.perf_counter_ns()-arrived)/1e6
                    delay = self.delay(time.time_ns()//1000000, stamps, elapsed, objects)
                    plans.append([round(elapsed,2),*stamps,round(delay,2)])
                    if not delay or nav._state.pending_stop is not None:
                        break
                    waited = True
                    wait_for(self.wake,delay/1000.)
                if self.closed.is_set() or self.finishing.is_set():
                    return
                if type(nav._publisher) is not sink_type or not nav._running:
                    raise RuntimeError("内存接收器已变化")
                begin = time.perf_counter_ns()
                self.current = dict(plans=plans,wake_late_ms=round((arrived-due)/1e6,3),
                                    frame_wait_ms=round((begin-arrived)/1e6,3) if waited else 0)
                self.current["prior_deadline_ms"]=self.deadline
                self.deadline = None
                cpu = time.thread_time_ns()
                nav._tick()
                self.current["thread_cpu_ms"] = round((time.thread_time_ns()-cpu)/1e6,3)
                self.current["tick_elapsed_ms"] = round((time.perf_counter_ns()-begin)/1e6,3)
                due = begin+50_000_000
                if getattr(self,"spaced",False):
                    # Rate-gate oversleep must not accumulate as message age.
                    # Move the next snapshot, never the original timestamp.
                    due = max(due,self.earliest_ns-self.lead_ms*1_000_000)
        except Exception as exc:
            self.failure = exc
            self.closed.set()

"""One-slot preparation of immutable geometry. Static, uncalibrated memory probe only."""
import threading
import time
import weakref


class DepthPrep:
    def __init__(self):
        self.changed = threading.Condition()
        self.pending = self.result = self.worker = None
        self.closed = False
        self.failed = None
        self.invalid = 0
        self.active = self.claimed = None

    def start(self, nav, depth, sink_type):
        if (self.worker or type(nav._publisher) is not sink_type
                or not nav.bound_session() or nav._timer is not None
                or nav._config.reactive_intrinsics is not None or nav._depth_mount_required):
            raise RuntimeError("仅适用胸前双流静态内存预览")
        self.depth = depth
        self.worker = threading.Thread(target=self._run,name="memory-depth",daemon=True)
        self.worker.start()

    def offer(self, nav):
        with nav._obs_lock:
            raw = nav._depth_raw
            if not isinstance(raw,bytes) or not raw or nav._paired_depth is not None:
                return
            with self.changed:
                if not self.closed:
                    self.pending = (raw,nav._depth_ms,nav._config.half_fov_rad)
                    self.changed.notify_all()

    def _run(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                self.active = self.pending
                raw,stamp,fov = self.active
                self.pending = None
            try:
                self._process(raw,stamp,fov)
            except self.depth.DepthError:
                # The original synchronous path handles invalid frames.
                with self.changed:
                    self.invalid += 1
                    self.changed.notify_all()
            except Exception as exc:
                self.failed = exc
                return
            finally:
                with self.changed:
                    self.active = self.claimed = None
                    self.changed.notify_all()

    def _process(self,raw,stamp,fov):
        start = time.perf_counter_ns()
        frame = self.depth.decode(raw)
        frame.setflags(write=False)
        bands = self.depth.nearest_by_band(frame)
        split = time.perf_counter_ns()
        partial = (raw,stamp,fov,frame,bands,None,(split-start)/1e6,0)
        with self.changed:
            if self.pending is not None or self.closed:
                return
            self.result = partial
            self.changed.notify_all()
            if self.claimed is self.active:
                return
        points,_ = self.depth._project_obstacles(frame,fov)
        points.setflags(write=False)
        with self.changed:
            self.result = (raw,stamp,fov,frame,bands,points,
                           (split-start)/1e6,(time.perf_counter_ns()-split)/1e6)
            self.changed.notify_all()
        self._prepared_frame(frame,fov)

    def _prepared_frame(self,frame,fov):
        pass

    def install(self, nav, event):
        # Never wait for unfinished computation or borrow a previous frame.
        # The callback owns all timestamps; only fill the ordinary decode cache.
        with nav._obs_lock:
            with self.changed:
                result = self.result
            if (result is None or nav._depth_raw is None or nav._depth_map is not None
                    or nav._paired_depth is not None or nav._depth_frames
                    or nav._config.reactive_intrinsics is not None or nav._depth_mount_required):
                return
            raw,stamp,fov,frame,bands,points,decode_ms,project_ms = result
            if nav._depth_raw is not raw or nav._depth_ms!=stamp or nav._config.half_fov_rad!=fov:
                return
            nav._depth_map = nav._view_depth_map = frame
            nav._depth_bands = dict(bands)
            nav._depth_raw = None
            if points is not None:
                # obstacle_samples checks identity, ownership, FOV, calibration,
                # body and goal-specific conditions, and returns a private copy.
                self.depth._projection.last = (weakref.ref(frame),fov,points)
            event.update(prepared="projection" if points is not None else "decode",
                         prepared_stamp=stamp,background_decode_ms=round(decode_ms,3),
                         background_projection_ms=round(project_ms,3))

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        if self.worker:
            self.worker.join(3)
            if self.worker.is_alive():
                raise RuntimeError("后台深度计算未退出")
        if self.failed:
            raise RuntimeError("后台深度计算异常") from self.failed

"""Static in-memory probe only. This code is loaded in the disposable probe process."""
import threading
import time
import weakref

if False:
    from .prepare import DepthPrep


class CorridorCache:
    """Cache only the unmodified corridor calculation on one immutable frame."""
    def __init__(self, original):
        self.original = original
        self.last = None
        self.local = threading.local()

    def __call__(self, depth_m, *, half_width_m, half_fov_rad, reference_m,
                 lateral_offset_m=0., intrinsics=None):
        args = dict(half_width_m=half_width_m, half_fov_rad=half_fov_rad,
                    reference_m=reference_m, lateral_offset_m=lateral_offset_m,
                    intrinsics=intrinsics)
        if (intrinsics is not None or lateral_offset_m != 0 or
                depth_m.flags.writeable or not depth_m.flags.owndata):
            return self.original(depth_m, **args)
        key = half_width_m, half_fov_rad, reference_m
        last = self.last
        if last and last[0]() is depth_m and last[1] == key:
            self.local.hits = getattr(self.local,"hits",0)+1
            return last[2]
        value = self.original(depth_m, **args)
        self.last = weakref.ref(depth_m),key,value
        return value


class SharedPrep(DepthPrep):
    shared = True
    wait_s = .008

    def start(self,nav,depth,sink_type):
        from plugins.navi import policy
        self.width = policy._keepout_m(nav._config)
        self.stop = nav._config.obstacle_stop_m
        cache = CorridorCache(depth.corridor)
        self.cache = cache
        super().start(nav,depth,sink_type)
        depth.corridor = cache

    def _prepared_frame(self,frame,fov):
        with self.changed:
            if self.pending or self.closed:
                return
        self.cache(frame,half_width_m=self.width,half_fov_rad=fov,reference_m=self.stop)

    def install(self,nav,event):
        # Do not sleep with the observation lock held. The original resolver
        # still validates the selected frame and handles any failed decode.
        with nav._obs_lock:
            raw,stamp = nav._depth_raw,nav._depth_ms
            fov = nav._config.half_fov_rad
        def matches(job):
            return job is not None and job[0] is raw and job[1]==stamp and job[2]==fov
        if raw and "share" not in event:
            with self.changed:
                if matches(self.pending):
                    self.pending = None
                    event["share"] = "foreground"
                elif matches(self.active) and not matches(self.result) and not self.pending:
                    self.claimed = job = self.active
                    start = time.perf_counter_ns()
                    self.changed.wait_for(lambda: self.active is not job or self.closed or
                                          self.pending is not None or matches(self.result), self.wait_s)
                    event["join_ms"] = round((time.perf_counter_ns()-start)/1e6,3)
                    event["share"] = ("ready" if matches(self.result) else
                                      "superseded" if self.pending else "fallback")
        super().install(nav,event)

    def hits(self):
        return getattr(self.cache.local,"hits",0)

    def close(self):
        try:
            super().close()
        finally:
            if hasattr(self,"depth") and self.depth.corridor is self.cache:
                self.depth.corridor = self.cache.original

"""Timing experiment for the static chair probe. Does not generate commands."""
if False:
    from .pacing import ProbeClock


def align_delay(now, stamps, deadline, waited):
    # No future data, no new validity. The real observation and message
    # timestamps are still assigned by Navi and checked at publication.
    if (deadline is None or deadline <= now or min(stamps) <= 0 or max(stamps)>now
            or waited >= 50 or waited < 0):
        return 0
    age = now - min(stamps)
    remaining = deadline - now
    gain = 200 - age - remaining
    if gain <= 0 or (age >= 125 and gain < 10):
        # A packet that extends coverage by less than a typical computation
        # can consume the next 50 ms slot. Re-evaluate on either callback.
        return max(0,min(50-waited,remaining))
    if 75 <= age < 95:
        # Centre an early decision near the 100 ms TTL / 200 ms age crossover.
        # Leave 45 ms for processing. Never sleep past the original expiry.
        return max(0,min(95-age,remaining-45,50-waited))
    return 0


class AlignClock(ProbeClock):
    aligned=True

    @staticmethod
    def target_error(values,snapshot_count,objects,observed):
        # This fixture is for exactly one stationary chair only. An empty
        # detection list still has a fresh message timestamp.
        if not any(values):
            return None
        entries=(objects or {}).get("objects") or []
        count=sum(isinstance(o,dict) and o.get("name")=='desk' for o in entries)
        if snapshot_count!=1 or count!=1:
            return "single target missing or ambiguous"
        if not observed:
            return "single target track not confirmed"
        return None

    def delay(self,now,stamps,elapsed,objects):
        entries=(objects or {}).get("objects") or []
        if sum(isinstance(o,dict) and o.get("name")=='desk' for o in entries)!=1:
            return 0
        return align_delay(now,stamps,self.deadline,elapsed)

"""Bounded, non-bursting output for the in-memory chair experiment only."""
import time
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

if False:
    from .align import AlignClock
    from .pacing import wait_for
    from .shared import SharedPrep


class SlotPrep(SharedPrep):
    # A fresh frame can take longer than 8 ms. Re-decoding it from scratch
    # after waiting those 8 ms doubles work on the slowest frames.
    # A superseding frame still wakes the waiter immediately.
    wait_s = .016

    def _run(self):
        # At most one immutable input frame in flight. Join both geometry
        # jobs before taking another frame, including at shutdown.
        with ThreadPoolExecutor(max_workers=2,thread_name_prefix="frame") as pool:
            self.pool=pool
            super()._run()

    def _process(self,raw,stamp,fov):
        start=time.perf_counter_ns()
        frame=self.depth.decode(raw)
        frame.setflags(write=False)
        with self.changed:
            if self.pending is not None or self.closed:
                return
        split=time.perf_counter_ns()
        projection=self.pool.submit(self.depth._project_obstacles,frame,fov)
        corridor=self.pool.submit(self._prepared_frame,frame,fov)
        bands=self.depth.nearest_by_band(frame)
        points,_=projection.result()
        corridor.result()
        points.setflags(write=False)
        with self.changed:
            if self.pending is not None or self.closed:
                return
            self.result=(raw,stamp,fov,frame,bands,points,
                         (split-start)/1e6,(time.perf_counter_ns()-split)/1e6)
            self.changed.notify_all()


def slot_delay(now, stamps, deadline, waited):
    if (deadline is None or deadline<=now or min(stamps)<=0 or max(stamps)>now
            or not 0<=waited<50):
        return 0
    age=now-min(stamps)
    remaining=deadline-now
    extension=200-age-remaining
    # Do not spend a full period on an observation that adds no coverage.
    # If TTL expires earlier than the observation, keep the chance to refresh
    # before the next 50 ms slot becomes too late.
    if extension<=0 or (age>=133 and extension<30):
        return min(remaining,50-waited)
    if 70<=age<99:
        # An intervening callback can replace the older feed while waiting.
        # Recompute from BOTH timestamps on each wake. Approach the crossover
        # (200 ms observation minus 100 ms TTL) only while the previous
        # packet still covers 10 ms transport and 12 ms local work.
        # If a new depth frame interrupts this wait, a cold projection
        # can consume most of the slack. Reserve 30 ms when this is likely.
        planned=max(0,min(99-age,remaining-22,50-waited))
        # With an older depth frame the *next* depth may land during
        # the wait. Budget a cold decode there too.
        if not 18<=now+planned-stamps[1]<65:
            return max(0,min(planned,remaining-30))
        return planned
    return 0


class SlotClock(AlignClock):
    spaced=True
    earliest_ns=0
    earliest_wall=0

    def __init__(self):
        super().__init__()
        self.history=(deque(maxlen=13),deque(maxlen=13))
        self.input_lock=threading.Lock()

    def arrival(self,channel,stamp):
        with self.input_lock:
            values=self.history[channel]
            if values and stamp<=values[-1]:
                values.clear()
            values.append(stamp)

    def regular(self,now):
        with self.input_lock:
            return all(len(s)==13 and 0<=now-s[-1]<=120 and
                       all(b-a<=120 for a,b in zip(s,list(s)[1:])) for s in self.history)

    def emitted(self,message):
        super().emitted(message)
        self.earliest_ns=time.perf_counter_ns()+50_000_000
        self.earliest_wall=time.time_ns()//1_000_000+50

    def before_check(self):
        # Serialize first. Check target, command and observation again after
        # the wait. A stop never calls this function. No re-stamping.
        start=time.perf_counter_ns()
        while not self.closed.is_set():
            remaining=max(self.earliest_ns-time.perf_counter_ns(),
                          self.earliest_wall*1_000_000-time.time_ns())
            if remaining<=0:
                break
            if remaining>55_000_000 or time.perf_counter_ns()-start>55_000_000:
                return "preview clock discontinuity"
            wait_for(self.closed,remaining/1e9)
        self.current["output_wait_ms"]=round((time.perf_counter_ns()-start)/1e6,3)
        return "preview closed" if self.closed.is_set() else None

    def delay(self,now,stamps,elapsed,objects):
        if sum(isinstance(o,dict) and o.get("name")=='desk'
               for o in (objects or {}).get("objects") or [])!=1:
            return 0
        # When both feeds are regular, a 70–98 ms observation can still
        # cover another slot. Waiting for the next image at that point
        # instead adds both wake-up and cold decode time to the TTL budget.
        if 70<=now-min(stamps)<99 and self.regular(now):
            return 0
        return slot_delay(now,stamps,self.deadline,elapsed)

"""Static memory probe only. Keep the original uint16 depth codes until reduction."""
from functools import lru_cache
import time
import weakref
import zlib
import numpy as np

if False:
    from .slot import SlotPrep, SlotClock
    from .prepare import DepthPrep


def raw_mm(depth, payload):
    size = depth.WIDTH * depth.HEIGHT * 2
    try:
        raw = zlib.decompress(payload, bufsize=size)
    except zlib.error as exc:
        raise depth.DepthError("bad depth stream") from exc
    if len(raw) != size:
        raise depth.DepthError("invalid depth size")
    return np.frombuffer(raw, dtype="<u2").reshape(depth.HEIGHT, depth.WIDTH)


def metres(mm):
    frame = np.divide(mm, 1000., dtype=np.float32)
    frame[mm == 0] = np.nan
    frame.setflags(write=False)
    return frame


def column_points(depth, codes, fov):
    """Same uncalibrated pinhole case as _project_obstacles, no body or goal."""
    rows, tangent, _ = depth._obstacle_rows_and_tangent(codes, fov, None)
    # The source grid has exactly one code per millimetre. For the .17 m
    # cutoff, 170 is the first included code. 65535 is itself a valid value.
    valid = rows >= 170
    counts = valid.sum(axis=0)
    columns = counts != 0
    if not columns.any():
        return np.empty((0,2))
    counts = counts[columns]
    if (counts == rows.shape[0]).all():
        samples = np.divide(rows[:,columns],1000.,dtype=np.float32)
        forward = np.percentile(samples,depth.OBSTACLE_PERCENTILE,axis=0)
    else:
        # Only the lowest ranks can contribute. Select that prefix instead
        # of sorting every row of every column. Invalid samples sort last.
        samples = np.ascontiguousarray(rows[:,columns].T)
        if not samples.flags.writeable:
            samples = samples.copy()
        samples[samples<170] = 65535
        rank=(counts-1)*(depth.OBSTACLE_PERCENTILE/100.)
        lo=rank.astype(np.intp)
        hi=np.minimum(lo+1,counts-1)
        last=int(hi.max())
        samples.partition(last,axis=1)
        samples[:,:last+1].sort(axis=1)
        index=np.arange(counts.size)
        a=samples[index,lo].astype(np.float32)/1000.
        b=samples[index,hi].astype(np.float32)/1000.
        fraction=rank-lo
        diff=b-a
        forward=np.where(fraction<.5,a+diff*fraction,b-diff*(1.-fraction))
    return np.column_stack((forward,forward*tangent[columns]))


def mm_percentile(values, percentile):
    # Zero is invalid. The cumulative histogram gives the two neighbouring
    # order statistics. Interpolate *metres* exactly as in the float32 path.
    counts = np.bincount(values.ravel(), minlength=1)
    counts[0] = 0
    cdf = counts.cumsum()
    if not cdf[-1]:
        return None
    rank = (cdf[-1]-1)*(percentile/100.)
    lo = int(rank)
    pair = cdf.searchsorted([lo+1, min(lo+2, cdf[-1])]).astype(np.float32)/1000.
    value = pair[0] if pair[0] == pair[1] else np.quantile(pair, rank-lo)
    return round(float(value), 3)


@lru_cache(maxsize=8)
def corridor_window(width, fov, half_width, reference):
    # Find the last included mm for each column using the original floating
    # point comparison, including equality at the edges. No pixel sampling.
    step = 2.*np.tan(fov)/width
    tangent = (np.arange(width)-(width-1)/2.)*step
    low = np.zeros(width, dtype=np.int32)
    high = low+65536
    for _ in range(16):
        mid = (low+high)//2
        inside = np.abs(tangent*(mid.astype(np.float32)/1000.)) <= half_width
        low = np.where(inside, mid, low)
        high = np.where(inside, high, mid)
    span = half_width/max(1e-6, reference)
    window = np.abs(tangent) <= span
    limits = low.astype(np.uint16)
    limits.setflags(write=False)
    window.setflags(write=False)
    return limits, window, max(1e-9, (span+span)/step)


def mm_corridor(rows, fov, width, reference, percentile):
    limits, window, wanted = corridor_window(rows.shape[1], fov, width, reference)
    clearance = mm_percentile(rows[rows <= limits], percentile)
    visible = int(window.sum())
    if not visible:
        return clearance, 0.
    region = rows[:, window]
    ratio = np.count_nonzero(region)/region.size
    return clearance, round(ratio*min(1.,visible/wanted),3)


def mm_bands(rows, names, percentile):
    cuts = [round(i*rows.shape[1]/len(names)) for i in range(len(names)+1)]
    return {name:mm_percentile(rows[:,a:b],percentile)
            for name,a,b in zip(names,cuts,cuts[1:])}


class MarginPrep(SlotPrep):
    def install(self, nav, event):
        # An input notification can wake the decision thread just *before*
        # the worker picks up the new job. Keep the parallel path in both
        # states. Never wait on an older frame, or hold the observation lock.
        with nav._obs_lock:
            raw, stamp, fov = nav._depth_raw, nav._depth_ms, nav._config.half_fov_rad
        def matches(job):
            return job is not None and job[0] is raw and job[1]==stamp and job[2]==fov
        if raw and "share" not in event:
            with self.changed:
                job = self.pending if self.pending is not None else self.active
                if matches(job) and not matches(self.result) and not self.closed:
                    start = time.perf_counter_ns()
                    event["queued_at_join"] = job is self.pending
                    self.changed.wait_for(
                        lambda: self.closed or matches(self.result)
                        or (self.pending is not None and self.pending is not job)
                        or (self.pending is not job and self.active is not job),
                        timeout=self.wait_s)
                    event["join_ms"] = round((time.perf_counter_ns()-start)/1e6,3)
                    event["share"] = ("ready" if matches(self.result) else
                                      "superseded" if self.pending is not None and self.pending is not job
                                      else "fallback")
        # A timeout still goes through Navi's original on-demand decoder.
        # Only DepthPrep can install, after re-checking frame identity.
        DepthPrep.install(self, nav, event)

    def _process(self,raw,stamp,fov):
        start=time.perf_counter_ns()
        d=self.depth
        mm=raw_mm(d,raw)
        with self.changed:
            if self.pending is not None or self.closed:
                return
        split=time.perf_counter_ns()
        top,bottom=(int(mm.shape[0]*r) for r in d.OBSTACLE_ROW_SPAN)
        rows=mm[top:bottom]
        projection=self.pool.submit(column_points,d,mm,fov)
        clearance=self.pool.submit(mm_corridor,rows,fov,self.width,self.stop,d.OBSTACLE_PERCENTILE)
        frame=metres(mm)
        bands=mm_bands(rows,d.BANDS,d.OBSTACLE_PERCENTILE)
        points=projection.result()
        points.setflags(write=False)
        corridor=clearance.result()
        with self.changed:
            if self.pending is not None or self.closed:
                return
            self.cache.last=(weakref.ref(frame),(self.width,fov,self.stop),corridor)
            self.result=(raw,stamp,fov,frame,bands,points,
                         (split-start)/1e6,(time.perf_counter_ns()-split)/1e6)
            self.changed.notify_all()


class MarginClock(SlotClock):
    def emitted(self, message):
        super().emitted(message)
        # Keep the monotonic gate and also honour the same integer-ms
        # conversion as the memory sink, including at rounding boundaries.
        self.earliest_wall = max(self.earliest_wall, int(time.time()*1000)+50)

    def delay(self, now, stamps, elapsed, objects):
        if (not self.deadline or self.deadline<=now or not 0<=elapsed<50
                or min(stamps)<=0 or max(stamps)>now
                or sum(isinstance(o,dict) and o.get("name")=='desk'
                       for o in (objects or {}).get("objects") or [])!=1):
            return 0
        remaining=self.deadline-now
        age=now-min(stamps)
        gain=200-age-remaining
        if gain<=0:
            return min(50-elapsed,remaining)
        # A new detection can wake us just as the reused depth approaches
        # the 100 ms crossover. Avoid spending a full output slot too early.
        # A depth callback just before waking can add a cold projection.
        # Protect the first 5 ms of opportunity to refresh the TTL, then
        # spend up to 8 ms of surplus on that work rather than waiting.
        # The base budget is 14 ms local work + 10 ms transport.
        if 70<=age<99 and stamps[1]<stamps[0] and not self.regular(now):
            wait_budget = max(0, remaining-24)
            # Re-wakes cannot consume the reserve. Re-evaluate it only
            # when one of the two frames or the previous deadline changes.
            key = (self.deadline, *stamps)
            if getattr(self, "_cold_key", None) != key:
                self._cold_key = key
                self._cold_reserve = min(8, max(0, wait_budget-5))
            return max(0,min(99-age,wait_budget-self._cold_reserve,50-elapsed))
        if age<125:
            return super().delay(now,stamps,elapsed,objects)
        # Use a short extension only if a second output is feasible after
        # the 50 ms rate gate, with 18 ms left for processing and transport.
        earliest_age=age+max(0,self.earliest_wall-now)
        if gain<30 and (gain<18 or earliest_age+50+18>200):
            return min(50-elapsed,remaining)
        # Spend unavoidable rate wait before taking the snapshot.
        return max(0,min(self.earliest_wall-now-2,remaining-23,50-elapsed))


"""Single-owner preparation for a newly queued depth frame. Static preview only."""
if False:
    import time
    from .margin import MarginPrep
    from .prepare import DepthPrep


"""Only avoid optional waits when both rate and freshness budgets permit."""
if False:
    from .margin import MarginClock


class EarlyClock(MarginClock):
    def delay(self, now, stamps, elapsed, objects):
        wait=super().delay(now, stamps, elapsed, objects)
        if not self.deadline or min(stamps)<=0 or max(stamps)>now or not 0<=elapsed<50:
            return wait
        # An old observation leaves less than one slot plus transit.
        # Wait only out of the previous lease surplus, leaving 20 ms for
        # computation and transmission. Never invent a new observation.
        remaining=self.deadline-now
        if (not wait and 130<=now-min(stamps)<160 and remaining>20
                and 200+min(stamps)-self.deadline>=30
                and sum(isinstance(o,dict) and o.get("name")=="desk"
                        for o in (objects or {}).get("objects") or [])==1):
            return min(remaining-20,50-elapsed)
        if not wait:
            return 0
        oldest=min(stamps)
        slot=max(now,self.earliest_wall)
        # Reuse only the original snapshot path and its timestamp checks.
        # Stop waiting when an early decision can cover a complete new TTL
        # and adds >=60 ms of coverage even with 10 ms transit allowance.
        extra=oldest+200-self.deadline
        if slot-oldest<=100 and extra>=60 and now-stamps[1]>=18:
            return 0
        return wait

"""Desk static preview. Schedule work before a ready pair is superseded."""
if False:
    from .early import EarlyClock


class WarmClock(EarlyClock):
    def delay(self, now, stamps, elapsed, objects):
        original=super().delay(now,stamps,elapsed,objects)
        if not original or not self.deadline or min(stamps)<=0 or max(stamps)>now:
            return original
        obj, depth=stamps
        slot=max(self.earliest_wall,now)
        # Only skip the optional alignment wait for a newer depth with
        # time to prepare it. Reserve 5 ms beyond the earliest write slot.
        # This never chooses an older frame: the snapshot takes the latest.
        if (obj<depth and now-depth>=18 and slot-obj<=95
                and obj+200-self.deadline>=50 and self.deadline>slot):
            return 0
        return original

class ClaimPrep(MarginPrep):
    inline = False

    def _process(self, raw, stamp, fov):
        # A newer job may have arrived during foreground computation. Keep
        # only the latest job and never let two writers race the cache.
        with self.changed:
            self.changed.wait_for(lambda: not self.inline or self.closed)
            if self.closed or self.pending is not None:
                return
        super()._process(raw, stamp, fov)

    def install(self, nav, event):
        claim = None
        with nav._obs_lock:
            with self.changed:
                job = self.pending
                if (job is not None and self.active is None and not self.inline
                        and not self.closed and self.failed is None and hasattr(self, "pool")
                        and "share" not in event and nav._depth_raw is job[0]
                        and nav._depth_ms == job[1] and nav._config.half_fov_rad == job[2]
                        and nav._depth_map is None and nav._paired_depth is None
                        and not nav._depth_frames and not nav._depth_mount_required
                        and nav._config.reactive_intrinsics is None):
                    claim, self.pending = job, None
                    self.inline = True
        if claim is None:
            return super().install(nav, event)
        start = time.perf_counter_ns()
        try:
            super()._process(*claim)
            DepthPrep.install(self, nav, event)
            event["share"] = "inline" if "prepared_stamp" in event else "superseded"
        except self.depth.DepthError:
            event["share"] = "invalid"
            # Leave the original raw bytes for the normal error path.
        finally:
            with self.changed:
                self.inline = False
                self.changed.notify_all()
            event["inline_ms"] = round((time.perf_counter_ns()-start)/1e6, 3)

"""X15. Only for the isolated single desk timing experiment."""
import gc
import sys
import time
if False:
    from .warm import WarmClock
    from .claim import ClaimPrep
    from .prepare import DepthPrep


class RefreshClock(WarmClock):
    def delay(self, now, stamps, elapsed, objects):
        if (not self.deadline or self.deadline<=now or not 0<=elapsed<50
                or min(stamps)<=0 or max(stamps)>now
                or sum(isinstance(o,dict) and o.get("name")=="desk"
                       for o in (objects or {}).get("objects") or [])!=1):
            return 0
        remaining=self.deadline-now
        oldest=min(stamps)
        age=max(now,self.earliest_wall)-oldest
        # A 130 ms sample cannot cover another 50 ms slot plus 10 ms
        # computation and 10 ms delivery. Await callbacks instead of
        # spending a whole slot on an expiring observation.
        if oldest+200<=self.deadline or age>=130:
            return max(0,min(50-elapsed,remaining))
        # For an intermediate sample, align towards 100 ms minus an
        # 8 ms preparation allowance. Re-evaluate on either callback.
        # When both inputs predate the last write and depth is limiting,
        # a repeat can use the cached projection. Spend at most 20 ms
        # aligning to the TTL crossover. Any new frame wakes the clock
        # and switches back to the cold path, with its 8 ms allowance.
        cached=(stamps[1]<stamps[0]<=self.earliest_wall-50
                and self.earliest_wall-oldest>=80)
        align=99 if cached else 92
        if 70<=age<align:
            return max(0,min(50-elapsed,remaining-30,align-age))
        return 0


class RefreshPrep(ClaimPrep):
    def install(self, nav, event):
        start=time.perf_counter_ns()
        super().install(nav,event)
        if event.get("share") not in ("superseded","fallback"):
            return
        # New input during a decode: first check whether the worker already
        # completed it. Never install the old result for a new frame.
        DepthPrep.install(self,nav,event)
        if "prepared_stamp" in event:
            return
        if event["share"]=="superseded" and time.perf_counter_ns()-start<12_000_000:
            # Only one retry. Use the fast uint16 path if the latest job
            # is still queued. Otherwise keep the normal resolver.
            event["previous_share"]=event.pop("share")
            super().install(nav,event)


"""X17. One bounded join across replacements, isolated preview only."""
import time
if False:
    from .refresh import RefreshClock
    from .margin import MarginPrep
    from .prepare import DepthPrep


class JoinClock(RefreshClock):
    def delay(self, now, stamps, elapsed, objects):
        wait = super().delay(now, stamps, elapsed, objects)
        if (not self.deadline or self.deadline <= now or not 0 <= elapsed < 50
                or min(stamps) <= 0 or max(stamps) > now):
            return wait
        oldest = min(stamps)
        age = max(now,self.earliest_wall)-oldest
        # If the previous write already postdates BOTH inputs, depth is
        # normally cached. For a limiting detection leave 3 ms before
        # the 100 ms crossover. Either input update interrupts this wait.
        if (stamps[0] <= stamps[1] <= self.earliest_wall-50
                and self.earliest_wall-oldest >= 80 and 70 <= age < 97
                and sum(isinstance(o,dict) and o.get("name")=="desk"
                        for o in (objects or {}).get("objects") or []) == 1):
            wait = min(50-elapsed,97-age)
        if oldest+200 <= self.deadline or age >= 130:
            return wait
        return min(wait, max(0, self.deadline-now-32))


class JoinPrep(MarginPrep):
    # Only the worker decodes. Never claim jobs on the decision thread.
    wait_ns = 32_000_000

    @staticmethod
    def depth_budget(event,now):
        prior=event.get("prior_deadline")
        # 6 ms to finish the tick, 10 ms delivery reserve. No change
        # to command TTL, observation age, frame identity or stop criteria.
        spare=prior-now-16 if prior else 0
        return min(40,max(32,spare))

    def install(self, nav, event):
        start = time.perf_counter_ns()
        if "_join_end" not in event:
            event["join_limit_ms"]=self.depth_budget(event,ms())
            event["_join_start"]=start
            event["_join_end"]=start+event["join_limit_ms"]*1_000_000
        stop=event["_join_end"]
        while True:
            with nav._obs_lock:
                if (nav._paired_depth is not None or nav._depth_frames
                        or nav._config.reactive_intrinsics is not None or nav._depth_mount_required):
                    return False  # native path for unsupported modes
                raw, stamp, fov = nav._depth_raw, nav._depth_ms, nav._config.half_fov_rad
                if raw is None or nav._depth_map is not None:
                    return True
                with self.changed:
                    result, pending, active = self.result, self.pending, self.active
                    ready = (result is not None and result[0] is raw
                             and result[1] == stamp and result[2] == fov)
            if ready:
                # Recheck identity and stamp under the observation lock.
                DepthPrep.install(self, nav, event)
                with nav._obs_lock:
                    if nav._depth_raw is None and nav._depth_map is not None:
                        if event.get("join_ms") is not None:
                            event["share"] = "ready"
                        return True
                event["join_replaced"] = event.get("join_replaced",0)+1
            left = stop-time.perf_counter_ns()
            if left <= 0 or self.closed or self.failed:
                event.update(share="timeout", join_failed=True,
                    depth_state="queued" if pending and pending[0] is raw else
                                "working" if active and active[0] is raw else "no matching job")
                return True  # leave pending raw untouched, never decode twice
            if ready:
                continue
            with self.changed:
                self.changed.wait_for(lambda: self.closed or self.failed
                                      or self.result is not result
                                      or self.pending is not pending
                                      or self.active is not active, timeout=left/1e9)
            event["join_ms"] = round((time.perf_counter_ns()-event["_join_start"])/1e6,3)
            with nav._obs_lock:
                if nav._depth_raw is not raw:
                    event["join_replaced"] = event.get("join_replaced",0)+1


def join_stats(rows, decisions, log):
    log("深度等待超时",sum(bool(e.get("join_failed")) for e in decisions),
        "等待中换帧",sum(e.get("join_replaced",0) for e in decisions))
    tight = []
    for a,b in zip(rows,rows[1:]):
        ttl,obs = a["t"]+a["ttl"], a["t"]-a["obs"]+200
        margin = min(ttl,obs)-b["sink"]
        if margin <= 10:
            d=b["decision"]
            clock=d.get("clock") or b.get("clock") or {}
            tight.append((margin,a["seq"],b["seq"],"TTL" if ttl<=obs else "obs",
                          clock.get("frame_wait_ms"),d.get("join_ms",0),
                          clock.get("tick_elapsed_ms"),d.get("join_replaced",0)))
    if tight:
        log("低余量前六处（余量、序号对、限制、等帧、等深度、决策 ms、换帧数）",sorted(tight)[:6])




def input_gaps(sources, start, stop, log):
    for stream,rows in sources.items():
        rows = [(t,src) for t,src in rows if start<=t<stop]
        pairs = sorted(((b-a,round(y-x,2) if x and y else None,a,b)
                        for (a,x),(b,y) in zip(rows,rows[1:])),
                       key=lambda x:x[0],reverse=True)
        log(stream,"最长三处（回调间隔、源帧间隔、前后回调 ms）",pairs[:3])
        if pairs:
            log(stream,"最大间隔后留给计算和传输 ms",200-pairs[0][0],
                "相邻输入间隔达到 190 ms",sum(x[0]>=190 for x in pairs))


class Cadence20(JoinClock):
    def delay(self, now, stamps, elapsed, objects):
        base=super().delay(now,stamps,elapsed,objects)
        # A depth sample that already advanced the previous lease by
        # at least 20 ms can bridge a delayed depth callback. Only use
        # this narrow slot if the previous deadline is approaching.
        if (self.deadline and 20<=self.deadline-now<=50 and 0<=elapsed<50
                and 0<stamps[1]<stamps[0]<=now and stamps[1]+200-self.deadline>=20
                and 130<=max(now,self.earliest_wall)-stamps[1]<134):
            return 0
        if (not self.deadline or self.deadline<=now or not 0<=elapsed<50
                or min(stamps)<=0 or max(stamps)>now or now-stamps[1]<20
                or min(stamps)+200<=self.deadline):
            return base
        depth_first=stamps[1]<stamps[0]
        if depth_first and stamps[1]>self.earliest_wall-50:
            return base
        align=98 if depth_first else 97
        age=max(self.earliest_wall,now)-min(stamps)
        if not 70<=age<align or sum(isinstance(v,dict) and v.get("name")=="desk"
                                for v in (objects or {}).get("objects") or [])!=1:
            return base
        # A frame notification always interrupts this
        # optional wait. Keep the monotonic send gate and original stamps.
        return max(base,min(50-elapsed,self.deadline-now-27,align-age))


class Budget21(Cadence20):
    # Reserve 19 ms of preparation and 10 ms of delivery when alignment
    # is optional. A pair that cannot advance the lease must be refreshed.
    lead_ms = 10
    reserve_ms = 29
    depth_ready=False
    skipped_optional=0
    capped_rewaits=0
    wake_reserves=0

    def delay(self, now, stamps, elapsed, objects):
        if not (self.deadline and self.deadline > now and 0 <= elapsed < 50
                and 0 < min(stamps) <= max(stamps) <= now):
            return 0
        if sum(isinstance(o, dict) and o.get("name") == "desk"
               for o in (objects or {}).get("objects", [])) != 1:
            return 0
        wait = super().delay(now, stamps, elapsed, objects)
        oldest = min(stamps)
        if oldest+200 <= self.deadline or max(now, self.earliest_wall)-oldest >= 130:
            return wait
        previous=self.earliest_wall-50
        if (wait>0 and elapsed<3 and stamps[1]<=previous<stamps[0]
                and self.deadline-previous>=90 and self.deadline-now>=45
                and 70<=max(now,self.earliest_wall)-stamps[1]<=80):
            with self.input_lock:
                frames=self.history[0]
                frequent=(len(frames)==13 and frames[-1]-frames[0]<=850
                          and 0<=now-frames[-1]<50)
            if frequent and self.depth_ready:
                self.skipped_optional+=1
                return 0
        reserve=self.reserve_ms
        # With both feeds fast, reserve a further 15 ms for a late wake
        # when both frames already predate the previous write. A mandatory
        # refresh still takes precedence above. Never change either stamp.
        if wait>0 and max(stamps)<=previous and max(now,self.earliest_wall)-oldest<100:
            with self.input_lock:
                fast=all(len(h)==13 and 0<=now-h[-1]<100 and h[-1]-h[0]<=span
                         for h,span in zip(self.history,(850,1000)))
            if fast:
                reserve+=15
                if wait>max(0,self.deadline-now-reserve):
                    self.wake_reserves+=1
        wait=min(wait, max(0, self.deadline-now-reserve))
        # Alignment is optional here. An early start may make age appear
        # constant up to the output gate. Never buy that lead a second
        # time for unchanged inputs. Mandatory refresh returned above.
        if wait>0:
            key=(self.deadline,self.earliest_wall,oldest)
            if getattr(self,"_alignment_key",None)!=key:
                self._alignment_key=key
                self._alignment_until=elapsed+wait
            else:
                left=max(0,self._alignment_until-elapsed)
                if left<wait:
                    self.capped_rewaits+=1
                    wait=left
        return wait


