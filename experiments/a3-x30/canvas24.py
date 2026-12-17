"""X24 preview scheduler. No publishers, capability changes or time rewriting."""
from collections import deque
import json
import time
import weakref

from .canvas23 import Canvas23, CanvasBudget, check_route
from . import depth

class Budget24(CanvasBudget):
    def delay(self, now, stamps, elapsed, objects):
        wait=super().delay(now,stamps,elapsed,objects)
        # A costly cycle increases the risk of over-waiting for detection.
        # Only spend the current slot on an already decoded, advancing pair.
        # If a refresh is mandatory retain the original wait.
        if (wait>0 and self.deadline and self.depth_ready and stamps[0]<=stamps[1]
                and stamps[0]+200>self.deadline and max(now,self.earliest_wall)-stamps[0]<130
                and max(self.costs,default=0)>20):
            return 0
        return wait


class Canvas24(Canvas23):
    def __init__(self,nav):
        super().__init__(nav)
        self.clock=Budget24()
        self.prepared=None
        self.reuse=0

    def reset(self):
        super().reset()
        self.reuse=0
        self.stop_event=None
        self.trace=deque(maxlen=24)

    def _frame(self):
        n=self.nav
        with n._obs_lock:
            frame=n._depth_map
            if (frame is None or n._depth_raw is not None or n._depth_mount_required
                    or n._paired_depth is not None or n._config.reactive_intrinsics is not None
                    or frame.flags.writeable or not frame.flags.owndata):
                return None
            return frame,n._depth_ms,n._config.half_fov_rad

    def _prepare_projection(self):
        item=self._frame()
        if item is None:
            return
        frame,stamp,fov=item
        points,_=depth._project_obstacles(frame,fov)
        points.setflags(write=False)
        current=self._frame()
        if current and current[0] is frame and current[1:]==item[1:]:
            self.prepared=(weakref.ref(frame),stamp,fov,points)

    def _decode(self):
        while not self.clock.closed.is_set():
            self.pending.wait()
            self.pending.clear()
            # Never hold the decoder mutex for optional geometry work.
            super().resolve()
            if not self.clock.closed.is_set() and not self.pending.is_set():
                self._prepare_projection()

    def resolve(self):
        super().resolve()
        p=self.prepared
        current=self._frame()
        if p and current and p[0]() is current[0] and p[1:3]==current[1:]:
            # obstacle_samples still validates the actual object, FOV and
            # calibration and gives its caller a private copy.
            depth._projection.last=(p[0],p[2],p[3])
            self.reuse+=1

    def sent(self,msg,stamps):
        prior=self.previous
        super().sent(msg,stamps)
        if not any(msg["values"]):
            return
        if prior:
            now=time.time_ns()//1_000_000
            if prior[0]-now<=15:
                self.trace.append(dict(pair=[prior[1],msg["seq"]],limit=prior[2],
                        margin=prior[0]-now,wait_ms=self.clock.current.get("frame_wait_ms"),
                        objects_ms=now-stamps["objects_ms"],depth_ms=now-stamps["depth_ms"],
                        snapshot_to_send_ms=now-stamps["snapshot_ms"]))

    def zero(self,reason,*,force=False):
        # The caller holds the Navi lock. A cancel must not wait for the
        # normal nonzero cadence or rely on the watchdog as its only stop.
        n=self.nav
        if not force and not any(n._published_twist):
            return
        try:
            from std_msgs.msg import String
            if not check_route(n._topic,n._descriptor) or n._publisher is None:
                raise RuntimeError("preview route unavailable")
            now=time.time_ns()//1_000_000
            message=n._command_message([0.0]*6,now,now)
            payload=String()
            payload.data=json.dumps(message,ensure_ascii=False)
            n._publisher.publish(payload)
            n._published+=1
            n._published_twist=(0.,0.,0.)
            n._published_until_s=0.
            n._state.commanded=n._published_twist
            self.sent(message,{})
            self.stop_event=dict(trigger=reason,seq=message["seq"],published=True)
        except Exception as exc:
            self.fault="stop publish: "+str(exc)
            self.stop_event=dict(trigger=reason,published=False)
            n._last_error=self.fault
            self.signal()

    def describe(self):
        return dict(super().describe(),mode="canvas24-preview",projection_installs=self.reuse,
                    recent_tight=list(self.trace)[-5:],stop_event=self.stop_event)
