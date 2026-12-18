"""Single-use 016 policy adapter. No ROS output creation, launcher or device access."""
import json
import threading
import time
from .native22 import NaviPlugin
from . import depth
from .desk_timing import JoinPrep, CenterDesk, ms
from .canvas24 import Budget24


class ApproachDesk(CenterDesk):
    """Follow gradual scale changes. Never reacquire a different fixture automatically."""
    def __init__(self):
        super().__init__()
        self.first=None
        self.fault=None

    def bind(self):
        if self.first is not None:
            raise RuntimeError("already bound")
        self.first=super().bind()
        return self.first

    def select(self,payload):
        data=super().select(payload)
        if self.first is not None and data["desk_gate"] not in ("single","side"):
            self.fault=data["desk_gate"]
        return data

    def choose(self,desks):
        if self.fault:
            return None,self.fault
        obj,reason=super().choose(desks)
        if self.first is not None:
            if obj is None:
                self.fault=reason
                return None,reason
            first=self.first["bbox"]
            box=obj["bbox"]
            width=(box[2]-box[0])/(first[2]-first[0])
            height=(box[3]-box[1])/(first[3]-first[1])
            if (abs(obj["position"][0]-self.first["position"][0])>.10 or
                    not .75<=width<=2.5 or not .75<=height<=2.5):
                self.fault="scale or center changed"
                return None,self.fault
            self.anchor=obj
        return obj,reason


def validate(desc):
    rate=desc["rate"]
    lim=desc["limits"]
    if not (type(desc.get("dry_run")) is bool and desc["mode"]=="twist"
            and desc["joint_names"]==["vx","vy","vz","wx","wy","wz"]
            and desc["frame"]=="base_link" and rate["expected_hz"]==20 and rate["max_hz"]==20
            and rate["watchdog_ms"]==300 and rate["max_obs_age_ms"]==200
            and lim["zero_immediate"] is True and lim["lower"]==[-.2,0,0,0,0,0]
            and lim["upper"]==[.2,0,0,0,0,0] and lim["max_delta_per_step"][0]==.025):
        raise ValueError("incompatible driver")


class SessionSink:
    def __init__(self,session):
        self.session=session

    def publish(self,payload):
        s=self.session
        message=json.loads(payload.data)
        moving=any(message["values"])
        now=ms()
        if moving:
            s.guard()
            now=ms()
            if (s.fault or not s.armed or s.gate.fault or s.gate.first is None
                    or s.clock.closed.is_set() or time.monotonic()>=s.stop_at
                    or message["ttl_ms"]!=100 or message["values"][1:]!=[0]*5
                    or not 0<message["values"][0]<=.2
                    or (s.clock.current.get("prior_deadline_ms") or now+1)<=now
                    or NaviPlugin._command_time_error(s,message,now)):
                s.fault="command rejected before delivery"
                raise RuntimeError(s.fault)
        else:
            s.armed=False
        try:
            s.transport(payload)
        except Exception:
            s.fault="transport failure"
            raise
        s.clock.emitted(message)


class DeskSession(NaviPlugin):
    """One process per desk test. Both the input node and output sink are injected."""
    def __init__(self,executor,node,transport,route,guard):
        super().__init__({"topic":route,"rate_hz":20,"use_lateral":False,"view_hz":0},executor)
        self.input_node=node
        self.transport=transport
        self._check=guard
        self.clock=Budget24()
        self.prep=JoinPrep()
        self.gate=ApproachDesk()
        self.local=threading.local()
        self.fault=None
        self.armed=False
        self.stop_at=0.

    def _open_publisher(self):
        self._node=self.input_node
        self._publisher=SessionSink(self)

    def _activate_node(self):
        self._executor.add_node(self._node)

    def guard(self):
        if self._check() is not True:
            raise RuntimeError("receiver guard not confirmed")

    def bound_session(self):
        validate(self._descriptor)
        self.guard()
        return (type(self._publisher) is SessionSink and self._publisher.session is self
                and callable(self.transport) and self._running and not self.fault)

    def begin(self,descriptor,rgb,dep):
        validate(descriptor)
        if self.clock.worker or self.clock.closed.is_set():
            raise RuntimeError("single-use session")
        result=self.dispatch("navi",dict(action="start",control_interface=descriptor,
            input_topics=[rgb+"/objects",dep],input_bindings={dep:"image/depth-zlib"}))
        try:
            if (result.get("state")!="running" or self._rate_hz!=20 or self._ttl_ms!=100
                    or self._config.max_obs_age_ms!=200 or self._timer is not None
                    or self._descriptor!=descriptor or self._config.reactive_intrinsics is not None
                    or self._depth_mount_required):
                raise RuntimeError("input or negotiated rate mismatch")
            self.prep.start(self,depth,SessionSink)
            self.clock.start(self,SessionSink)
        except BaseException:
            self.finish()
            raise

    def arm_desk(self):
        self.guard()
        with self._obs_lock:
            self.gate.bind()
        visible=self.dispatch("navi",{"action":"list_visible_objects"})
        desks=[x for x in visible.get("objects",[]) if x["name"]=="desk"]
        if (len(desks)!=1 or not abs(desks[0]["bearing"])<=.15
                or not .85<(desks[0].get("distance_m") or 0)<=2.0):
            raise RuntimeError("desk is not a single centered fixture in test range")
        self.stop_at=time.monotonic()+12
        self.armed=True
        r=self.dispatch("navi",dict(action="navigate_to",target="desk",stop_distance_m=.8))
        if r.get("state")!="running":
            self.armed=False
            raise RuntimeError("Navi declined")

    def _normalise_boxes(self,payload):
        payload.update(self.gate.select(payload))
        return super()._normalise_boxes(payload)

    def _on_string(self,role,message,*,node=None):
        super()._on_string(role,message,node=node)
        if role=="objects":
            self.clock.arrival(0,ms())
            self.clock.wake.set()

    def _on_depth_map(self,message,*,node=None):
        super()._on_depth_map(message,node=node)
        self.prep.offer(self)
        self.clock.arrival(1,ms())
        self.clock.wake.set()

    def _resolve_depth(self):
        event=getattr(self.local,"event",None)
        if event is None or not self.prep.install(self,event):
            return super()._resolve_depth()

    def observation(self):
        obs=super().observation()
        if getattr(self.local,"event",None) is not None:
            self.local.event["count"]=sum(o.get("name")=="desk" for o in (obs[0] or {}).get("objects",[]))
            self.local.event["depth"]=obs[1] is not None
        return obs

    def _tick(self):
        begin=time.perf_counter_ns()
        self.local.event={"prior_deadline":self.clock.current.get("prior_deadline_ms")}
        try:
            super()._tick()
        finally:
            self.clock.costs.append(round((time.perf_counter_ns()-begin)/1e6))
            self.local.event=None

    def _command_time_error(self,message,now_ms):
        if not any(message["values"]):
            return None
        try:
            reason=self.clock.before_check()
            self.guard()
            event=self.local.event
            if event.get("join_failed") or not event.get("depth"):
                reason="depth not verified"
            track=self._state.tracker.track
            with self._obs_lock:
                reason=reason or self.clock.target_error(message["values"],event.get("count"),
                    self._objects,bool(track and track.observed))
            reason=reason or super()._command_time_error(message,max(ms(),now_ms))
        except Exception as e:
            reason="guard failed "+str(e)
        if reason:
            self.fault=reason
        return reason

    def _post_acp(self,*args,**kwargs):
        pass

    def finish(self):
        self.armed=False
        try:
            self.clock.close()
        finally:
            try:
                self.prep.close()
            finally:
                self.dispatch("navi",{"action":"stop"})
