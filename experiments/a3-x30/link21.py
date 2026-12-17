"""Single-use integration for a supervised desk run. Importing this module is inert.

The site host owns the receiver, ROS executor and independent shutdown.
No auto-discovery of a command route and no changes to driver mode.
"""
import json
import threading
import time
from .session import DeskSession, validate


class FieldLink:
    def __init__(self, executor, node, publisher, info, interlock, release):
        self.node=node
        self.pub=publisher
        self.info=info
        self.interlock=interlock
        self.release=release
        self.closed=threading.Event()
        self.stopped=False
        self.armed=False
        self.previous=None
        self.events=[]
        self.route=publisher.topic_name
        self.receiver=info()
        self.descriptor=self.receiver["control_interface"]
        validate(self.descriptor)
        self.revision=(self.receiver.get("source_status") or {}).get("revision")
        self.preview=self.descriptor["dry_run"]
        if self.preview:
            if not self.route.startswith("/a3_016_verify/"):
                raise ValueError("unexpected preview endpoint")
        elif self.route!="/actucore/a3_016_live/cmd":
            raise ValueError("unexpected dedicated endpoint")
        if not self._same(self.receiver) or any(self.receiver["preview_velocity"]):
            raise ValueError("receiver not ready at zero")
        self.nav=DeskSession(executor,node,self._send,self.route,self._guard)

    def _same(self, state):
        source=state.get("source_status") or {}
        if not self.preview and (source.get("ready") is not True
                or type(self.revision) is not int or type(source.get("revision")) is not int
                or source["revision"]!=self.revision):
            return False
        return (state.get("state")=="running" and state.get("input")==self.route
                and state.get("control_interface")==self.descriptor
                and state.get("dry_run") is self.preview
                and state.get("live_topic")== (None if self.preview else self.route)
                and (state.get("last") or {}).get("verdict") in (None,"applied"))

    def _guard(self):
        # No RPC in the command loop. The host interlock must be a local,
        # nonblocking, continuously refreshed check. The receiver separately
        # validates its own source timestamps on submissions and timer ticks.
        return (not self.closed.is_set() and not self.stopped and
                self.interlock() is True and self.pub.get_subscription_count()==1
                and self.node.count_publishers(self.route)==1)

    def begin(self):
        if not self._guard():
            raise RuntimeError("interlock or graph mismatch")
        camera="/agibot_a3/camera_chest_front_d457_"
        self.nav.begin(self.descriptor,camera+"rgb",camera+"depth")

    def arm(self):
        if self.armed or not self._same(self.info()) or not self._guard():
            raise RuntimeError("session changed or already used")
        self.armed=True
        self.nav.arm_desk()

    def _send(self,payload):
        p=json.loads(payload.data)
        now=time.time_ns()//1_000_000
        moving=any(p["values"])
        if moving:
            prior=self.previous
            if (not self.armed or not self._guard() or
                    not 0<p["obs_stamp_ms"]<=p["stamp_ms"]<=now or
                    now>=min(p["stamp_ms"]+100,p["obs_stamp_ms"]+200) or
                    (prior and (p["seq"]!=prior[0]+1 or now>=prior[1] or now-prior[2]<50))):
                self.closed.set()
                raise RuntimeError("session, sequence or lease rejected")
            self.previous=(p["seq"],min(p["stamp_ms"]+100,p["obs_stamp_ms"]+200),now)
        try:
            self.pub.publish(payload)
        except BaseException:
            self.closed.set()
            raise
        self.events.append((p["seq"],now,moving))
        if not moving:
            self.stopped=True

    def monitor(self):
        if (self.closed.is_set() or self.nav.fault or self.nav.gate.fault
                or self.nav.clock.failure or self.nav.prep.failed):
            raise RuntimeError("session interrupted")
        if self.stopped:
            return False
        if (not self.armed or not self._guard() or time.monotonic()>=self.nav.stop_at
                or (self.previous and time.time_ns()//1_000_000>=self.previous[1])):
            raise RuntimeError("session no longer valid")
        return True

    def close(self):
        self.closed.set()
        try:
            self.release()
        finally:
            self.nav.finish()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
