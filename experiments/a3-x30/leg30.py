"""Preview-only leg odometry wire. No motion interface."""
import json
import math
import time
import threading

TOPIC30="/a3_016_verify/leg30/state/odom"
UNITS30={"linear":"m/s","angular":"rad/s","length":"m"}
INTERFACE30=dict(schema="motus.odom/1",frame="body",provides=["vx","vy","wz"],
                 rate_hz=25.,pose_drift="none",units=UNITS30,topic=TOPIC30,
                 timing=dict(stamp_source="robot",max_measurement_delay_ms=50))
FRAMES30=["odom","base_link"]


def axes30(values):
    if not all(type(v) in (float,int) and math.isfinite(v) for v in values):
        raise ValueError("invalid leg velocity")
    return list(values)


class LegOutput30:
    def __init__(self,nodes,ledger):
        self.ledger=ledger
        self.string=nodes._String
        self.pub=nodes.core.create_publisher(nodes._String,TOPIC30,1)
        self.previous=0
        self.sent=0
        self.errors=0
        self.frames=None
        self.reason="waiting for native leg odometry"

    def record(self,msg,clock_ns):
        self.ledger.leg.record(msg,clock_ns)
        try:
            self.frames=[msg.header.frame_id,msg.child_frame_id]
            if self.frames!=FRAMES30:
                raise ValueError("unverified odometry frames")
            stamp=msg.header.stamp
            ns=stamp.sec*10**9+stamp.nanosec
            if not (0<=stamp.nanosec<10**9 and 0<ns and ns>self.previous
                    and 0<=clock_ns-ns<=50_000_000 and 0<=time.time_ns()-ns<=50_000_000):
                raise ValueError("native clock, age or reversal")
            twist=msg.twist.twist
            vx,vy,wz=axes30([twist.linear.x,twist.linear.y,twist.angular.z])
            if ns-self.previous<20_000_000:
                return
            data=dict(schema="motus.odom/1",frame="body",units=UNITS30,pose=None,
                      twist=[vx,vy,None,None,None,wz],stamp_ms=ns//10**6,
                      vendor=dict(source_ns=ns,frames=self.frames,session=self.ledger.session,errors=self.errors))
            wire=self.string()
            wire.data=json.dumps(data,allow_nan=False,separators=(",",":"))
            self.pub.publish(wire)
            self.previous=ns
            self.sent+=1
            self.reason=""
        except Exception as exc:
            self.reason=str(exc)[:100]
            self.errors+=1

    def info(self):
        return dict(topic=TOPIC30,frames=self.frames,sent=self.sent,errors=self.errors,
                    reason=self.reason,session=self.ledger.session,source_ns=self.previous)


class LegInput30:
    def __init__(self):
        self.lock=threading.Lock()
        self.previous=0
        self.received=0
        self.streak=0
        self.errors=0
        self.session=None
        self.reason="waiting for verified leg samples"
        self.mono=0
        self.source_errors=None

    def accept(self,payload):
        with self.lock:
            try:
                v=payload["vendor"]
                ns=v["source_ns"]
                sid=v["session"]
                t=payload["twist"]
                now=time.monotonic_ns()
                if not (payload["schema"]=="motus.odom/1" and payload["frame"]=="body"
                        and payload["units"]==UNITS30 and v["frames"]==FRAMES30
                        and isinstance(sid,str) and len(sid)==32 and isinstance(t,list)
                        and type(v["errors"]) is int and v["errors"]>=0
                        and len(t)==6 and t[2:5]==[None]*3):
                    raise ValueError("leg contract")
                axes30([t[0],t[1],t[5]])
                if not (type(ns) is int and type(payload["stamp_ms"]) is int
                        and ns//10**6==payload["stamp_ms"] and ns>self.previous
                        and 0<=time.time_ns()-ns<170_000_000):
                    raise ValueError("leg time")
                if self.session and (self.session!=sid or v["errors"]!=self.source_errors
                                     or ns-self.previous>=170_000_000
                                     or now-self.mono>=170_000_000):
                    self.streak=0
                    self.errors+=1
                self.session=sid
                self.source_errors=v["errors"]
                self.previous=ns
                self.mono=now
                self.received+=1
                self.streak+=1
                self.reason=""
                return True
            except Exception as exc:
                self.streak=0
                self.errors+=1
                self.reason=str(exc)[:100]
                return False

    def info(self):
        with self.lock:
            age=time.time_ns()-self.previous
            ready=(self.streak>=5 and 0<=age<170_000_000 and
                   0<=time.monotonic_ns()-self.mono<170_000_000)
            return dict(ready=ready,reason=self.reason or ("" if ready else "leg stale or warming up"),
                        received=self.received,errors=self.errors,session=self.session,
                        source_ns=self.previous,age_ms=round(age/1e6,2) if self.previous else None)
