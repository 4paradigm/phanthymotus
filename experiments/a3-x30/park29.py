"""Stationary desk recheck for the isolated straight-line preview only."""
from dataclasses import replace
import math
import time

import numpy as np

from . import policy
from .canvas23 import check_route


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def desk_surface(frame,box,limit):
    # Require a complete, spatially isolated desk patch. Never remove points
    # from obstacle planning. A close return outside the box is ambiguous.
    if not (isinstance(frame,np.ndarray) and frame.ndim==2 and frame.size
            and isinstance(box,(tuple,list)) and len(box)==4 and all(map(finite,box))):
        return None
    x,y,u,v=box
    if not (0<x<.5<u<1 and 0<y<v<1):
        return None
    h,w=frame.shape
    i,j,k,l=int(y*h),int(v*h),int(x*w),int(u*w)
    patch=frame[i:j,k:l]
    if min(patch.shape)<8 or not np.isfinite(frame).all() or frame.min()<=0:
        return None
    center=float(np.median(patch))
    if (not .8<=center<=limit or frame.min()<center-.03
            or np.mean(np.abs(patch-center)<=.03)<.9):
        return None
    for region in (frame[:i],frame[j:],frame[i:j,:k],frame[i:j,l:]):
        if region.size and region.min()<=limit+.05:
            return None
    return center


class StationaryDesk:
    def __init__(self):
        self.entered=None
        self.started=None
        self.frames=[]
        self.last=None
        self.reason=""
        self.native=None
        self.done=False
        self.paired=0
        self.observations=0
        self.max_skew_ms=None
        self.seen=None
        self.odom_bound=False

    def info(self):
        return dict(active=self.entered is not None,confirmed=self.done,pairs=len(self.frames),
                    reason=self.reason,preview_only=True,odom_bound=self.odom_bound,
                    distinct_images=self.observations,matched_images=self.paired,max_skew_ms=self.max_skew_ms)

    def step(self,nav,d,objects,depth,odom,stamps,dt):
        state=nav._state
        cfg=nav._config
        a=state.reactive
        if not state.target or self.done or d.status in (policy.FAILED,policy.STUCK):
            return d
        self.odom_bound=bool(nav._binding.get("odom") and nav._odom_interface)
        image=(objects or {}).get("image_stamp")
        capture=(depth or {}).get("capture_ms")
        if finite(image) and image!=self.seen:
            self.observations+=1
            self.seen=image
            if finite(capture):
                skew=abs(image*1000-capture)
                self.max_skew_ms=round(max(self.max_skew_ms or 0.,skew),3)
                if skew<=1:
                    self.paired+=1
        if self.entered is None:
            if not (d.status==policy.AVOIDING and finite(d.distance_m)
                    and d.distance_m<=cfg.arrival_distance_m and a.target_heading is not None):
                return d
            self.entered=int(time.time()*1000)
            self.started=time.monotonic()
            nav._canvas.hold.latched=True
        state.arrived=False

        def fail(reason):
            self.reason=reason
            state.failed_reason=reason
            return replace(d,status=policy.FAILED,values=[0.]*6,reason=reason)

        def wait(reason):
            self.reason=reason
            return replace(d,status=policy.BLIND,values=[0.]*6,reason=reason)

        if (not check_route(nav._topic,nav._descriptor) or state.target!="desk"
                or cfg.stop_distance_m!=.8 or cfg.stop_tolerance_m!=.05):
            return fail("停车区复核仅支持指定单桌预览")
        if time.monotonic()-self.started>1.5:
            return fail("停车区复核超时，保持零速。"+self.reason)
        timing=nav._odom_interface.get("timing") or {}
        if not (self.odom_bound and odom and timing.get("stamp_source")=="robot"
                and finite(timing.get("max_measurement_delay_ms"))
                and 0<=timing["max_measurement_delay_ms"]<200):
            return fail("停车区未确认里程计，保持零速")
        if (a.side or a.side_limited or a.front_blocked or not a.turn_clear
                or a.near_front is not None or a.standstill_wz is not None
                or state.recovery_stop_ms is not None or state.unpaired_front_stop_ms is not None
                or state.unpaired_target_stop_ms is not None or state.pending_stop is not None
                or not finite(a.last_heading) or abs(a.last_heading)>.05
                or a.target_heading is not None and (not finite(a.target_heading) or abs(a.target_heading)>.05)):
            return fail("停车区存在绕行或障碍，保持零速")
        if any(nav._published_twist):
            return wait("先发布停车零包")
        if not (objects and depth and stamps):
            return fail("停车区缺少有效观测")
        obs=objects.get("objects") or []
        track=state.tracker.track
        if (len(obs)!=1 or obs[0].get("name")!="desk" or not track or not track.observed
                or not track.range_known or track.state!="confirmed" or state.tracker.bearing_only_on_reused_depth
                or not finite(track.range_m) or not .8<=track.range_m<=cfg.arrival_distance_m
                or not finite(track.bearing_rad) or abs(track.bearing_rad)>.05):
            return fail("停车区目标不唯一、未确认或偏离")
        now=time.time_ns()/1e6
        if not (finite(image) and finite(capture)):
            return fail("停车区缺少同源图像时间")
        pair=(image*1000,capture,stamps["odom_ms"])
        if not all(finite(t) and 0<=now-t<200 for t in pair):
            return fail("停车区观测或反馈时间异常")
        if self.last and any(t<b for t,b in zip(pair,self.last)):
            return fail("停车区观测时间倒退")
        if any(not finite(odom.get(k)) or abs(odom[k])>.01 for k in ("vx","vy","wz")):
            if self.frames:
                return fail("停车复核时仍在移动")
            return wait("等待里程计稳定")
        if (min(pair)<=self.entered or abs(pair[0]-pair[1])>1
                or (self.last and any(t==b for t,b in zip(pair,self.last)))):
            return wait("等待新的同源检测与深度")
        self.last=pair
        center=desk_surface(depth.get("map"),obs[0].get("bbox_norm"),cfg.arrival_distance_m)
        if center is None or abs(center-track.range_m)>.03:
            return fail("停车区深度不一致或存在额外近物")
        if self.frames and (abs(center-self.frames[0][1])>.02 or pair[0]-self.frames[-1][0]>=200):
            return fail("停车区测距或帧间隔不稳定")
        self.frames.append((pair[0],center))
        # Re-evaluate the stationary view with the original policy from a
        # separate, empty track. No motion proposed by this probe is sent.
        if self.native is None:
            self.native=policy.State(target="desk")
        probe=policy.decide_command(detections=objects,depth=depth,odom=odom,config=cfg,
            state=self.native,dt=dt,control_limits=nav._descriptor.get("limits"))
        if probe.status in (policy.FAILED,policy.STUCK) or any(probe.values or ()):
            return fail("独立复核未确认静止到达")
        if len(self.frames)<3 or pair[0]-self.frames[0][0]<100:
            # A terminal state would short-circuit the next independent observation.
            if probe.status==policy.ARRIVED:
                self.native=None
            return wait("停车区复核连续同源帧")
        if probe.status!=policy.ARRIVED:
            return wait("等待原生到达判定")
        other=self.native.tracker.track
        if (not other or not other.observed or other.state!="confirmed" or not other.range_known
                or self.native.tracker.bearing_only_on_reused_depth or probe.values is None
                or not finite(probe.distance_m) or not .8<=probe.distance_m<=cfg.arrival_distance_m
                or abs(probe.distance_m-center)>.03 or any(nav._published_twist)
                or time.time_ns()/1e6-min(pair)>=200):
            return fail("独立复核未通过")
        self.done=True
        self.reason="已停稳后原生复核到达（仅预览）"
        return replace(probe,reason=self.reason)
