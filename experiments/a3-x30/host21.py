"""Site binding for one supervised, already assigned 016 receiver.

Does not start a Driver, change live mode, or open a receiver. An independent
supervisor must supply the actual hold-to-run and stop interfaces.
"""
import time
from .link21 import FieldLink


def supervised(executor, node, read_receiver, held, release, confirm, *, preview=True):
    """Run with an existing ROS executor. Consume one site-owned receiver session.

    read_receiver() supplies current loco_servo info. held() is nonblocking.
    release() must stop the assigned receiver independently of the ROS sender.
    confirm() is a one-time local operator decision after target acquisition.
    """
    if type(preview) is not bool or not all(callable(x) for x in (read_receiver,held,release,confirm)):
        raise ValueError("site interfaces required")
    released=False
    def end():
        nonlocal released
        if not released:
            release()
            released=True
    link=None
    entered=False
    try:
        status=read_receiver()
        topic=status["input"]
        if not (status["dry_run"] is preview and held() is True and
                isinstance(topic,str) and (topic.startswith("/a3_016_verify/") if preview
                else topic=="/actucore/a3_016_live/cmd")):
            raise RuntimeError("receiver assignment mismatch")
        if node.count_publishers(topic)!=0:
            raise RuntimeError("publisher already present")
        from std_msgs.msg import String
        publisher=node.create_publisher(String,topic,1)
        if publisher.topic_name!=topic:
            raise RuntimeError("topic remap not allowed")
        limit=time.monotonic()+4
        while publisher.get_subscription_count()!=1 or node.count_publishers(topic)!=1:
            if (publisher.get_subscription_count()>1 or node.count_publishers(topic)>1
                    or held() is not True or time.monotonic()>=limit):
                raise RuntimeError("single receiver not confirmed")
            time.sleep(.02)
        link=FieldLink(executor,node,publisher,read_receiver,held,end)
        if link.preview is not preview:
            raise RuntimeError("receiver mode changed")
        with link:
            entered=True
            link.begin()
            limit=time.monotonic()+4
            while time.monotonic()<limit:
                if not link._guard():
                    raise RuntimeError("assignment lost during acquisition")
                with link.nav._obs_lock:
                    ready=len(link.nav.gate.recent)==5 and all(link.nav.gate.recent)
                if ready and link.nav.prep.result is not None:
                    break
                time.sleep(.02)
            else:
                raise RuntimeError("no stable target")
            if confirm() is not True or not link._guard():
                raise RuntimeError("not armed")
            link.arm()
            while link.monitor():
                time.sleep(.005)
            # The zero packet is not proof of physical standstill.
            if not link.events or link.events[-1][2] or not any(e[2] for e in link.events):
                raise RuntimeError("incomplete command sequence")
            # A protective stop or a failed policy can also publish a zero.
            with link.nav._lock:
                final=link.nav._last_decision
                track=link.nav._state.tracker.track
                if not (final and final.status=="arrived" and link.nav._state.arrived
                        and track and track.observed and track.state=="confirmed"
                        and track.range_known and track.range_m<=link.nav._config.arrival_distance_m
                        and not link.nav._state.tracker.bearing_only_on_reused_depth):
                    raise RuntimeError("zero without confirmed arrival")
            status=read_receiver()
            if (not link._same(status) or held() is not True or link.closed.is_set()
                    or node.count_publishers(topic)!=1 or publisher.get_subscription_count()!=1
                    or status.get("preview_velocity")!=[0]*6
                    or (status.get("last") or {}).get("verdict")!="applied"):
                raise RuntimeError("terminal zero not confirmed by receiver")
            return tuple(link.events)
    finally:
        try:
            end()
        finally:
            if not entered:
                node.destroy_node()
