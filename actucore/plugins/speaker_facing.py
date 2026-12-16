"""Bounded audiovisual alignment. Emits only standard base twists."""
import json
import logging
import math
import os
import ssl
import threading
import time
import urllib.request
from urllib.parse import urlsplit
from uuid import uuid4

from . import control_stream

TOPIC = "/actucore/speaker_facing/cmd"
TOOL = "speaker_facing"
AXES = ["vx", "vy", "vz", "wx", "wy", "wz"]


def validate(d):
    problems = control_stream.check({"control_mode": "twist", "action_dim": 6, "control_hz": 10}, d)
    if (problems or d.get("mode") != "twist" or d.get("dof") != 6 or d.get("frame") != "base_link"
            or d.get("joint_names") != AXES or d.get("units", {}).get("angular") != "rad/s"):
        raise ValueError("Connect a base_link twist actuator with ordered vx..wz axes")
    limits, rate = d["limits"], d["rate"]
    if not (limits["lower"][5] <= -.2 and limits["upper"][5] >= .2
            and 0 <= limits["min_magnitude"][5] <= .2 <= limits["max_delta_per_step"][5]
            and limits["zero_immediate"] is True and 10 <= rate["max_hz"]
            and 150 <= rate["watchdog_ms"] <= 500 and rate["max_obs_age_ms"] >= 250
            and rate["max_command_ttl_ms"] >= 200):
        raise ValueError("Incompatible yaw limits, brake or watchdog")
    return min(.30, -limits["lower"][5], limits["upper"][5])


def post_completion(payload):
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
    context = ssl.create_default_context()
    if urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1"):
        # Agent Core uses a self-signed certificate on loopback.
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url.rstrip("/") + "/api/acp/complete",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2, context=context) as response:
        response.read()


class SpeakerFacingPlugin:
    PREFIX = "speaker"

    def __init__(self, cfg, executor):
        self.executor = executor
        self.allow_live = cfg.get("allow_live") is True
        self.lock = threading.RLock()
        self.node = self.action_id = self.event = None
        self.seq = 0
        self.yaw = 0.
        self.last_result = {}
        self.callback = post_completion

    def get_tools(self):
        return [{"name": "facing", "type": "processor", "multiInstance": False,
                 "description": "面向当前可见发言人，仅原地旋转。默认空跑。",
                 "topic_in": [{"format": "data/json", "desc": "motus.visible_speaker/1"}],
                 "topic_out": [{"format": "control/velocity", "topic": TOPIC,
                                "desc": "motus.control/1 twist"}],
                 "inputSchema": {"type": "object", "required": ["action"],
                     "properties": {
                         "action": {"type": "string", "enum": ["start", "follow", "cancel", "stop", "info"]},
                         "control_interface": {"type": "object"},
                         "seconds": {"type": "integer", "minimum": 1, "maximum": 60, "default": 30},
                         "dry_run": {"type": "boolean", "default": True},
                         "confirm_hardware": {"type": "boolean", "default": False}},
                     "x-resource": ["base"], "x-is-dangerous": True,
                     "x-action-params": {
                         "follow": {"params": ["seconds", "dry_run", "confirm_hardware"],
                                    "description": "持续对准发言人，限时 1–60 秒"},
                         "cancel": {"params": [], "description": "停止本次对准"}},
                     "x-hooks": {k: {"action": "cancel"} for k in
                                 ("on_interrupt_all", "on_interrupt_motion")},
                     "x-completion": {"actions": ["follow"], "timeout": 75}}}]

    def dispatch(self, name, args):
        with self.lock:
            action = args.get("action")
            if action == "start":
                if self.node:
                    return {"state": "error", "error": "Stop before rewiring"}
                try:
                    self._connect(args)
                except Exception as exc:
                    self.stop()
                    return {"state": "error", "error": str(exc)}
            elif action == "follow":
                if not self.node or self.action_id:
                    return {"state": "error", "error": "Not ready or already following"}
                secs, dry = args.get("seconds", 30), args.get("dry_run", True)
                if type(secs) is not int or not 1 <= secs <= 60 or type(dry) is not bool:
                    return {"state": "error", "error": "Invalid duration or dry_run"}
                if not dry and (not self.allow_live or args.get("confirm_hardware") is not True or not self.live):
                    return {"state": "error", "error": "Live downstream and confirmation required"}
                self.event = None
                self.yaw = 0.
                self.target = None
                self.focus = None
                self.focus_seen = 0.
                self.observed_speaker = False
                self.dry = dry
                self.started = time.time()
                self.last_seen = time.monotonic()
                self.deadline = self.last_seen + secs
                self.action_id = "speaker_" + uuid4().hex
                return {"state": "running", "accepted": True, "action_id": self.action_id}
            elif action == "cancel":
                self._finish("cancelled")
            elif action == "stop":
                self.stop()
            elif action != "info":
                return {"error": "Unknown action"}
            return {"state": "running" if self.action_id else "ready" if self.node else "idle",
                    "active_id": self.action_id, "proposed_yaw_rad_s": self.yaw,
                    "last_result": dict(self.last_result), "topic_out": self.get_tools()[0]["topic_out"]}

    def _connect(self, args):
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from std_msgs.msg import String

        topics = set(args.get("input_topics") or [])
        if args.get("input_topic"):
            topics.add(args["input_topic"])
        if len(topics) != 1:
            raise ValueError("Wire one visible speaker event topic")
        descriptor = args.get("control_interface") or {}
        self.limit = validate(descriptor) if descriptor else .30
        self.live = descriptor.get("dry_run") is False
        self.node = node = Node("speaker_facing")
        publisher = node.create_publisher(String, TOPIC, 1)
        self.send = lambda data: publisher.publish(String(data=json.dumps(data, allow_nan=False)))
        node.create_subscription(String, topics.pop(), lambda msg: self.receive(node, msg.data),
                                 qos_profile_sensor_data)
        node.create_timer(.1, lambda: self.tick(node))
        self.executor.add_node(node)

    def receive(self, node, raw):
        with self.lock:
            if node is not self.node or not self.action_id:
                return
            try:
                e = json.loads(raw)
                ts = e["timestamp"]
                # Inference may have started before follow was accepted.
                if type(ts) in (int, float) and ts < self.started and self.event is None:
                    return
                if (e["schema"] != "motus.visible_speaker/1" or type(ts) not in (float, int)
                        or not self.started <= ts <= time.time() or time.time()-ts > .25
                        or (self.event and ts <= self.event["timestamp"])):
                    raise ValueError()
                if not self.dry and e.get("reference") is not True:
                    raise ValueError()
                if e["reason"] == "speaking":
                    if (e["audio"] != "speech" or type(e["target"]) is not int or e["target"] < 1
                            or type(e["x"]) not in (float, int) or not 0 <= e["x"] <= 1):
                        raise ValueError()
                    self.observed_speaker = True
                self.event, self.last_seen = e, time.monotonic()
            except (ValueError, KeyError, TypeError, OverflowError):
                self._finish("invalid_event")

    def _turn(self, now):
        e = self.event
        if not e or not 0 <= now-e["timestamp"] <= .25 or e["reason"] != "speaking":
            self.target = None
            return 0.
        key = (e.get("track_epoch"), e["target"])
        if self.target != key:
            self.target = key
            self.first_stamp = e["timestamp"]
            return 0.
        if self.first_stamp == e["timestamp"]:
            return 0.
        # Switching within a conversation needs sustained, fresh evidence.
        # While deciding, hold orientation without replaying an old command.
        if (self.focus is not None and self.focus != key and now - self.focus_seen < 2.
                and e["timestamp"] - self.first_stamp < .35):
            return 0.
        self.focus, self.focus_seen = key, e["timestamp"]
        error = .5 - e["x"]
        if abs(error) <= (.055 if self.yaw else .10) or error*self.yaw < 0:
            return 0.
        return math.copysign(min(self.limit, max(.2, abs(error)), max(.2, abs(self.yaw)+.04)), error)

    def _emit(self, yaw):
        if self.dry:
            return
        self.seq += 1
        now = int(time.time()*1000)
        self.send(control_stream.build(seq=self.seq, source="mcp__actucore__speaker_facing",
                  mode="twist", dof=6, values=[0., 0., 0., 0., 0., yaw],
                  stamp_ms=now, obs_stamp_ms=int(self.event["timestamp"]*1000) if yaw else now,
                  ttl_ms=200))

    def tick(self, node):
        with self.lock:
            if node is not self.node or not self.action_id:
                return
            now = time.monotonic()
            if now-self.last_seen >= 1. or (now >= self.deadline and self.event is None):
                return self._finish("stream_timeout")
            if now >= self.deadline:
                return self._finish("duration_elapsed")
            self.yaw = self._turn(time.time())
            try:
                self._emit(self.yaw)
            except Exception:
                self._finish("publish_failed")

    def _finish(self, reason):
        if not self.action_id:
            return
        action_id, self.action_id = self.action_id, None
        self.yaw = 0.
        try:
            self._emit(0.)
        except Exception:
            reason = "brake_publish_failed"
        status = "completed" if reason == "duration_elapsed" else "failed"
        self.last_result = {"reason": reason, "dry_run": self.dry,
                            "observed_speaker": self.observed_speaker, "physical_stop_confirmed": False}
        payload = dict(action_id=action_id, tool=TOOL, status=status,
                       result=self.last_result, ts=time.time())
        threading.Thread(target=self._report, args=(payload,), daemon=False).start()

    def _report(self, payload):
        for delay in (.1, .3, 1.):
            time.sleep(delay)
            try:
                self.callback(payload)
                return
            except Exception:
                logging.exception("ACP delivery failed for %s", payload["action_id"])

    def stop(self):
        with self.lock:
            self._finish("stopped")
            if self.node:
                node, self.node = self.node, None
                self.executor.remove_node(node)
                node.destroy_node()

    shutdown = stop
