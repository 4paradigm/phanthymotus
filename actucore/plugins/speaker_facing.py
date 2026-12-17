"""Bounded audiovisual alignment. Dry run only: computes the turn, publishes nothing."""
import json
import logging
import math
import threading
import time
from uuid import uuid4

from .control_stream.acp import post_completion
from .control_stream.yaw import YawLimits, validate


class SpeakerFacingPlugin:
    PREFIX = "speaker"
    NAME = "facing"
    TOOL = f"{PREFIX}_{NAME}"

    def __init__(self, cfg, executor):
        self.executor = executor
        self.lock = threading.RLock()
        self.node = self.action_id = self.event = None
        self.yaw = 0.
        self.last_result = {}
        self.callback = post_completion

    def get_tools(self):
        return [{"name": self.NAME, "type": "processor", "multiInstance": False,
                 "description": "面向当前可见发言人，原地转向。本版本仅空跑：只计算转向，不下发运动。",
                 "topic_in": [{"format": "data/json", "schema": "motus.visible_speaker/1",
                               "desc": "motus.visible_speaker/1"}],
                 "inputSchema": {"type": "object", "required": ["action"],
                     "properties": {
                         "action": {"type": "string", "enum": ["start", "follow", "cancel", "stop", "info"]},
                         "control_interface": {"type": "object"},
                         "seconds": {"type": "integer", "minimum": 1, "maximum": 60, "default": 30},
                         "dry_run": {"type": "boolean", "default": True}},
                     "x-resource": ["base"],
                     "x-action-params": {
                         "follow": {"params": ["seconds", "dry_run"],
                                    "description": "持续对准发言人（空跑），限时 1–60 秒"},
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
                if not dry:
                    # Live follows land in a follow-up PR, behind supervised
                    # stop, direction traces and hardware validation. No
                    # runtime bypass in this one.
                    return {"state": "error", "error": "Dry run only pending hardware validation"}
                self.event = None
                self.latest_stamp = -math.inf
                self.yaw = 0.
                self.target = None
                self.focus = None
                self.focus_seen = 0.
                self.observed_speaker = False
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
                    "last_result": dict(self.last_result)}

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
        # Negotiating against the descriptor now means the live PR only adds a
        # publisher — the contract check and its failure modes stay identical.
        self.bounds = validate(descriptor) if descriptor else YawLimits(.30, 0., .04, 200, .25)
        self.node = node = Node("speaker_facing")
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
                now = time.time()
                if (e["schema"] != "motus.visible_speaker/1" or type(ts) not in (float, int)
                        # .05 earliness tolerates a producer clock slightly fast.
                        or not self.started <= ts <= now + .05
                        or now - ts > self.bounds.age
                        or ts <= self.latest_stamp):
                    return  # Dropped frames never refresh the stream watchdog.
                if e["reason"] == "speaking":
                    if (e["audio"] != "speech" or type(e["target"]) is not int or e["target"] < 1
                            or type(e["x"]) not in (float, int) or not 0 <= e["x"] <= 1):
                        raise ValueError()
                    self.observed_speaker = True
                self.latest_stamp = ts
                self.event, self.last_seen = e, time.monotonic()
            except (ValueError, KeyError, TypeError, OverflowError):
                self.event = None  # Neutral until fresh input or timeout.

    def _turn(self, now):
        e = self.event
        if not e or not -.05 <= now-e["timestamp"] <= self.bounds.age or e["reason"] != "speaking":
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
        # While deciding, hold the simulated yaw instead of replaying an old
        # command.
        if (self.focus is not None and self.focus != key and now - self.focus_seen < 2.
                and e["timestamp"] - self.first_stamp < .35):
            return 0.
        self.focus, self.focus_seen = key, e["timestamp"]
        error = .5 - e["x"]
        if abs(error) <= (.055 if self.yaw else .10) or error*self.yaw < 0:
            return 0.
        return math.copysign(min(self.bounds.cap, max(self.bounds.floor, abs(error)),
                                 max(self.bounds.floor, abs(self.yaw) + self.bounds.step)), error)

    def tick(self, node):
        with self.lock:
            if node is not self.node or not self.action_id:
                return
            now = time.monotonic()
            if now-self.last_seen >= 1. or (now >= self.deadline and self.event is None):
                return self._finish("stream_timeout")
            if now >= self.deadline:
                return self._finish("duration_elapsed")
            # The simulated turn is the only output, read back via info's
            # proposed_yaw_rad_s.
            self.yaw = self._turn(time.time())

    def _finish(self, reason):
        if not self.action_id:
            return
        action_id, self.action_id = self.action_id, None
        self.yaw = 0.
        status = "completed" if reason == "duration_elapsed" else "failed"
        self.last_result = {"reason": reason, "dry_run": True,
                            "observed_speaker": self.observed_speaker, "physical_stop_confirmed": False}
        payload = dict(action_id=action_id, tool=self.TOOL, status=status,
                       result=self.last_result, ts=time.time())
        threading.Thread(target=self._report, args=(payload,), daemon=True).start()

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
