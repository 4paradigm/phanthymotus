"""Turn a VOP objects stream into sparse occupancy transitions, not per-frame prompts."""

from __future__ import annotations

import itertools
import json
import math
import sys
import threading
import time

from utils.ros_lifecycle import dispose_node


_FIELDS = {
    "zone_name": {"type": "string", "default": "zone", "description": "事件中的区域名称"},
    "roi": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
            "minItems": 4, "maxItems": 4, "default": [0, 0, 1, 1],
            "description": "左上角为原点的 [左, 上, 右, 下]，宽高均至少 0.02"},
    "labels": {"type": "array", "items": {"type": "string"}, "minItems": 1,
               "default": ["person"], "description": "匹配的 VOP 类别"},
    "min_confidence": {"type": "number", "default": 0.3, "minimum": 0, "maximum": 1},
    "min_overlap": {"type": "number", "default": 0.15, "minimum": 0, "maximum": 1,
                    "description": "目标框落在区域内的最小面积比例"},
    "anchor": {"type": "string", "enum": ["center", "bottom"], "default": "center",
               "description": "center 按框中心或面积判断；bottom 按框底边中点（人的脚）判断"},
    "min_height": {"type": "number", "default": 0.0, "minimum": 0, "maximum": 1,
                   "description": "目标框高度占画面高度的下限（够近），0 不限"},
    "approach": {"type": "number", "default": 0.0, "minimum": 0, "maximum": 2,
                 "description": "目标在靠近：框高比它最小时增长的比例；从区域旁边走进来停下也算。0 不限"},
    "dwell_s": {"type": "number", "default": 3.0, "minimum": 0.2, "maximum": 60},
    "release_s": {"type": "number", "default": 1.5, "minimum": 0.2, "maximum": 60},
    "cooldown_s": {"type": "number", "default": 10.0, "minimum": 0, "maximum": 600},
    "wake_priority": {"type": "integer", "enum": [0, 1], "default": 1,
                      "description": "驻留事件：1 唤醒主 Agent，0 仅记录"},
}
_DEFAULTS = {key: field["default"] for key, field in _FIELDS.items()}
_NODE_SEQUENCE = itertools.count()


def _number(value) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _vector(value, length: int) -> bool:
    return isinstance(value, list) and len(value) == length and all(map(_number, value))


def _config(values: dict) -> dict:
    unknown = values.keys() - _FIELDS.keys()
    if unknown:
        raise ValueError(f"Unknown zone_watch settings: {sorted(unknown)}")
    cfg = {**_DEFAULTS, **values}
    for key, field in _FIELDS.items():
        if field["type"] == "number":
            value = cfg[key]
            low, high = field["minimum"], field.get("maximum", math.inf)
            if not _number(value) or not low <= value <= high:
                raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
    if cfg["anchor"] not in ("center", "bottom"):
        raise ValueError("anchor must be center or bottom")
    if type(cfg["wake_priority"]) is not int or cfg["wake_priority"] not in (0, 1):
        raise ValueError("wake_priority must be 0 or 1")
    name, labels, roi = cfg["zone_name"], cfg["labels"], cfg["roi"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("zone_name must be a non-empty string")
    if not isinstance(labels, list) or not labels or not all(
            isinstance(label, str) and label.strip() for label in labels):
        raise ValueError("labels must be a non-empty list of non-empty strings")
    if not _vector(roi, 4) or not all(0 <= v <= 1 for v in roi):
        raise ValueError("roi must be [left, top, right, bottom] in [0, 1]")
    # Subtracting decimal endpoints can round a valid 0.02 side down by a few ulps.
    side = min(roi[2] - roi[0], roi[3] - roi[1])
    if side < 0.02 and not math.isclose(side, 0.02, rel_tol=1e-14):
        raise ValueError("roi width and height must be at least 0.02")
    return {**cfg, "zone_name": name.strip(), "roi": list(roi),
            "labels": [label.strip().lower() for label in labels]}


def _match(obj: dict, size, cfg: dict):
    """Label, score, point, height, box and whether it is in the zone; None if unusable."""
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    label, score = obj["name"].strip().lower(), obj.get("confidence")
    if label not in cfg["labels"] or not _number(score) or not cfg["min_confidence"] <= score <= 1:
        return None

    left, top, right, bottom = cfg["roi"]
    pos, box = obj.get("position"), obj.get("bbox")
    point = height = part = None
    if _vector(pos, 2) and all(-1 <= v <= 1 for v in pos):
        point = [(v + 1) / 2 for v in pos]
    if (_vector(size, 2) and _vector(box, 4)
            and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
        w, h = size
        x1, y1, x2, y2 = box[0] / w, box[1] / h, box[2] / w, box[3] / h
        height, part = y2 - y1, (x1, y1, x2, y2)
        if cfg["anchor"] == "bottom":
            point = [(x1 + x2) / 2, y2]
        else:
            # The denominator is the target, not the ROI or the union of both.
            dx, dy = min(right, x2) - max(left, x1), min(bottom, y2) - max(top, y1)
            overlap = (dx / (x2 - x1)) * (dy / (y2 - y1))
            inside = dx > 0 and dy > 0 and (
                overlap >= cfg["min_overlap"] or math.isclose(overlap, cfg["min_overlap"]))
            point = point or [(x1 + x2) / 2, (y1 + y2) / 2]
    elif cfg["anchor"] == "bottom" or cfg["min_height"] or cfg["approach"]:
        return None  # Foot point and box height need a pixel bbox and image_size.
    if cfg["anchor"] == "bottom" or height is None:
        if not point:
            return None
        inside = left <= point[0] <= right and top <= point[1] <= bottom
    return label, score, point, height, part, inside


# Frame-to-frame limits for "the same target". Height ignores camera pan and tilt, so it
# tells two targets apart where position alone cannot when the robot turns its head.
# Empirical, not calibrated separately; the replay and on-robot walks used these values.
_MAX_SHIFT = 0.2
_MAX_SCALE = 1.5
# A target covered beyond this share of its box is measured too short, and grows back when it
# comes out again. In the entrance recordings covered people shrank to as little as 0.6.
_MAX_COVER = 0.2
# Someone coming in from the side has stopped once, for this long, they stay within this share
# of their own height sideways and their height within this share of itself. Walking past covers
# nearly three times that distance, near or far.
_STILL_SHIFT = 0.1
_STILL_S = 0.7


def _covered(box, others) -> bool:
    """Whether a taller target hides enough of this box to make its height unreliable."""
    x1, y1, x2, y2 = box
    for a1, b1, a2, b2 in others:
        if b2 - b1 > y2 - y1:
            dx, dy = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
            if dx > 0 and dy > 0 and dx * dy > _MAX_COVER * (x2 - x1) * (y2 - y1):
                return True
    return False


class ZoneTracker:
    """One occupancy state for the zone; with `approach`, each newcomer also fires once."""

    def __init__(self, **settings):
        self.config = _config(settings)
        self.state = "idle"
        self.since = self.last_hit = self.last_input = self.cooldown_until = 0.0
        # Per followed target: label, x, height, low (smallest uncovered height), at (last seen),
        # since / hit_at (first and last hit of this visit), told (covered by a dwell event),
        # met (an event was about it, not just about someone it came with),
        # near (largest height and width since told), away_at,
        # inside_at (last seen in the zone), beside (seen outside it since the last event),
        # still_x / still_height / still_at (where, how tall and since when it has stood still).
        self.targets = []
        self.hit_count = self.dwell_count = 0
        self.last_event = None

    def _clear(self, reason: str) -> dict | None:
        active = self.state == "active"
        self.state = "idle"
        if active:
            self.last_event = {
                "event": "zone_cleared", "priority": 0, "log_type": True,
                "zone": self.last_event["zone"], "reason": reason,
                "held_s": round(self.last_hit - self.since, 3), "timestamp": time.time(),
            }
            return self.last_event

    def _follow(self, seen: list, now: float) -> list:
        """The followed target behind each seen one, None without a bbox."""
        old = [t for t in self.targets if now < t["at"] + self.config["release_s"]]
        pairs = []
        for i, (label, _, point, height, *_) in enumerate(seen):
            for j, t in enumerate(old):
                if height is None or label != t["label"]:
                    continue
                shift = abs(point[0] - t["x"])
                scale = max(height, t["height"]) / min(height, t["height"])
                if shift <= _MAX_SHIFT and scale <= _MAX_SCALE:
                    pairs.append((shift / _MAX_SHIFT + (scale - 1) / (_MAX_SCALE - 1), i, j))
        match = {}
        for _, i, j in sorted(pairs):
            if i not in match and j not in match.values():
                match[i] = j
        followed = []
        boxes = [hit[4] for hit in seen if hit[4]]
        for i, (label, _, point, height, box, inside) in enumerate(seen):
            if height is None:
                followed.append(None)
                continue
            t = old[match[i]] if i in match else {
                "label": label, "low": None, "since": None, "hit_at": None, "told": False,
                "met": False, "near": (0, 0), "away_at": None, "inside_at": None,
                "beside": False, "still_x": point[0], "still_height": height,
                "still_at": now}
            t.update(x=point[0], height=height, at=now)
            # Walking straight away hardly moves sideways either; there the height changes.
            if (abs(t["x"] - t["still_x"]) > _STILL_SHIFT * height
                    or abs(height - t["still_height"]) > _STILL_SHIFT * t["still_height"]):
                t.update(still_x=t["x"], still_height=height, still_at=now)
            followed.append(t)
            if not inside:
                t["beside"] = True
                continue
            if t["inside_at"] is not None and now >= t["inside_at"] + self.config["release_s"]:
                t["low"] = None  # Growth from an earlier visit says nothing about this one.
            t["inside_at"] = now
            if not _covered(box, boxes):
                t["low"] = min(height, t["low"] or height)
                self._step_away(t, box, now)
        self.targets = ([t for t in followed if t]
                        + [t for j, t in enumerate(old) if j not in match.values()])
        return followed

    def _step_away(self, t: dict, box, now: float) -> None:
        """Make a told target who clearly backed off count as new when it approaches again."""
        size = (t["height"], box[2] - box[0])
        if not t["told"] or not self.config["approach"]:
            return
        t["near"] = tuple(map(max, t["near"], size))
        # Both sides shrink with distance; bending down or turning sideways changes only one.
        if any(side * (1 + self.config["approach"]) > near for side, near in zip(size, t["near"])):
            t["away_at"] = None
        elif t["away_at"] is None:
            t["away_at"] = now
        elif now >= t["away_at"] + self.config["dwell_s"]:
            t.update(told=False, since=now, low=t["height"], beside=False)

    @staticmethod
    def _tell(t: dict) -> None:
        if not t["told"]:
            t.update(told=True, near=(0, 0), away_at=None, beside=False)

    def _grown(self, height, t: dict) -> bool:
        return bool(t["low"]) and height / t["low"] - 1 >= self.config["approach"]

    def _arrived(self, height, t: dict | None, now: float) -> bool:
        """Whether a target came to the zone, rather than passing by or having been there."""
        if not self.config["approach"]:
            return True
        if not t:
            return False
        # From the side the distance hardly changes, so the box does not grow.
        return self._grown(height, t) or t["beside"] and now >= t["still_at"] + _STILL_S

    def _newcomers(self, ready: list, now: float) -> list:
        """Ready targets no event has covered yet, for a zone that is already occupied."""
        if not self.config["approach"]:
            return []  # Only approach tells a newcomer from someone already standing there.
        if now < self.cooldown_until:
            for hit in ready:
                self._tell(hit[-1])  # Came with, or right behind, whoever just fired.
            return []
        newcomers = []
        for hit in ready:
            t = hit[-1]
            if t["told"] or now < t["since"] + self.config["dwell_s"]:
                continue
            # People standing together keep stepping out of the zone and back in. Whoever joins
            # someone there from the side is taken for one of them, not for a new arrival.
            # Someone covered for a moment is still there: their last sighting was in the zone.
            if not self._grown(hit[3], t) and any(
                    other is not t and other["hit_at"] == other["at"] for other in self.targets):
                self._tell(t)
            else:
                newcomers.append(hit)
        return newcomers

    def tick(self, now: float) -> dict | None:
        if self.state != "idle" and now > self.last_input + self.config["release_s"]:
            return self._clear("input_timeout")

    def update(self, frame: dict, now: float) -> dict | None:
        # Check the gap here too: a resumed stream can beat the next timer tick.
        event = self.tick(now)
        if not isinstance(frame, dict) or not isinstance(frame.get("objects"), list):
            return event
        cfg = self.config
        seen = [hit for obj in frame["objects"]
                if (hit := _match(obj, frame.get("image_size"), cfg))]
        # Follow targets before these cuts: they come from far away, or from beside the zone.
        hits = [(*hit, target) for hit, target in zip(seen, self._follow(seen, now))
                if hit[5] and (hit[3] is None or hit[3] >= cfg["min_height"])]
        for *_, target in hits:
            if target:
                if target["since"] is None or now >= target["hit_at"] + cfg["release_s"]:
                    target.update(since=now, told=False)  # First hit, or back after leaving.
                target["hit_at"] = now
        if (self.state != "idle" and (not hits or self.last_input > self.last_hit)
                and now >= self.last_hit + cfg["release_s"]):
            event = self._clear("departed")
        self.last_input = now
        if not hits:
            return event

        self.hit_count += 1
        self.last_hit = now
        if self.state == "idle":
            self.state = "candidate"
            self.since = now
            return event  # Even many objects on the first frame are only one sighting.
        ready = [hit for hit in hits if self._arrived(hit[3], hit[-1], now)]
        since = self.since
        if self.state == "active":
            ready = self._newcomers(ready, now)
            since = ready and max(ready, key=lambda hit: hit[1])[-1]["since"]
        elif now < since + cfg["dwell_s"] or now < self.cooldown_until:
            return event
        if not ready:
            return event
        self.state = "active"
        self.cooldown_until = now + cfg["cooldown_s"]
        label, score, point, height, *_, target = max(ready, key=lambda hit: hit[1])
        returning = all(hit[-1] and hit[-1]["met"] for hit in ready)
        for hit in ready:
            if hit[-1]:
                self._tell(hit[-1])
                hit[-1]["met"] = True
        self.dwell_count += 1
        self.last_event = {
            "event": "zone_dwell", "priority": cfg["wake_priority"], "log_type": True,
            "zone": cfg["zone_name"], "label": label, "count": len(hits),
            "dwell_s": round(now - since, 3), "confidence": score,
            "position_norm": point, "timestamp": time.time(),
        }
        if cfg["approach"]:
            self.last_event["returning"] = returning
        if height is not None:
            self.last_event["height_norm"] = round(height, 3)
            self.last_event["growth"] = round(height / (target["low"] or height) - 1, 3)
        return self.last_event


def _output(topic: str) -> str:
    return topic + "/zone_events"


def _topics(topic: str) -> dict:
    return {
        "topic_in": [{"topic": topic, "format": "data/json"}] if topic else [],
        "topic_out": [{"topic": _output(topic), "format": "data/json"}] if topic else [],
    }


class _Instance:
    """Bind one tracker to one ROS node, only on an explicit start."""

    def __init__(self, topic: str, settings: dict):
        self.topic = topic
        self.tracker = ZoneTracker(**settings)
        self.lock = threading.RLock()
        self.retired = threading.Event()
        self.node = None

    def start(self, executor) -> None:
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        from utils.qos import CAMERA_QOS

        with self.lock:
            if self.retired.is_set() or self.node is not None:
                return
            self.node = Node(f"zone_watch_{next(_NODE_SEQUENCE)}")
            qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=10,
                             history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE)
            self.publisher = self.node.create_publisher(String, _output(self.topic), qos)
            self.node.create_subscription(String, self.topic, self._process, CAMERA_QOS)
            self.node.create_timer(0.25, self._process)
            executor.add_node(self.node)

    def _process(self, msg=None) -> None:
        if msg is not None:
            try:
                frame = json.loads(msg.data)
            except (ValueError, TypeError, RecursionError):
                return  # Invalid JSON is not evidence the VOP stream is alive.
        with self.lock:
            if self.retired.is_set():
                return
            now = time.monotonic()
            event = self.tracker.tick(now) if msg is None else self.tracker.update(frame, now)
            if event:
                from std_msgs.msg import String
                result = String()
                result.data = json.dumps(event, ensure_ascii=False)
                self.publisher.publish(result)

    def stop(self, executor) -> None:
        self.retired.set()
        with self.lock:
            node, self.node = self.node, None
        if node is not None:
            # Outside the lock: an in-flight callback may be waiting for it.
            # destroy_node releases the timer and subscription after executor removal.
            dispose_node(executor, node)

    def configure(self, changes: dict) -> dict:
        with self.lock:
            tracker = self.tracker
            cfg = _config({**tracker.config, **changes})
            if cfg != tracker.config and tracker.state == "candidate":
                tracker.state = "idle"  # Never count time observed under a different ROI.
            if cfg != tracker.config:
                tracker.targets = []
            tracker.config = cfg
            return cfg

    def info(self) -> dict:
        with self.lock:
            tracker = self.tracker
            return {
                "state": "running" if self.node else "loading", **_topics(self.topic),
                "config": tracker.config, "zone_state": tracker.state,
                "hit_count": tracker.hit_count, "dwell_count": tracker.dwell_count,
                "last_event": tracker.last_event,
            }


class ZoneWatchPlugin:
    PREFIX = "zone_watch"

    def __init__(self, plugin_cfg: dict, executor):
        self._defaults = _config({k: v for k, v in plugin_cfg.items() if k != "enabled"})
        self._executor = executor
        self._lock = threading.RLock()
        self._instances = {}
        self._overrides = {}

    def get_tools(self) -> list:
        return [{
            "name": self.PREFIX, "type": "processor", "multiInstance": True,
            "description": "监测 VOP 目标在指定区域内的驻留与离开，仅在状态变化时发事件。",
            "inputSchema": {
                "type": "object", "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["start", "stop", "info", "config"]},
                    "input_topic": {"type": "string", "description": "VOP /objects，start 必填"},
                },
                "x-action-params": {
                    "start": {"params": ["input_topic"], "required": ["input_topic"],
                              "description": "开始监测"},
                    "stop": {"params": [], "description": "停止监测"},
                    "info": {"params": [], "description": "查看状态、配置和最近一次事件"},
                    "config": {"params": [], "description": "更新配置"},
                },
            },
            "configSchema": {"type": "object", "properties": {
                key: {**field, "scope": "instance", "default": self._defaults[key]}
                for key, field in _FIELDS.items()
            }},
            "topic_in": [{"format": "data/json", "desc": "VOP /objects"}],
            "topic_out": [{"format": "data/json", "desc": "{input_topic}/zone_events"}],
        }]

    def _settings(self, key: str) -> dict:
        return {**self._defaults, **self._overrides.get(key, {})}

    def _start(self, key: str, topic: str, changes: dict) -> dict:
        if not topic.strip():
            raise ValueError("input_topic is required for start")
        with self._lock:
            old = self._instances.get(key)
            if old and old.topic == topic:
                if changes:
                    old.configure(changes)
                return old.info()
            instance = _Instance(topic, {**self._settings(key), **changes})
            self._instances[key] = instance  # A concurrent stop can retire it during setup.
        if old:
            old.stop(self._executor)
        try:
            instance.start(self._executor)
        except Exception:
            with self._lock:
                if self._instances.get(key) is instance:
                    del self._instances[key]
            instance.stop(self._executor)
            raise
        return {"state": "idle"} if instance.retired.is_set() else instance.info()

    def _stop(self, key: str) -> dict:
        with self._lock:
            if key:
                removed = [self._instances.pop(key)] if key in self._instances else []
            else:
                removed = list(self._instances.values())
                self._instances.clear()
        for instance in removed:
            instance.stop(self._executor)
        return {"state": "idle"}

    def _configure(self, key: str, changes: dict) -> dict:
        with self._lock:
            cfg = _config({**self._settings(key), **changes})
            if key:
                # Canvas can send per-instance settings before the project starts.
                self._overrides.setdefault(key, {}).update({k: cfg[k] for k in changes})
                if key in self._instances:
                    cfg = self._instances[key].configure(changes)
            else:
                self._defaults = cfg
                for name, instance in self._instances.items():
                    instance.configure({k: v for k, v in changes.items()
                                        if k not in self._overrides.get(name, {})})
            return {"status": "configured", "config": cfg}

    def _info(self, key: str, topic: str) -> dict:
        with self._lock:
            snapshot = dict(self._instances)
            cfg = self._settings(key)
        instances = {name: item.info() for name, item in snapshot.items()}
        info = {"name": "ZoneWatch", "instances": instances, "config": cfg,
                "state": "idle", **_topics(topic)}
        if key in instances:
            info.update(instances[key])
        elif not key and len(instances) == 1:
            info.update(next(iter(instances.values())))
        elif not key and instances:
            info["state"] = "running"
            for port in ("topic_in", "topic_out"):
                info[port] = [t for item in instances.values() for t in item[port]]
        return info

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        topic = args.get("input_topic", "")
        if not isinstance(topic, str) or not isinstance(args.get("instance_id", ""), str):
            raise ValueError("input_topic and instance_id must be strings")
        topics = args.get("input_topics", [])
        if not isinstance(topics, list) or not all(isinstance(t, str) and t.strip() for t in topics):
            raise ValueError("input_topics must be a list of non-empty strings")
        if topics:
            # Canvas can send both forms, with input_topic naming only the first wire.
            topic = topic or topics[0]
            if any(t != topic for t in topics):
                raise ValueError("input_topic and input_topics must name a single topic")
        key = args.get("instance_id") or topic
        # Core adds wiring metadata (camera_info, control_interface, ...) to these calls.
        changes = {k: v for k, v in args.items() if k in _FIELDS}
        if action == "info":
            return self._info(key, topic)
        if action == "stop":
            return self._stop(key)
        if action == "config":
            # ValueError must reach JSON-RPC: Core checks it before auto-starting a card.
            return self._configure(key, changes)
        if action == "start":
            return self._start(key, topic, changes)

    def shutdown(self) -> None:
        self._stop("")
