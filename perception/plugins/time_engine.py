"""One-shot, interval and local daily events for the canvas data bus."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # JetPack 5 (Python 3.8)
    from backports.zoneinfo import ZoneInfo, ZoneInfoNotFoundError

log = logging.getLogger(__name__)

PREFIX = "time_engine"
TOPIC = "/perception/time_engine/events"
PORT = {"format": "data/json", "topic": TOPIC, "desc": "到期事件"}
DEFAULT_ZONE = "Asia/Shanghai"
MAX_TIMERS = 128

ACTIONS = {
    "now": {"params": ["timezone"], "required": [], "readOnly": True,
            "description": "查询指定 IANA 时区的当前时间。"},
    "schedule_once": {"params": ["at", "label"], "required": ["at"], "readOnly": False,
                      "description": "在指定时间触发一次。at 必须包含时区偏移，例如 +08:00。"},
    "schedule_interval": {"params": ["interval_s", "label"], "required": ["interval_s"],
                          "readOnly": False, "description": "每隔指定秒数触发，第一次在一个间隔之后。"},
    "schedule_daily": {"params": ["local_time", "timezone", "label"], "required": ["local_time"],
                       "readOnly": False, "description": "按指定时区每日在本地时间触发。"},
    "list_timers": {"params": [], "required": [], "readOnly": True,
                    "description": "列出待触发的计时器和预计下次运行时间。"},
    "cancel_timer": {"params": ["timer_id"], "required": ["timer_id"], "readOnly": False,
                     "description": "按编号取消计时器。"},
}

TOOLS = [{
    "name": PREFIX, "type": "processor", "multiInstance": False,
    "description": "通用时间引擎。查询时间并把一次性、固定间隔和每日到期事件发布到画布。",
    "topic_out": [PORT],
    "inputSchema": {
        "type": "object", "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": ["start", "stop", "info", *ACTIONS]},
            "at": {"type": "string", "description": "带时区偏移的 ISO 8601 时间"},
            "interval_s": {"type": "integer", "minimum": 1, "maximum": 604800,
                           "description": "间隔（秒）"},
            "local_time": {"type": "string", "description": "24 小时制 HH:MM"},
            "timezone": {"type": "string", "description": "IANA 时区，例如 Asia/Shanghai"},
            "label": {"type": "string", "maxLength": 120, "description": "事件标签"},
            "timer_id": {"type": "string", "description": "创建计时器返回的编号"},
        },
        "x-action-params": ACTIONS,
    },
}]


@dataclass
class _Timer:
    kind: str
    label: str
    deadline: float
    interval: int = 0
    local_time: str = ""
    zone: ZoneInfo = None

    def scheduled_at(self, wall: float, monotonic: float) -> float:
        if self.interval:
            return wall + (self.deadline - monotonic)
        return self.deadline


def _zone(value) -> ZoneInfo:
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise ValueError("请填写有效的 IANA 时区")
    try:
        return ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("未知的 IANA 时区或缺少时区数据") from None


def _next_daily(local_time: str, zone: ZoneInfo, after: float) -> float:
    if not isinstance(local_time, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", local_time):
        raise ValueError("local_time 应使用 HH:MM")
    hour, minute = map(int, local_time.split(":"))
    day = datetime.fromtimestamp(after, zone).date()
    for offset in range(3):
        date = day + timedelta(days=offset)
        local = datetime(date.year, date.month, date.day, hour, minute)
        candidate = local.replace(tzinfo=zone, fold=0).timestamp()
        restored = datetime.fromtimestamp(candidate, zone).replace(tzinfo=None)
        if restored == local and candidate > after:
            return candidate
    raise ValueError("无法计算下一次每日触发时间")


def _dependencies():
    from rclpy import create_node
    from std_msgs.msg import String
    return create_node, String


class TimeEnginePlugin:
    PREFIX = PREFIX

    def __init__(self, cfg: dict):
        self._timezone = cfg.get("timezone", DEFAULT_ZONE)
        self._condition = threading.Condition()
        self._control = threading.Lock()
        self._timers = {}
        self._node = self._worker = self._publish = None
        self._closed = False
        self._published = 0
        self._failed = 0

    def get_tools(self) -> list:
        return TOOLS

    def dispatch(self, name: str, args: dict):
        action = args.get("action") if name == PREFIX else name
        try:
            if action == "now":
                zone = _zone(args.get("timezone", self._timezone))
                stamp = time.time()
                return {"ok": True, "timezone": zone.key,
                        "local_time": datetime.fromtimestamp(stamp, zone).isoformat(), "unix_s": stamp}
            if action in ("start", "stop"):
                with self._control:
                    if self._closed:
                        return {"ok": False, "error": "时间引擎已关闭"}
                    if action == "start":
                        return self._start()
                    self._stop()
                    return {"ok": True, "state": "idle"}
            with self._condition:
                if action == "info":
                    return self._info()
                if action == "list_timers":
                    wall, monotonic = time.time(), time.monotonic()
                    timers = [self._describe(key, timer, wall, monotonic)
                              for key, timer in self._timers.items()]
                    timers.sort(key=lambda timer: timer["next_run_unix_s"])
                    return {"ok": True, "timers": timers}
                if action == "cancel_timer":
                    key = args.get("timer_id")
                    if not isinstance(key, str) or not key:
                        raise ValueError("请填写计时器编号")
                    removed = self._timers.pop(key, None) is not None
                    self._condition.notify()
                    return {"ok": True, "removed": removed}
                if action in ("schedule_once", "schedule_interval", "schedule_daily"):
                    return self._schedule(action, args)
        except (ValueError, OverflowError, OSError) as error:
            return {"ok": False, "error": str(error)}
        return None

    def _info(self) -> dict:
        return {"ok": True, "state": "running" if self._node else "idle",
                "topic_out": [PORT], "pending": len(self._timers),
                "published": self._published, "publish_failed": self._failed,
                "default_timezone": self._timezone}

    @staticmethod
    def _describe(key, timer, wall, monotonic) -> dict:
        return {"timer_id": key, "kind": timer.kind, "label": timer.label,
                "next_run_unix_s": timer.scheduled_at(wall, monotonic),
                **({"interval_s": timer.interval} if timer.interval else {}),
                **({"timezone": timer.zone.key, "local_time": timer.local_time} if timer.zone else {})}

    def _schedule(self, action: str, args: dict) -> dict:
        if not self._node:
            raise ValueError("请先启动时间引擎")
        if len(self._timers) >= MAX_TIMERS:
            raise ValueError("计时器数量已达上限")
        wall, monotonic = time.time(), time.monotonic()
        label = args.get("label", "")
        if not isinstance(label, str) or len(label) > 120:
            raise ValueError("label 最多 120 字")
        if action == "schedule_once":
            raw = args.get("at")
            if not isinstance(raw, str) or not 1 <= len(raw) <= 64:
                raise ValueError("at 需要带时区偏移的 ISO 8601 时间")
            at = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
            if at.tzinfo is None or at.timestamp() <= wall:
                raise ValueError("at 需要带时区偏移，且晚于当前时间")
            timer = _Timer("once", label, at.timestamp())
        elif action == "schedule_interval":
            interval = args.get("interval_s")
            if type(interval) is not int or not 1 <= interval <= 604800:
                raise ValueError("interval_s 应为 1–604800 的整数")
            timer = _Timer("interval", label, monotonic + interval, interval=interval)
        else:
            zone = _zone(args.get("timezone", self._timezone))
            local = args.get("local_time")
            timer = _Timer("daily", label, _next_daily(local, zone, wall), local_time=local, zone=zone)
        key = uuid.uuid4().hex
        self._timers[key] = timer
        self._condition.notify()
        return {"ok": True, **self._describe(key, timer, wall, monotonic)}

    def _start(self) -> dict:
        with self._condition:
            if self._node:
                return self._info()
            node = None
            try:
                create_node, message_type = _dependencies()
                node = create_node(PREFIX)
                publisher = node.create_publisher(message_type, TOPIC, 10)

                def publish(payload):
                    publisher.publish(message_type(data=payload))

                self._node, self._publish = node, publish
                self._worker = threading.Thread(target=self._run, name=PREFIX, daemon=True)
                self._worker.start()
            except Exception:
                self._node = self._worker = self._publish = None
                if node:
                    node.destroy_node()
                log.exception("could not start time engine")
                return {"ok": False, "error": "时间引擎启动失败，请检查 ROS 环境"}
            return self._info()

    def _run(self):
        with self._condition:
            while self._node:
                if not self._timers:
                    self._condition.wait()
                    continue
                wall, monotonic = time.time(), time.monotonic()
                self._fire_due(wall, monotonic)
                if self._timers:
                    wait = min(timer.scheduled_at(wall, monotonic) - wall
                               for timer in self._timers.values())
                    self._condition.wait(max(0.0, min(wait, 1.0)))

    def _fire_due(self, wall: float, monotonic: float) -> None:
        for key, timer in list(self._timers.items()):
            clock = monotonic if timer.interval else wall
            if timer.deadline > clock:
                continue
            scheduled_at = timer.scheduled_at(wall, monotonic)
            if timer.interval:
                periods = math.floor((clock - timer.deadline) / timer.interval) + 1
                timer.deadline += periods * timer.interval
            elif timer.zone:
                timer.deadline = _next_daily(timer.local_time, timer.zone, wall)
            else:
                del self._timers[key]
            payload = {"event": "timer_due", "timer_id": key, "kind": timer.kind,
                       "label": timer.label, "priority": 1, "scheduled_at_unix_s": scheduled_at,
                       "scheduled_at": datetime.fromtimestamp(scheduled_at, timezone.utc).isoformat(),
                       "fired_at_unix_s": wall}
            try:
                self._publish(json.dumps(payload, ensure_ascii=True))
                self._published += 1
            except Exception:
                self._failed += 1
                log.exception("failed to publish timer event")

    def _stop(self) -> None:
        with self._condition:
            node, worker = self._node, self._worker
            self._node = self._worker = self._publish = None
            self._timers.clear()
            self._condition.notify()
        if worker:
            worker.join()
        if node:
            node.destroy_node()

    def shutdown(self) -> None:
        with self._control:
            self._closed = True
            self._stop()
