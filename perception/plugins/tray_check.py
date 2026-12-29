"""Inspect a fiducial-aligned tray using a saved empty-tray image."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import threading
import time

import cv2
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from plugins.aruco import make_detector
from utils.qos import CAMERA_QOS
from utils.ros_lifecycle import dispose_node


CARD = "tray_check"
DICTIONARY = "DICT_4X4_50"
CELL_SIZE = 96
CELL_MARGIN = 12
MIN_CELL_PIXELS = 20
MAX_FRAME_AGE_S = 2.0
MAX_SOURCE_CLOCK_LEAD_S = .5
_NODE_SEQUENCE = itertools.count()
_CONFIG = {
    "rows": {"type": "integer", "default": 2, "minimum": 1, "maximum": 12, "title": "行数"},
    "columns": {"type": "integer", "default": 3, "minimum": 1, "maximum": 12, "title": "列数"},
    "marker_ids": {"type": "string", "default": "0,1,2,3", "title": "四角标记 ID",
                   "description": "按左上、右上、右下、左下输入四个 0–49 的 DICT_4X4_50 ID，用逗号分隔。"},
}
TOOLS = [{
    "name": CARD,
    "type": "processor",
    "multiInstance": True,
    "description": "检查料盘各格位有料、空位或无法判断。首次使用时放好空料盘并记录参考图。",
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string", "enum": ["inspect", "capture_empty", "start", "stop", "info", "config"],
                "oneOf": [{"const": "inspect", "title": "检查一次"},
                          {"const": "capture_empty", "title": "记录空料盘"},
                          *[{"const": action} for action in ("start", "stop", "info", "config")]],
            },
            "input_topic": {"type": "string", "description": "画布连接的 JPEG 相机话题"},
        },
        "required": ["action"],
        # Reference capture is offered in the canvas action menu. Only the
        # inspection is advertised to the Agent as an execution binding.
        "x-action-params": {
            "inspect": {"params": [], "readOnly": True, "description": "检查最新画面并返回空位编号。"},
            "info": {"params": []},
        },
    },
    "configSchema": {"type": "object", "properties": {
        key: {**field, "scope": "instance"} for key, field in _CONFIG.items()
    }},
    "topic_in": [{"format": "image/jpeg", "desc": "固定相机的料盘画面"}],
    "topic_out": [{"format": "data/json", "desc": "格位结果"},
                  {"format": "image/jpeg", "desc": "格位标注图"}],
}]


@dataclass(frozen=True)
class Layout:
    rows: int
    columns: int
    marker_ids: tuple[int, ...]

    @classmethod
    def from_config(cls, config: dict) -> Layout:
        dims = []
        for key in ("rows", "columns"):
            value = config[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not 1 <= value <= _CONFIG[key]["maximum"] or int(value) != value):
                raise ValueError(f"{_CONFIG[key]['title']}必须是 1–12 的整数。")
            dims.append(int(value))
        raw_ids = config["marker_ids"]
        try:
            ids = tuple(int(value.strip()) for value in raw_ids.split(","))
        except (AttributeError, ValueError):
            raise ValueError("四角标记 ID 必须是逗号分隔的整数。") from None
        if len(ids) != 4 or len(set(ids)) != 4 or any(not 0 <= value < 50 for value in ids):
            raise ValueError("四角标记 ID 必须是四个不同的 0–49 整数。")
        return cls(*dims, ids)

    @property
    def size(self) -> tuple[int, int]:
        return self.columns * CELL_SIZE, self.rows * CELL_SIZE

    def cells(self):
        for row in range(self.rows):
            for column in range(self.columns):
                x, y = column * CELL_SIZE, row * CELL_SIZE
                yield row, column, (slice(y + CELL_MARGIN, y + CELL_SIZE - CELL_MARGIN),
                                    slice(x + CELL_MARGIN, x + CELL_SIZE - CELL_MARGIN))


def rectify(image, detect, layout: Layout):
    corners, ids, _ = detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    markers = {key: [] for key in layout.marker_ids}
    for marker_id, quad in zip(ids.flat if ids is not None else (), corners):
        if marker_id in markers:
            markers[marker_id].append(np.asarray(quad).reshape(4, 2).mean(axis=0))
    if any(len(points) != 1 for points in markers.values()):
        raise ValueError("需要同时看到四个不同的料盘标记。")
    source = np.asarray([markers[key][0] for key in layout.marker_ids], dtype=np.float32)
    area = cv2.contourArea(source, oriented=True)
    if not cv2.isContourConvex(source) or area <= 0:
        raise ValueError("四角标记顺序不正确。")
    edges = np.linalg.norm(source - np.roll(source, -1, axis=0), axis=1)
    if (min(edges[0::2]) < layout.columns * MIN_CELL_PIXELS
            or min(edges[1::2]) < layout.rows * MIN_CELL_PIXELS
            or area < layout.rows * layout.columns * MIN_CELL_PIXELS ** 2):
        raise ValueError("相机画面里的格位太小，请拉近料盘或相机。")
    width, height = layout.size
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, transform, layout.size)


def assess(image, baseline, layout: Layout) -> list[dict]:
    border = np.ones(image.shape[:2], dtype=bool)
    for _, _, region in layout.cells():
        border[region] = False
    delta = np.subtract(image, baseline, dtype=np.int16)
    shift = np.rint(np.median(delta[border], axis=0)).astype(np.int16)
    delta -= shift
    np.abs(delta, out=delta)
    changed = delta.max(axis=2) > 30
    if np.max(np.abs(shift)) > 35 or changed[border].mean() > .20:
        raise ValueError("光照或料盘边界变化过大，请移开遮挡后重试。")
    slots = []
    for row, column, region in layout.cells():
        y, x = row * CELL_SIZE, column * CELL_SIZE
        cell = changed[y:y + CELL_SIZE, x:x + CELL_SIZE]
        fraction = changed[region].mean()
        margin = CELL_MARGIN
        edge_fraction = max(cell[:margin].mean(), cell[-margin:].mean(),
                            cell[:, :margin].mean(), cell[:, -margin:].mean())
        status = "unknown"
        if edge_fraction <= .35:
            if fraction <= .03:
                status = "empty"
            elif .12 <= fraction <= .75:
                status = "occupied"
        slots.append({"slot": row * layout.columns + column + 1, "row": row + 1, "column": column + 1,
                      "status": status, "changed_fraction": round(float(fraction), 3)})
    return slots


def draw_slots(image, slots: list[dict]):
    colors = {"occupied": (45, 160, 35), "empty": (35, 45, 225), "unknown": (0, 180, 255)}
    overlay = image.copy()
    for slot in slots:
        x, y = (slot["column"] - 1) * CELL_SIZE, (slot["row"] - 1) * CELL_SIZE
        color = colors[slot["status"]]
        cv2.rectangle(overlay, (x + 3, y + 3), (x + CELL_SIZE - 4, y + CELL_SIZE - 4), color, 2)
        cv2.putText(overlay, str(slot["slot"]), (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
    return overlay


def _ports(topic: str, instance: str) -> list[dict]:
    if not topic:
        return TOOLS[0]["topic_out"]
    namespace = f"{topic}/{CARD}"
    if instance:
        namespace += "/i_" + hashlib.sha256(instance.encode()).hexdigest()[:24]
    return [{**port, "topic": f"{namespace}/{name}"}
            for port, name in zip(TOOLS[0]["topic_out"], ("result", "overlay"))]


@dataclass(frozen=True)
class _CameraFrame:
    message: CompressedImage
    received_at: float
    source_s: float

    def age_ms(self) -> int:
        age = time.monotonic() - self.received_at
        if self.source_s:
            source_age = time.time() - self.source_s
            if source_age < -MAX_SOURCE_CLOCK_LEAD_S:
                raise ValueError("相机画面的采集时间超前，请检查设备时钟。")
            age = max(age, source_age)
        if age > MAX_FRAME_AGE_S:
            raise ValueError("相机画面已过期。")
        return round(age * 1000)


class _TrayNode(Node):
    def __init__(self, topic: str, instance: str, layout: Layout, data_dir: Path):
        self.detect = make_detector(DICTIONARY)
        super().__init__(f"tray_check_{next(_NODE_SEQUENCE)}")
        self.topic, self.layout = topic, layout
        self.ports = _ports(topic, instance)
        key = json.dumps([self.ports[0]["topic"], layout.rows, layout.columns, layout.marker_ids])
        self.reference = data_dir / (hashlib.sha256(key.encode()).hexdigest() + ".png")
        self._frames = threading.Lock()
        self._operation = threading.Lock()
        self._frame = None
        self._has_result = False
        self._closed = False
        try:
            self.results = self.create_publisher(String, self.ports[0]["topic"], 1)
            self.overlay = self.create_publisher(CompressedImage, self.ports[1]["topic"], CAMERA_QOS)
            self.create_subscription(CompressedImage, topic, self._receive, CAMERA_QOS)
            self.create_timer(.25, self._expire)
        except Exception:
            self.destroy_node()
            raise

    def _receive(self, message):
        stamp = message.header.stamp
        frame = _CameraFrame(message, time.monotonic(), stamp.sec + stamp.nanosec / 1e9)
        with self._frames:
            previous = self._frame
            if previous and previous.source_s > 0:
                if previous.source_s == frame.source_s:
                    return
                if frame.source_s < previous.source_s:
                    try:
                        previous.age_ms()
                    except ValueError:
                        # A new camera epoch or wall-clock correction may
                        # legitimately start again with smaller timestamps.
                        pass
                    else:
                        return
            self._frame = frame

    def _current(self) -> _CameraFrame:
        with self._frames:
            frame = self._frame
        if frame is None:
            raise ValueError("等待相机画面。")
        frame.age_ms()
        return frame

    def _publish(self, payload: dict, image=None, header=None) -> dict:
        if image is None:
            image = np.zeros((110, 320, 3), np.uint8)
            cv2.putText(image, "No current result", (14, 61), cv2.FONT_HERSHEY_SIMPLEX, .7, (220, 220, 220), 1)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("无法编码格位标注图。")
        message = String()
        message.data = json.dumps(payload, ensure_ascii=False)
        picture = CompressedImage()
        if header is not None:
            picture.header = header
        else:
            picture.header.stamp = self.get_clock().now().to_msg()
        picture.format, picture.data = "jpeg", encoded.tobytes()
        self.results.publish(message)
        self.overlay.publish(picture)
        self._has_result = payload["state"] == "completed"
        return payload

    def _unavailable(self, reason: str) -> dict:
        return {"state": "unavailable", "status": "unknown", "reason": reason, "message": reason,
                "input_topic": self.topic, "slots": [], "empty_slots": [], "unknown_slots": []}

    def _expire(self):
        # Do not hold up a ROS callback while an MCP request is processing.
        if not self._operation.acquire(blocking=False):
            return
        try:
            if not self._closed and self._has_result:
                try:
                    self._current()
                except ValueError as exc:
                    self._publish(self._unavailable(str(exc)))
        finally:
            self._operation.release()

    def _write_reference(self, image, frame: _CameraFrame) -> int:
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("无法编码空料盘参考图。")
        self.reference.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.reference.parent, suffix=".part", delete=False) as out:
                temporary = Path(out.name)
                out.write(encoded.tobytes())
            age_ms = frame.age_ms()
            temporary.replace(self.reference)
            return age_ms
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def inspect(self, capture_empty: bool) -> dict:
        with self._operation:
            if self._closed:
                return self._unavailable("格位检查卡已停止。")
            try:
                frame = self._current()
                message = frame.message
                image = cv2.imdecode(np.frombuffer(bytes(message.data), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("无法读取相机 JPEG 画面。")
                tray = rectify(image, self.detect, self.layout)
                if capture_empty:
                    age_ms = self._write_reference(tray, frame)
                    details = {"status": "calibrated", "message": "已记录空料盘，可放入零件后检查。",
                               "slots": [], "empty_slots": [], "unknown_slots": []}
                else:
                    baseline = None
                    if self.reference.is_file():
                        pixels = np.frombuffer(self.reference.read_bytes(), dtype=np.uint8)
                        baseline = cv2.imdecode(pixels, cv2.IMREAD_COLOR) if pixels.size else None
                    if baseline is None or baseline.shape != tray.shape:
                        raise ValueError("请先在卡片上选择「记录空料盘」。")
                    slots = assess(tray, baseline, self.layout)
                    empty = [slot["slot"] for slot in slots if slot["status"] == "empty"]
                    unknown = [slot["slot"] for slot in slots if slot["status"] == "unknown"]
                    notes = []
                    if empty:
                        notes.append("缺料格位 " + "、".join(map(str, empty)))
                    if unknown:
                        notes.append("无法判断格位 " + "、".join(map(str, unknown)))
                    details = {"status": "fail" if empty else "unknown" if unknown else "pass",
                               "message": "。".join(notes) if notes else "全部格位有料。",
                               "slots": slots, "empty_slots": empty, "unknown_slots": unknown}
                    tray = draw_slots(tray, slots)
                    age_ms = frame.age_ms()
                return self._publish(
                    {"state": "completed", "input_topic": self.topic,
                     "source_stamp_ms": round(frame.source_s * 1000) if frame.source_s else None,
                     "frame_age_ms": age_ms, **details},
                    tray, message.header)
            except (ValueError, cv2.error) as exc:
                return self._publish(self._unavailable(str(exc)))
            except OSError:
                return self._publish(self._unavailable("无法保存或读取空料盘参考图。"))

    def info(self):
        try:
            self._current()
            camera_status = "fresh"
        except ValueError:
            camera_status = "unavailable"
        return {"state": "running", "topic_out": self.ports, "camera_status": camera_status,
                "reference_ready": self.reference.is_file()}

    def stop(self):
        with self._operation:
            self._closed = True
            if self._has_result:
                self._publish(self._unavailable("格位检查卡已停止。"))


class TrayCheckPlugin:
    PREFIX = CARD

    def __init__(self, config: dict, executor):
        self._executor = executor
        self._data_dir = Path(config.get("data_dir", "/models/tray_check"))
        self._defaults = {key: config.get(key, field["default"]) for key, field in _CONFIG.items()}
        Layout.from_config(self._defaults)
        self._overrides = {}
        self._nodes = {}
        self._lock = threading.Lock()

    def get_tools(self):
        return TOOLS

    def dispatch(self, name: str, args: dict):
        action = args.get("action", "info")
        topic, instance = args.get("input_topic") or "", args.get("instance_id") or ""
        key = instance or topic
        with self._lock:
            node = self._nodes.get(key)
            if action == "info":
                return node.info() if node is not None else {"state": "idle", "topic_out": _ports(topic, instance)}
            if action == "config":
                changes = {key: args[key] for key in _CONFIG if key in args}
                options = {**self._overrides.get(instance, {}), **changes}
                Layout.from_config({**self._defaults, **options})
                if instance:
                    self._overrides[instance] = options
                else:
                    self._defaults.update(changes)
                return {"state": "configured", "message": "配置将在卡片下次启动时生效。"}
            if action == "start":
                if not isinstance(topic, str) or not topic.startswith("/"):
                    return {"state": "error", "error": "请连接一路 JPEG 相机。"}
                layout = Layout.from_config({**self._defaults, **self._overrides.get(instance, {})})
                if node is not None and node.topic == topic and node.layout == layout:
                    return node.info()
                replacement = _TrayNode(topic, instance, layout, self._data_dir)
                try:
                    self._executor.add_node(replacement)
                except Exception:
                    replacement.destroy_node()
                    raise
                self._nodes[key] = replacement
                if node is not None:
                    self._dispose(node)
                return replacement.info()
            if action == "stop":
                self._stop(key)
                return {"state": "idle"}
        if action in ("inspect", "capture_empty"):
            if node is None:
                return {"state": "unavailable", "status": "unknown", "reason": "请先连接相机并启动卡片。"}
            return node.inspect(capture_empty=action == "capture_empty")
        return None

    def _dispose(self, node):
        try:
            node.stop()
        finally:
            dispose_node(self._executor, node, label=node.topic)

    def _stop(self, key: str):
        keys = [key] if key else list(self._nodes)
        for item in keys:
            node = self._nodes.pop(item, None)
            if node is not None:
                self._dispose(node)

    def shutdown(self):
        with self._lock:
            self._stop("")
