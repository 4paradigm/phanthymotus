"""On-demand camera or photo crop with rulers in the original image coordinates."""

from __future__ import annotations

import base64
import io
import math
import threading
import time

import cv2
import numpy as np
from PIL import Image
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from plugins.image_input import BadInput, DEFAULT_MAX_IMAGE_BYTES, read_local
from utils.qos import CAMERA_QOS
from utils.ros_lifecycle import dispose_node


_WINDOW = {"type": "number", "minimum": 0.1, "maximum": 10, "default": 1.0,
           "title": "Frame window (seconds)", "scope": "instance"}
_CAPTURE = ["roi", "coord_mode", "grid_lines", "upscale_max_px"]
_ACTIONS = {
    "start": ["input_topic"], "stop": [], "info": ["input_topic"], "config": ["window_s"],
    "capture_by_stream": ["window_s", *_CAPTURE], "capture_by_photo": ["image_path", *_CAPTURE],
}
_HINTS = {
    "pm1": "直接读顶部 X、左侧 Y 作为归一化点坐标 point_x、point_y，不要再按裁剪框归一化。",
    "norm01": "顶部 X、左侧 Y 是全图比例。归一化点坐标为 point_x=2*X-1，point_y=2*Y-1。",
    "pixel": "顶部 X、左侧 Y 是原图像素。归一化点坐标为 point_x=2*X/W-1，point_y=2*Y/H-1。",
}
TOOLS = [{
    "name": "visual_grid", "type": "actuator", "multiInstance": True,
    "description": ("返回带原图坐标刻度的 JPEG，不执行动作。可先看全图，再传 roi 放大局部。"
                    "默认 pm1 刻度可直接用于归一化点坐标 point_x、point_y。"),
    "topic_in": [{"format": "image/jpeg", "desc": "camera image input (optional)"}],
    "inputSchema": {
        "type": "object", "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": list(_ACTIONS)},
            "input_topic": {"type": "string", "description": "相机 JPEG 话题"},
            "image_path": {"type": "string", "format": "file", "accept": "image/*",
                           "uploadTo": "mcp", "description": "本地白名单内的照片路径"},
            "roi": {"type": "array", "minItems": 4, "maxItems": 4,
                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                    "description": "全图归一化 [左,上,右,下]，宽高至少 0.02，默认全图"},
            "coord_mode": {"type": "string", "enum": list(_HINTS), "default": "pm1"},
            "grid_lines": {"type": "integer", "minimum": 4, "maximum": 16, "default": 8},
            "upscale_max_px": {"type": "integer", "minimum": 320, "maximum": 1280, "default": 768},
            "window_s": _WINDOW,
        },
        "x-action-params": {action: {"params": params} for action, params in _ACTIONS.items()},
    },
    "configSchema": {"type": "object", "properties": {"window_s": _WINDOW}},
}]


def _window(seconds):
    if type(seconds) not in (int, float) or not 0.1 <= seconds <= 10:
        raise BadInput("window_s must be in [0.1, 10]")
    return seconds


def _options(params):
    roi = params.get("roi", [0, 0, 1, 1])
    if not isinstance(roi, list) or len(roi) != 4 or not all(
            type(v) in (int, float) and 0 <= v <= 1 for v in roi):
        raise BadInput("roi must be [left, top, right, bottom] in [0, 1]")
    if min(roi[2] - roi[0], roi[3] - roi[1]) < 0.02 - 1e-12:
        raise BadInput("roi width and height must each be at least 0.02")
    mode = params.get("coord_mode", "pm1")
    if not isinstance(mode, str) or mode not in _HINTS:
        raise BadInput("coord_mode must be pm1, norm01 or pixel")
    count = params.get("grid_lines", 8)
    limit = params.get("upscale_max_px", 768)
    if type(count) is not int or not 4 <= count <= 16:
        raise BadInput("grid_lines must be an integer in [4, 16]")
    if type(limit) is not int or not 320 <= limit <= 1280:
        raise BadInput("upscale_max_px must be an integer in [320, 1280]")
    return roi, mode, count, limit


def _decode(data, max_pixels):
    try:
        with Image.open(io.BytesIO(data)) as header:
            if header.width * header.height > max_pixels:
                raise BadInput("image exceeds max_image_pixels")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise BadInput("invalid or oversized image header") from exc
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0] * image.shape[1] > max_pixels:
        raise BadInput("cannot decode image or image exceeds max_image_pixels")
    return image


# Ruler space is never part of the source coordinate system.
_LEFT, _TOP = 62, 32
_X, _Y = (47, 226, 255), (255, 230, 69)
_DARK = (38, 28, 20)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _step(mode, dx, dy, width, height, count):
    choices = ((2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
               if mode == "pixel" else (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0))
    # At this font size even "-0.975" fits in 53 px. Leave a gutter on both rulers.
    minimum = max(58 * dx / width, 21 * dy / height)
    target = max(dx, dy) / count
    return min((s for s in choices if s >= minimum), key=lambda s: abs(s - target),
               default=choices[-1])


def _ticks(lo, hi, pixels, rendered, step):
    # Tick values are multiples in full-image units, not offsets from the crop.
    unit = (hi - lo) / pixels
    first = math.ceil(lo / step - 1e-9)
    last = math.floor((hi - unit) / step + 1e-9)
    values = [i * step for i in range(first, last + 1)]
    if not values:  # A narrow strip can fall entirely between two multiples.
        values = [round((lo + hi - unit) / 2, 0 if step >= 2 else 3)]
    for value in values:
        # Invert cv2.resize's pixel-centre mapping using the actual rounded output size.
        source = (value - lo) / unit
        position = round((source + 0.5) * rendered / pixels - 0.5)
        yield position, value


def _draw(view, x_ticks, y_ticks, mode):
    canvas = cv2.copyMakeBorder(view, _TOP, 0, _LEFT, 0, cv2.BORDER_CONSTANT, value=_DARK)
    h, w = canvas.shape[:2]
    if w >= _LEFT + 32 and h >= _TOP + 12:
        cv2.putText(canvas, "X", (15, 14), _FONT, 0.42, _X, 1, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (26, 9), (34, 9), _X, 1, cv2.LINE_AA, tipLength=0.4)
        cv2.putText(canvas, "Y", (3, 14), _FONT, 0.42, _Y, 1, cv2.LINE_AA)
        cv2.arrowedLine(canvas, (7, 16), (7, 23), _Y, 1, cv2.LINE_AA, tipLength=0.4)
    for horizontal, ticks, colour in ((True, x_ticks, _X), (False, y_ticks, _Y)):
        previous = 0
        for pos, value in ticks:
            zero_axis = mode == "pm1" and value == 0
            text = f"{value:+g}" if mode == "pm1" and value else f"{value or 0:g}"
            (tw, th), _ = cv2.getTextSize(text, _FONT, 0.45, 1)
            if horizontal:
                x = _LEFT + pos
                start, end = (x, _TOP - 5), (x, h - 1)
                origin = (min(x - tw // 2, w - tw - 3), 19)
            else:
                y = _TOP + pos
                start, end = (_LEFT - 5, y), (w - 1, y)
                origin = (_LEFT - tw - 8, min(y + th // 2, h - 4))
            # A last label shifted away from the edge must not cover its neighbour.
            along = origin[0] if horizontal else origin[1]
            if along < previous:
                continue
            previous = along + (tw + 4 if horizontal else th + 7)
            ink = (255, 80, 255) if zero_axis else colour
            cv2.putText(canvas, text, origin, _FONT, 0.45, ink, 1, cv2.LINE_AA)
            cv2.line(canvas, start, end, _DARK, 4 if zero_axis else 2)
            cv2.line(canvas, start, end, ink, 2 if zero_axis else 1)
    body = canvas[_TOP:, _LEFT:]
    cv2.addWeighted(body, 0.68, view, 0.32, 0, dst=body)
    return canvas


def _render(image, roi, mode, count, limit):
    h, w = image.shape[:2]
    dims = (w, h, w, h)
    crop = [round(v * n) for v, n in zip(roi, dims)]
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    if not cw or not ch:
        raise BadInput("roi is empty after pixel rounding")
    # Preserve native resolution above the zoom target, but bound large MCP responses.
    longest = max(cw, ch)
    scale = min(4.0, max(1.0, limit / longest), 1280 / longest)
    width, height = max(1, round(cw * scale)), max(1, round(ch * scale))
    view = image[y0:y1, x0:x1]
    if scale != 1:
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        view = cv2.resize(view, (width, height), interpolation=interpolation)

    norm = [v / n for v, n in zip(crop, dims)]
    pm1 = [2 * v - 1 for v in norm]
    left, top, right, bottom = {"pm1": pm1, "norm01": norm, "pixel": crop}[mode]
    step = _step(mode, right - left, bottom - top, width, height, count)
    canvas = _draw(view, _ticks(left, right, cw, width, step),
                   _ticks(top, bottom, ch, height, step), mode)
    ok, jpeg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise BadInput("cannot encode grid JPEG")
    return {
        "ok": True, "image_size": [w, h], "crop_pixels": crop,
        "roi_norm_01": [round(v, 6) for v in norm], "roi_pm1": [round(v, 6) for v in pm1],
        "coord_mode": mode, "step": step, "scale": scale,
        "rendered_size": [canvas.shape[1], canvas.shape[0]], "usage_hint": _HINTS[mode],
        "_mcp_images": [{"mimeType": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}],
    }


def _topics(topic):
    return [{"topic": topic, "format": "image/jpeg"}] if topic else []


class _Camera(Node):
    def __init__(self, topic, byte_limit):
        super().__init__(f"visual_grid_{id(self)}")
        self.topic = topic
        self.state = "starting"
        self._limit = byte_limit
        self._frame = None
        self._guard = threading.Lock()
        self._stopping = threading.Event()

    def start(self):
        with self._guard:
            if self.state == "starting" and not self._stopping.is_set():
                if self.topic:
                    self.create_subscription(CompressedImage, self.topic, self._on_image,
                                             CAMERA_QOS)
                self.state = "idle" if self._stopping.is_set() else "running"
            return {"state": self.state, "topic_in": _topics(self.topic)}

    def retire(self, executor):
        self._stopping.set()
        with self._guard:
            self.state = "idle"
            self._frame = None
        dispose_node(executor, self)

    def _on_image(self, msg):
        with self._guard:
            if self.state == "running":
                self._frame = ((time.monotonic(), bytes(msg.data))
                               if 0 < len(msg.data) <= self._limit else None)

    def latest(self, window, requested):
        with self._guard:
            if self._frame is None:
                return None
            stamp, data = self._frame
            age = time.monotonic() - stamp
            if age > window:
                self._frame = None
                return None
            return data if age <= requested else None


class VisualGridPlugin:
    PREFIX = "visual_grid"

    def __init__(self, plugin_cfg: dict, executor):
        self._executor = executor
        self._lock = threading.RLock()
        self._capture_lock = threading.Lock()
        self._nodes = {}
        self._windows = {}
        self._default = _window(plugin_cfg.get("window_s", _WINDOW["default"]))
        self._cfg = plugin_cfg
        self._bytes = plugin_cfg.get("max_image_bytes", DEFAULT_MAX_IMAGE_BYTES)
        self._pixels = plugin_cfg.get("max_image_pixels", 60_000_000)
        for limit in (self._bytes, self._pixels):
            if type(limit) is not int or limit <= 0:
                raise BadInput("image byte and pixel limits must be positive integers")

    def get_tools(self):
        return TOOLS

    def _config(self, key):
        return {"window_s": self._windows.get(key, self._default)}

    def _configure(self, key, params):
        with self._lock:
            if "window_s" in params:
                window = _window(params["window_s"])
                if key:
                    self._windows[key] = window
                else:
                    self._default = window
            return {"status": "configured", "config": self._config(key)}

    def _info(self, key, topic):
        with self._lock:
            instances = {k: {"state": n.state, "input_topic": n.topic, "config": self._config(k)}
                         for k, n in self._nodes.items()}
            config = self._config(key)
        if key:
            selected = instances.get(key, {})
            state = selected.get("state", "idle")
            inputs = _topics(selected.get("input_topic", topic))
        else:
            state = "running" if instances else "idle"
            inputs = [port for item in instances.values() for port in _topics(item["input_topic"])]
        return {"name": "VisualGrid", "state": state, "instances": instances,
                "topic_in": inputs, "config": config}

    def _start(self, key, topic):
        key = key or "_default"
        with self._lock:
            old = self._nodes.get(key)
            if old and old.topic == topic:
                node = old
            else:
                node = _Camera(topic, self._bytes)
                try:
                    self._executor.add_node(node)
                except Exception:
                    dispose_node(self._executor, node)
                    raise
                self._nodes[key] = node
        if old and old is not node:
            old.retire(self._executor)
        try:
            return node.start()
        except Exception:
            with self._lock:
                if self._nodes.get(key) is not node:
                    raise
                del self._nodes[key]
            node.retire(self._executor)
            raise

    def _stop(self, key):
        with self._lock:
            if key:
                removed = [self._nodes.pop(key)] if key in self._nodes else []
            else:
                removed = list(self._nodes.values())
                self._nodes.clear()
        for node in removed:
            node.retire(self._executor)
        return {"state": "idle"}

    def shutdown(self):
        self._stop("")

    def _stream(self, key, requested):
        with self._lock:
            if not key and len(self._nodes) > 1:
                raise BadInput("multiple cameras; specify instance_id")
            key = key or next(iter(self._nodes), "")
            node = self._nodes.get(key)
            window = self._windows.get(key, self._default)
        if node is None:
            return {"ok": False, "reason": "no_frames", "detail": "start the camera first"}
        if not node.topic:
            return {"ok": False, "reason": "no_input_topic"}
        data = node.latest(window, requested)
        if data is None:
            return {"ok": False, "reason": "no_frames"}
        return data

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        if not isinstance(action, str) or action not in _ACTIONS:
            return None
        key = args.get("instance_id", "")
        params = {k: v for k, v in args.items() if k not in (
            "action", "instance_id", "_trace_id", "camera_info", "input_bindings", "input_topics")}
        # Canvas sends blank optional controls. Do not coerce False or zero to defaults.
        for field in (*_CAPTURE, "window_s", "input_topic"):
            if params.get(field) in (None, ""):
                params.pop(field, None)
        try:
            topic = params.pop("input_topic", "")
            topics = args.get("input_topics", [])
            if not isinstance(key, str) or not isinstance(topic, str):
                raise BadInput("instance_id and input_topic must be strings")
            if not isinstance(topics, list) or not all(
                    isinstance(t, str) and t.strip() for t in topics):
                raise BadInput("input_topics must be a list of non-empty strings")
            if topics:
                topic = topic or topics[0]
                if any(t != topic for t in topics):
                    raise BadInput("input_topic and input_topics must name a single camera")
            key = key or topic
            unknown = params.keys() - set(_ACTIONS[action])
            if unknown:
                raise BadInput(f"unsupported parameters for {action}: {sorted(unknown)}")
            if action == "start":
                return self._start(key, topic)
            if action == "stop":
                return self._stop(key)
            if action == "info":
                return self._info(key, topic)
            if action == "config":
                return self._configure(key, params)

            options = _options(params)
            # Queue before taking a snapshot; never hold the lifecycle lock during image work.
            with self._capture_lock:
                if action == "capture_by_photo":
                    path = params.get("image_path")
                    if not isinstance(path, str) or not path:
                        raise BadInput("image_path is required")
                    data = read_local(path, self._cfg, self._bytes,
                                      url_action="an uploaded image_path")
                else:
                    data = self._stream(key, _window(params.get("window_s", 10)))
                    if isinstance(data, dict):
                        return data
                return _render(_decode(data, self._pixels), *options)
        except BadInput as exc:
            return exc.as_result()
        except (OSError, ValueError, cv2.error) as exc:
            return BadInput(str(exc)).as_result()
