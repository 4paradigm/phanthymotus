"""On-demand 2D button localisation. No image publication, model or motion command."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from plugins.image_input import BadInput, DEFAULT_IMAGE_ROOTS, DEFAULT_MAX_IMAGE_BYTES, read_local
from plugins.xfeat_matcher import XFeatMatcher
from utils.qos import CAMERA_QOS
from utils.ros_lifecycle import dispose_node


_NAME = r"^[A-Za-z0-9_-]{1,64}$"
_HINTS = ["center", "left", "right", "top", "bottom", "top_left", "top_right",
          "bottom_left", "bottom_right", "brightest", "darkest"]
_WINDOW = {
    "window_s": {"type": "number", "minimum": 0.1, "maximum": 10, "default": 1.0,
                 "title": "Frame window (seconds)", "scope": "instance"},
}
_ENROLL = ["template_name", "roi", "target_point", "button_radius_px"]
_LOCATE = ["template_name", "roi", "button_hint", "min_confidence",
           "min_radius_px", "max_radius_px", "require_unambiguous"]
_OPTIONAL = (*_LOCATE, "button_radius_px", "window_s", "input_topic")
_ACTIONS = {
    "start": ["input_topic"], "stop": [], "info": ["input_topic"], "config": list(_WINDOW),
    "enroll_by_stream": _ENROLL, "enroll_by_photo": ["image_path", *_ENROLL],
    "list_templates": [], "delete_template": ["template_name"],
    "locate_by_stream": ["window_s", *_LOCATE], "locate_by_photo": ["image_path", *_LOCATE],
}
_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
TOOLS = [{
    "name": "button_locator", "type": "actuator", "multiInstance": True,
    "description": ("定位遥控器按键，不执行动作。先用遥控器外框 roi 和按键中心 target_point 注册模板；"
                    "定位时指定模板名，或不传模板名按外观与方位查找。只有 found=true 才有按键坐标。"),
    "topic_in": [{"format": "image/jpeg", "desc": "camera image input (optional)"}],
    "inputSchema": {
        "type": "object", "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": list(_ACTIONS)},
            "input_topic": {"type": "string", "description": "相机 JPEG 话题，不接线时只读照片"},
            "image_path": {"type": "string", "format": "file", "accept": "image/*",
                           "uploadTo": "mcp", "description": "本地白名单内的照片路径，不接受 base64"},
            "template_name": {"type": "string", "pattern": _NAME},
            "roi": {"type": "array", "items": _UNIT, "minItems": 4, "maxItems": 4,
                    "description": "全图归一化 [左,上,右,下]，注册时必填，定位时可限制搜索范围"},
            "target_point": {"type": "array", "items": _UNIT, "minItems": 2, "maxItems": 2,
                             "description": "全图归一化 [x,y]，必须在注册框内部"},
            "button_radius_px": {"type": "number", "exclusiveMinimum": 0, "maximum": 512},
            "button_hint": {"type": "string", "enum": _HINTS, "default": "center"},
            "min_confidence": {"type": "number", "minimum": 0.1, "maximum": 0.99,
                               "description": "模板默认 0.55，零样本默认 0.35"},
            "min_radius_px": {"type": "number", "minimum": 3, "maximum": 200, "default": 6},
            "max_radius_px": {"type": "number", "minimum": 3, "maximum": 400, "default": 80},
            "require_unambiguous": {"type": "boolean", "default": True},
            **_WINDOW,
        },
        "x-action-params": {key: {"params": params} for key, params in _ACTIONS.items()},
    },
    "configSchema": {"type": "object", "properties": _WINDOW},
}]


def _number(value, name, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise BadInput(f"{name} must be a number in [{low}, {high}]")
    return value


def _vector(value, name, length):
    if not isinstance(value, list) or len(value) != length:
        raise BadInput(f"{name} must be a list of {length} normalised coordinates")
    return [_number(v, name, 0, 1) for v in value]


def _crop(image, roi):
    left, top, right, bottom = _vector(roi, "roi", 4)
    h, w = image.shape[:2]
    x0, y0 = round(left * w), round(top * h)
    x1, y1 = round(right * w), round(bottom * h)
    if x1 <= x0 or y1 <= y0:
        raise BadInput("roi must have positive width and height in pixels")
    return image[y0:y1, x0:x1], x0, y0


def _decode(data, max_pixels, color=False):
    if not data:
        raise BadInput("empty image")
    # Read dimensions without allocating the raster; still verify the decoded result.
    try:
        with Image.open(io.BytesIO(data)) as header:
            if header.width * header.height > max_pixels:
                raise BadInput("image exceeds max_image_pixels")
    except Image.DecompressionBombError as exc:
        raise BadInput("image exceeds safe pixel limits") from exc
    except (OSError, ValueError) as exc:
        raise BadInput("cannot read image header") from exc
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    image = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
    if image is None or image.shape[0] * image.shape[1] > max_pixels:
        raise BadInput("cannot decode image or image exceeds max_image_pixels")
    return image


def _point(u, v, radius, score, w, h):
    # TRON2 converts back with round((p + 1) * n / 2), not (n - 1).
    return {
        "pixel": [round(u, 2), round(v, 2)],
        "point_norm_01": [round(u / w, 6), round(v / h, 6)],
        "point_norm_pm1": [round(max(-1, min(1, 2 * p / n - 1)), 6) for p, n in ((u, w), (v, h))],
        "bbox_norm_01": [round(max(0, min(1, p / n)), 6) for p, n in (
            (u - radius, w), (v - radius, h), (u + radius, w), (v + radius, h))],
        "radius_px": round(radius, 2), "confidence": round(score, 6),
    }


# ── Rotated, masked template search ──────────────────────────────────────────

class _Peak(NamedTuple):
    score: float
    angle: int
    scale: float
    x: float  # matched template centre within the search ROI
    y: float


def _distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def _offset(a, b, c):
    """Vertex of the parabola through the three samples around a maximum."""
    curvature = a - 2 * b + c
    if curvature >= 0 or min(a, c) < -1:
        return 0.0
    return 0.5 * (a - c) / curvature


def _peak(image, template, angle, scale, near=None):
    h, w = template.shape
    centre = ((w - 1) / 2, (h - 1) / 2)
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    # Expand the canvas, not the template: the four padded corners carry no evidence.
    rw, rh = np.rint(np.abs(matrix[:, :2]) @ [w, h]).astype(int)
    ih, iw = image.shape
    if rw > iw or rh > ih:
        return None
    matrix[:, 2] += [(rw - w) / 2, (rh - h) / 2]
    left = top = 0
    if near is not None:
        # The coarse pass searched the entire image. Refine only around its peak.
        pad = max(6, round(max(w, h) * 0.12))
        x, y = round(near.x - (rw - 1) / 2), round(near.y - (rh - 1) / 2)
        left, top = max(0, x - pad), max(0, y - pad)
        image = image[top:y + rh + pad, left:x + rw + pad]
        if image.shape[1] < rw or image.shape[0] < rh:
            return None
    rotated = cv2.warpAffine(template, matrix, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(np.ones_like(template), matrix, (rw, rh), flags=cv2.INTER_NEAREST)
    scores = cv2.matchTemplate(image, rotated, cv2.TM_CCOEFF_NORMED, mask=mask)
    # OpenCV masked NCC can return NaN/Inf for zero-variance patches.
    scores[~np.isfinite(scores) | (np.abs(scores) > 1.001)] = -2
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score <= 0:
        return None
    dx = dy = 0.0
    if 0 < x < scores.shape[1] - 1 and 0 < y < scores.shape[0] - 1:
        patch = scores[y - 1:y + 2, x - 1:x + 2].astype(float)
        dx, dy = _offset(*patch[1]), _offset(*patch[:, 1])
    return _Peak(min(score, 1.0), angle, scale,
                 float(left + x + dx + (rw - 1) / 2), float(top + y + dy + (rh - 1) / 2))


def _match_template(image, template):
    if not image.size or np.ptp(image) == 0:
        return None, 0.0
    if min(template.shape) >= 40 and min(image.shape) >= math.hypot(*template.shape):
        small = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        pattern = cv2.resize(template, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        factor = 2
    else:
        small, pattern, factor = image, template, 1
    # A tight ROI around a smaller fob may not admit a single nominal-size rotation.
    coarse = [_peak(small, pattern, a, 1.0) or _peak(small, pattern, a, 0.92)
              for a in range(0, 360, 10)]
    seeds = []
    for p in sorted(filter(None, coarse), reverse=True):
        if all(_distance(p.angle, other.angle) >= 25 for other in seeds):
            seeds.append(p._replace(x=(p.x + 0.5) * factor - 0.5, y=(p.y + 0.5) * factor - 0.5))
            if len(seeds) == 3:
                break

    peaks = []
    for seed in seeds:
        for a in range(seed.angle - 10, seed.angle + 11):
            for scale in (0.92, 1.0, 1.08):
                peak = _peak(image, template, a % 360, scale, seed)
                if peak:
                    peaks.append(peak)
    if not peaks:
        return None, 0.0
    best = max(peaks)
    other = max((p.score for p in peaks if _distance(best.angle, p.angle) >= 45), default=0.0)
    return best, best.score - other


def _target(peak, shape, target):
    h, w = shape
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), peak.angle, peak.scale)
    x, y = matrix @ [*target, 1]
    return float(peak.x + x - (w - 1) / 2), float(peak.y + y - (h - 1) / 2)


# ── High-contrast buttons without a template ────────────────────────────────

class _Button(NamedTuple):
    x: float
    y: float
    radius: float
    confidence: float
    brightness: float


def _contrast(image, x, y, r):
    # Compare the interior with a local annulus on the original, not equalised, image.
    h, w = image.shape
    x0, y0 = max(0, int(x - 1.6 * r)), max(0, int(y - 1.6 * r))
    x1, y1 = min(w, int(x + 1.6 * r) + 1), min(h, int(y + 1.6 * r) + 1)
    patch = image[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = ((xx - x) ** 2 + (yy - y) ** 2) / (r * r)
    ring = patch[(d2 >= 1.2 ** 2) & (d2 <= 1.55 ** 2)]
    inside = float(np.median(patch[d2 < 0.8 ** 2]))
    return inside, (inside - float(np.median(ring)) if ring.size else 0.0)


def _buttons(image, hint, min_radius, max_radius, threshold):
    h, w = image.shape
    if min(h, w) < 2 * min_radius or np.ptp(image) == 0:
        return []
    boosted = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    smooth = cv2.GaussianBlur(boosted, (5, 5), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    block = 2 * max(10, min(80, int(max_radius))) + 1
    candidates = []
    for polarity, mode in ((1, cv2.THRESH_BINARY), (-1, cv2.THRESH_BINARY_INV)):
        mask = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     mode, block, -6 * polarity)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            radius = math.sqrt(area / math.pi)
            if not min_radius <= radius <= max_radius:
                continue
            left, top, width, height = cv2.boundingRect(contour)
            if (left == 0 or top == 0 or left + width == w or top + height == h
                    or min(width, height) < 0.65 * max(width, height)):
                continue
            circularity = 4 * math.pi * area / cv2.arcLength(contour, True) ** 2
            if circularity < 0.65 or area < 0.88 * cv2.contourArea(cv2.convexHull(contour)):
                continue
            m = cv2.moments(contour)
            x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
            light, contrast = _contrast(image, x, y, radius)
            confidence = min(1.0, polarity * contrast / 160) * min(1.0, circularity / 0.85)
            if confidence >= threshold:
                candidates.append(_Button(x, y, radius, confidence, light))

    def rank(b):
        if hint == "brightest":
            return -b.brightness
        if hint == "darkest":
            return b.brightness
        nx, ny = b.x / w, b.y / h
        if hint == "center":
            return (nx - 0.5) ** 2 + (ny - 0.5) ** 2
        dx = nx if "left" in hint else 1 - nx if "right" in hint else 0
        dy = ny if "top" in hint else 1 - ny if "bottom" in hint else 0
        return dx * dx + dy * dy

    # Nested contours and the two polarities can describe the same physical button.
    kept = []
    for b in sorted(candidates, key=lambda b: (rank(b), -b.confidence)):
        if all(math.hypot(b.x - p.x, b.y - p.y) >= max(b.radius, p.radius) for p in kept):
            kept.append(b)
            if len(kept) == 8:
                break
    return kept


# ── Templates shared by the cards in this bundle ─────────────────────────────

def _atomic_write(path, data):
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class _Templates:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.lock = threading.Lock()

    def _paths(self, name):
        if not isinstance(name, str) or not re.fullmatch(_NAME, name):
            raise BadInput(f"template_name must match {_NAME}")
        return self.directory / (name + ".png"), self.directory / (name + ".json")

    def _names(self):
        return {p.stem for p in self.directory.glob("*.json") if re.fullmatch(_NAME, p.stem)}

    def list_templates(self):
        with self.lock:
            names = sorted(self._names())
        return {"ok": True, "templates": names, "count": len(names)}

    def delete(self, name):
        png, meta = self._paths(name)
        with self.lock:
            existed = meta.exists()
            meta.unlink(missing_ok=True)
            png.unlink(missing_ok=True)
        return {"ok": True, "template_name": name, "deleted": existed}

    def enroll(self, name, image, args):
        png, meta = self._paths(name)
        roi = args.get("roi")
        crop, x0, y0 = _crop(image, roi)
        h, w = crop.shape[:2]
        if not (20 <= w <= 512 and 20 <= h <= 512):
            raise BadInput("template width and height must be 20–512 pixels")
        x, y = _vector(args.get("target_point"), "target_point", 2)
        if not (roi[0] < x < roi[2] and roi[1] < y < roi[3]):
            raise BadInput("target_point must lie strictly inside roi")
        target = [x * image.shape[1] - x0, y * image.shape[0] - y0]
        if not (0 <= target[0] < w and 0 <= target[1] < h):
            raise BadInput("target_point is outside the pixel crop")
        radius = _number(args.get("button_radius_px", min(h, w) / 8), "button_radius_px", 0.01, 512)
        if np.ptp(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop) == 0:
            raise BadInput("a constant template has no contrast")
        ok, encoded = cv2.imencode(".png", crop)
        if not ok:
            raise BadInput("cannot encode template")
        record = {"target_rel_xy": target, "button_radius_px": radius,
                  "sha256": hashlib.sha256(encoded).hexdigest()}
        with self.lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            if not meta.exists() and len(self._names()) >= 32:
                raise BadInput("template limit reached (32)")
            _atomic_write(png, encoded.tobytes())
            _atomic_write(meta, json.dumps(record).encode())
        return {"ok": True, "template_name": name, "template_size": [w, h],
                "target_rel_xy": target, "button_radius_px": radius}

    def load(self, name, color):
        png, meta = self._paths(name)
        roots = {"image_roots": [self.directory]}
        with self.lock:
            if png.is_symlink() or meta.is_symlink():
                raise BadInput("template files cannot be symlinks")
            record = json.loads(read_local(str(meta), roots, 4096))
            data = read_local(str(png), roots, 1024 * 1024)
        # Each replace is atomic. A crash between the two must not pair a new fob
        # with the old target point.
        if not isinstance(record, dict) or record.get("sha256") != hashlib.sha256(data).hexdigest():
            raise BadInput("inconsistent template files; enroll again")
        template = _decode(data, 512 * 512, color)
        h, w = template.shape[:2]
        target = record.get("target_rel_xy")
        if not (20 <= w <= 512 and 20 <= h <= 512 and isinstance(target, list)
                and len(target) == 2 and all(type(v) in (int, float) for v in target)
                and 0 <= target[0] < w and 0 <= target[1] < h):
            raise BadInput("invalid template geometry")
        radius = _number(record.get("button_radius_px"), "button_radius_px", 0.01, 512)
        return template, target, radius, record["sha256"]


def _locate(image, args, templates, max_search_pixels, matcher):
    h, w = image.shape[:2]
    search, x0, y0 = _crop(image, args.get("roi", [0, 0, 1, 1]))
    if search.shape[0] * search.shape[1] > max_search_pixels:
        raise BadInput(f"search exceeds max_search_pixels ({max_search_pixels}); narrow the roi")
    use_template = "template_name" in args
    threshold = _number(args.get("min_confidence", 0.55 if use_template else 0.35),
                        "min_confidence", 0.1, 0.99)
    lo = _number(args.get("min_radius_px", 6), "min_radius_px", 3, 200)
    hi = _number(args.get("max_radius_px", 80), "max_radius_px", lo, 400)
    hint = args.get("button_hint", "center")
    if hint not in _HINTS:
        raise BadInput("unknown button_hint")
    reject_ties = args.get("require_unambiguous", True)
    if not isinstance(reject_ties, bool):
        raise BadInput("require_unambiguous must be a boolean")

    result = {"ok": True, "found": False, "image_size": [w, h]}
    if use_template:
        name = args["template_name"]
        template, target, radius, digest = templates.load(name, matcher.available)
        matched = matcher.match(name, digest, template, search, target)
        if matched is None:
            if search.ndim == 3:
                search = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
                template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            peak, margin = _match_template(search, template)
        else:
            peak, margin = matched
        score = peak.score if peak else 0.0
        result.update(method="template", template_name=name, ambiguity_margin=round(margin, 6),
                      engine="ncc" if matched is None else "xfeat")
        if score < threshold:
            return {**result, "reason": "low_confidence", "best_score": round(score, 6)}
        if reject_ties and margin < 0.05:
            return {**result, "reason": "ambiguous_orientation", "best_score": round(score, 6)}
        if matched is None:
            x, y = _target(peak, template.shape, target)
        else:
            x, y = peak.x, peak.y
            result["inliers"] = peak.inliers
        result.update(angle_deg=peak.angle, scale=peak.scale)
        result.update(_point(x0 + x, y0 + y, radius * peak.scale, score, w, h))
    else:
        buttons = _buttons(search, hint, lo, hi, threshold)
        candidates = [{"pixel": [round(x0 + b.x, 2), round(y0 + b.y, 2)],
                       "radius_px": round(b.radius, 2), "confidence": round(b.confidence, 6),
                       "brightness": round(b.brightness, 2)} for b in buttons]
        result.update(method="zeroshot", button_hint=hint, candidates=candidates)
        if not buttons:
            return {**result, "reason": "no_candidate"}
        best = buttons[0]
        result.update(_point(x0 + best.x, y0 + best.y, best.radius, best.confidence, w, h))
    return {**result, "found": True}


# ── Latest JPEG only. Only the MCP caller decodes and searches. ──────────────

class _Camera(Node):
    def __init__(self, topic, settings, byte_limit):
        super().__init__(f"button_locator_{id(self)}")
        self.topic = topic
        self.state = "starting"
        self._lock = threading.RLock()
        self._limit = byte_limit
        self._frame = None
        self.configure(settings)

    def configure(self, settings):
        with self._lock:
            self._window = settings["window_s"]

    def start(self):
        with self._lock:
            if self.state == "starting":
                if self.topic:
                    self.create_subscription(CompressedImage, self.topic, self._on_image,
                                             CAMERA_QOS)
                self.state = "running"
            return {"state": self.state, "topic_in": _topics(self.topic)}

    def retire(self, executor):
        with self._lock:
            self.state = "idle"
            self._frame = None
        dispose_node(executor, self)

    def _on_image(self, msg):
        with self._lock:
            if self.state != "running":
                return
            if len(msg.data) > self._limit:
                self._frame = None  # Do not fall back to an old position.
                return
            self._frame = (time.monotonic(), bytes(msg.data))

    def latest(self, window_s):
        with self._lock:
            if self._frame is None:
                return None
            timestamp, data = self._frame
            age = time.monotonic() - timestamp
            if age > self._window:
                self._frame = None
                return None
            return data if age <= window_s else None


def _topics(topic):
    return [{"topic": topic, "format": "image/jpeg"}] if topic else []


def _settings(values):
    for key, value in values.items():
        field = _WINDOW[key]
        _number(value, key, field["minimum"], field["maximum"])
    return values


class ButtonLocatorPlugin:
    PREFIX = "button_locator"

    def __init__(self, plugin_cfg: dict, executor):
        self._executor = executor
        self._lock = threading.RLock()
        self._locate_lock = threading.Lock()
        self._nodes = {}
        self._overrides = {}
        self._defaults = _settings({k: plugin_cfg.get(k, spec["default"])
                                    for k, spec in _WINDOW.items()})
        # Filesystem permissions and resource ceilings are never MCP parameters.
        self._templates = _Templates(plugin_cfg.get("template_dir", "/models/button_locator"))
        self._roots = {"image_roots": plugin_cfg.get("image_roots", DEFAULT_IMAGE_ROOTS)}
        self._bytes = plugin_cfg.get("max_image_bytes", DEFAULT_MAX_IMAGE_BYTES)
        self._pixels = plugin_cfg.get("max_image_pixels", 60_000_000)
        self._search_pixels = plugin_cfg.get("max_search_pixels", 4_000_000)
        if type(self._search_pixels) is not int or self._search_pixels <= 0:
            raise BadInput("max_search_pixels must be a positive integer")
        self._matcher = XFeatMatcher(plugin_cfg)

    def get_tools(self):
        return TOOLS

    def _cfg(self, key):
        return {**self._defaults, **self._overrides.get(key, {})}

    def _configure(self, key, values):
        _settings(values)
        with self._lock:
            if key:
                self._overrides.setdefault(key, {}).update(values)
            else:
                self._defaults.update(values)
            for name, node in self._nodes.items():
                if not key or key == name:
                    node.configure(self._cfg(name))
            return {"status": "configured", "config": self._cfg(key)}

    def _info(self, key, topic):
        with self._lock:
            instances = {k: {"state": n.state, "input_topic": n.topic, "config": self._cfg(k)}
                         for k, n in self._nodes.items()}
            cfg = self._cfg(key)
        selected = instances.get(key, {})
        if key:
            inputs = _topics(selected.get("input_topic", topic))
            state = selected.get("state", "idle")
        else:
            inputs = [port for item in instances.values() for port in _topics(item["input_topic"])]
            state = "running" if instances else "idle"
        return {"name": "ButtonLocator", "state": state, "instances": instances,
                "topic_in": inputs or _topics(topic), "config": cfg,
                "matcher": self._matcher.mode, "xfeat_available": self._matcher.available}

    def _start(self, key, topic):
        key = key or topic or "_default"
        with self._lock:
            old = self._nodes.get(key)
            if old and old.topic == topic:
                node = old
            else:
                node = _Camera(topic, self._cfg(key), self._bytes)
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
        with self._locate_lock:
            self._matcher.close()

    def _stream(self, key, args, color):
        with self._lock:
            if not key and len(self._nodes) > 1:
                raise BadInput("multiple cameras; specify instance_id")
            node = self._nodes.get(key) if key else next(iter(self._nodes.values()), None)
        if node is None:
            return {"ok": False, "reason": "no_frames", "detail": "start the camera first"}
        if not node.topic:
            return {"ok": False, "reason": "no_input_topic"}
        window = _settings({"window_s": args.get("window_s", 10)})["window_s"]
        data = node.latest(window)
        if data is None:
            return {"ok": False, "reason": "no_frames"}
        return _decode(data, self._pixels, color)

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        if not isinstance(action, str) or action not in _ACTIONS:
            return None
        key = args.get("instance_id", "")
        params = {k: v for k, v in args.items() if k not in (
            "action", "instance_id", "_trace_id", "camera_info", "input_bindings", "input_topics")}
        # Canvas sends empty controls even for omitted options. Keep False and zero explicit.
        for field in _OPTIONAL:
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
            if action == "list_templates":
                return self._templates.list_templates()
            template_name = params.get("template_name")
            # Serialize cache updates with matching, before decoding any queued image.
            with self._locate_lock:
                if action == "delete_template":
                    result = self._templates.delete(template_name)
                    self._matcher.invalidate(template_name)
                    return result
                enroll = action.startswith("enroll_")
                color = enroll or ("template_name" in params and self._matcher.available)
                if action.endswith("_by_photo"):
                    path = params.get("image_path")
                    if not isinstance(path, str) or not path:
                        raise BadInput("image_path is required")
                    data = read_local(path, self._roots, self._bytes,
                                      url_action="an uploaded image_path")
                    image = _decode(data, self._pixels, color)
                else:
                    image = self._stream(key, params, color)
                    if isinstance(image, dict):
                        return image
                if enroll:
                    result = self._templates.enroll(template_name, image, params)
                    self._matcher.invalidate(template_name)
                    return result
                return _locate(image, params, self._templates, self._search_pixels, self._matcher)
        except BadInput as exc:
            return exc.as_result()
        except (OSError, ValueError, cv2.error) as exc:
            return {"ok": False, "reason": "bad_input", "detail": str(exc)}
