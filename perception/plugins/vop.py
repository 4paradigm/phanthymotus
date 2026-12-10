#!/usr/bin/env python3
"""
plugins/vop.py — VideoObjectPerceptionPlugin: YOLOE-26 open-vocabulary object detection.

Subscribes to image/jpeg topics, runs a prebuilt TensorRT engine, publishes
detected objects with center-relative normalized coordinates. Supports
multi-instance (one instance per input topic).

Two things changed together here, and the second is a consequence of the first:

* **TensorRT directly, not PyTorch and not ultralytics.** The previous version
  loaded a `.pt` and ran ultralytics in eager mode, ~35.6 ms/frame on an Orin
  NX 8GB. Loading a TensorRT engine *through ultralytics* measured 37.3 ms — no
  better — because its Python pre/post-processing dominates whatever the
  backend. So the engine is driven through
  `utils.tensorrt_runtime.TensorRTEngine` with the letterbox and decode in
  `plugins/vision_runtime.py`. Engines are built offline and shipped as pinned
  bundles (`utils.model_downloader.ensure_vop_model`), as OCR ships its own.

* **The vocabulary is frozen.** Ultralytics bakes the open-vocabulary class list
  into the weights at export time; on an exported model `set_classes()` raises.
  So the runtime `set_classes` action and the per-instance `classes` config that
  this plugin used to offer cannot work against an engine. Both now fail with an
  explicit message naming the baked vocabulary rather than silently doing
  nothing — a card that quietly stops honouring its configured classes is far
  worse than one that says why.

The vocabulary is read out of the engine's own metadata, with the bundled
`vocab.json` as a fallback; it is never hardcoded here, so what the plugin
reports and what the engine can actually detect cannot drift apart.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from utils.ros_lifecycle import dispose_node

from plugins.image_input import BadInput, load_image_bytes
from plugins.vop_tracking import LOW_CONFIDENCE, VOPTracker

log = logging.getLogger(__name__)

_LOW_LAT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
    durability=DurabilityPolicy.VOLATILE,
)

_PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

# Where a topic-less card publishes. Fixed, because with no input topic
# there is nothing to derive it from — same rule as tts's /perception/tts.
DEFAULT_OUTPUT_TOPIC = "/perception/vop"

# Instance key for the topic-less card, mirroring tts's `_default`.
_DEFAULT_INSTANCE = "_default"

DEFAULT_MODEL = "yoloe-26s-seg"

# Names that already exist in deployed canvas cards and yaml. A card saved when
# this plugin ran YOLOv8-World must keep loading after an upgrade: the engine it
# gets is the current one, but the name it asks for still resolves. Dropping the
# alias would turn every such card into `state: error` on its next restart.
_MODEL_ALIASES = {
    "yolov8s-worldv2": DEFAULT_MODEL,
    "yolov8s-world": DEFAULT_MODEL,
    "yoloe-26s": DEFAULT_MODEL,
}


_HUE_NAMES = (
    # OpenCV hue is 0-179 (degrees / 2). Twelve bins around the colour wheel.
    (8, "red"), (18, "orange"), (30, "yellow"), (42, "lime"), (70, "green"),
    (85, "teal"), (97, "cyan"), (110, "azure"), (128, "blue"), (140, "violet"),
    (155, "magenta"), (170, "pink"), (180, "red"),
)
_BRIGHTNESS_NAMES = (
    (30, "black"), (70, "dark"), (110, "dim"), (150, "medium"), (200, "bright"),
    (256, "white"),
)
_SATURATION_NAMES = ((25, "gray"), (80, "muted"), (256, "vivid"))


def _bucket(value: float, table) -> str:
    for upper, name in table:
        if value < upper:
            return name
    return table[-1][1]


def dominant_hue(h_mean: float, s_mean: float, v_mean: float = 0.0) -> str:
    """Name the hue a mean HSV triple lands on; "neutral" when saturation is
    too low for the hue to mean anything (a white wall, a black chair)."""
    if s_mean < _SATURATION_NAMES[0][0]:
        return "neutral"
    return _bucket(h_mean, _HUE_NAMES)


def dominant_brightness(v_mean: float) -> str:
    return _bucket(v_mean, _BRIGHTNESS_NAMES)


def dominant_saturation(s_mean: float) -> str:
    return _bucket(s_mean, _SATURATION_NAMES)


def color_name(h_mean: float, s_mean: float, v_mean: float) -> str:
    """One phrase an LLM can repeat verbatim: "dark red", "bright cyan",
    "light gray". Neutral colours are named by brightness alone."""
    brightness = dominant_brightness(v_mean)
    hue = dominant_hue(h_mean, s_mean, v_mean)
    if hue == "neutral":
        return {"black": "black", "dark": "dark gray", "dim": "gray",
                "medium": "gray", "bright": "light gray", "white": "white"}[brightness]
    if brightness in ("black", "dark"):
        return f"dark {hue}"
    if brightness in ("bright", "white"):
        return f"bright {hue}"
    return hue


def _region(frame_bgr, bbox=None):
    """The pixels a box selects, clamped to the frame. None if it selects none.

    Shared by `color_stats` and `color_block` so the clamping exists once — the
    box comes from a detector and routinely runs off the edge of the frame.
    """
    if bbox is None:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_bgr[y1:y2, x1:x2]


def color_triple(h_mean: float, s_mean: float, v_mean: float) -> str:
    """The three labels as one space-joined string: "dim muted azure".

    This is what the *stream* carries, and it is deliberately not `color_name`.

    `color_name` is a **lossy projection** of the three, not a concatenation of
    them: it never calls `dominant_saturation` at all (saturation reaches it only
    as the `s < 25 -> neutral` threshold inside `dominant_hue`, so muted/vivid
    vanishes), and it collapses six brightness levels into three prefixes.
    Enumerated over the whole HSV space that is **150 distinct triples against 41
    distinct color_names** — 73% of the distinctions gone. The other direction is
    lossless: `color_name` is a pure function of `dominant_brightness` and
    `dominant_hue`, both of which are here, so a consumer can recompute it
    exactly (`test_color_name_recoverable_from_triple` pins that).

    So the triple strictly dominates, and it costs one byte more.

    Ordered brightness-saturation-hue because that reads as English. Splittable
    on spaces because every word in all three vocabularies is a single token —
    a property worth preserving if you ever add a name here.

    Neutral colours always come out as "<brightness> gray neutral": `neutral` and
    `gray` are triggered by the same `s < 25` test, so that pair is redundant by
    construction. Emitted anyway rather than special-cased to two tokens — four
    bytes buys every consumer a `split()` with no branch in it.
    """
    return (f"{dominant_brightness(v_mean)} {dominant_saturation(s_mean)} "
            f"{dominant_hue(h_mean, s_mean, v_mean)}")


def color_stats(frame_bgr, bbox=None) -> dict:
    """RGB/HSV mean and variance for a BGR frame or one box inside it.

    Returns 12 numbers plus four labels: hue, saturation and brightness on
    separate axes, and a combined ``color_name`` an LLM can repeat. The
    variances answer "is this a flat patch or a busy one" (a lit ceiling
    panel is bright *and* flat); ``hsv_mean[2]`` is the raw brightness a
    lights-on check reads.
    """
    import cv2

    region = _region(frame_bgr, bbox)
    if region is None:
        return {}
    rgb = region[:, :, ::-1].reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    rgb_mean, rgb_var = rgb.mean(axis=0), rgb.var(axis=0)
    hsv_mean, hsv_var = hsv.mean(axis=0), hsv.var(axis=0)
    h, sat, val = (float(v) for v in hsv_mean)
    return {
        "rgb_mean": [round(float(v), 1) for v in rgb_mean],
        "rgb_var": [round(float(v), 1) for v in rgb_var],
        "hsv_mean": [round(float(v), 1) for v in hsv_mean],
        "hsv_var": [round(float(v), 1) for v in hsv_var],
        "dominant_hue": dominant_hue(h, sat, val),
        "dominant_saturation": dominant_saturation(sat),
        "dominant_brightness": dominant_brightness(val),
        "color_name": color_name(h, sat, val),
    }


COLOR_LEVELS = ("off", "name", "full")


def _color_level(value) -> str:
    """Normalise whatever `publish_color` was set to into one of COLOR_LEVELS.

    Booleans are accepted because this reads as a switch and somebody will
    eventually write `publish_color: true` in a yaml; mapping it to the default
    level rather than refusing keeps that card running. An unrecognised string
    falls back to the default too — a card that stops reporting colour because
    of a typo would be diagnosed as a model problem, which is a long way from
    the config line that caused it.
    """
    if value is None or value is True:
        return "name"
    if value is False:
        return "off"
    text = str(value).strip().lower()
    return text if text in COLOR_LEVELS else "name"


def color_block(frame_bgr, bbox, level: str) -> dict:
    """The colour fields one streamed object carries, at the configured level.

    Returns a dict to **merge into** the object, not to nest — so `off` is an
    empty dict and the caller needs no branch.

        off     nothing
        name    {"color": "dim muted azure", "brightness": 120.9}
        full    the twelve numbers and four labels of `color_stats`

    `brightness` survives at the `name` level because it is the one *continuous*
    colour value anything reads: the lights-on check wants `hsv_mean[2]` itself,
    and six buckets cannot answer "is the room getting darker". Everything else
    that level drops — `rgb_mean`, `rgb_var`, `hsv_var` — has, at the time of
    writing, no reader anywhere in either repo, and answers "is this patch flat
    or busy", which is a question asked of one photograph rather than five times
    a second.

    Why `name` is the default, and why the stream is worth trimming at all:
    agent-core's topic subscriber puts a subscribed topic's **entire** message
    into the event bus as an event's text (`agent-core/src/topic_subscriber.py`),
    so every published byte is a byte of LLM context, per frame. Full colour is
    239 of the 329 bytes an object used to cost — 73% of the payload, none of it
    read by anything.
    """
    if level == "off":
        return {}
    if level == "full":
        return {"color": color_stats(frame_bgr, bbox)}

    import cv2

    region = _region(frame_bgr, bbox)
    if region is None:
        return {}
    h, s, v = (float(x) for x in
               cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
                  .reshape(-1, 3).astype(np.float32).mean(axis=0))
    return {"color": color_triple(h, s, v), "brightness": round(v, 1)}


def output_topic_for(input_topic: Optional[str]) -> str:
    """The one place the output topic is derived from the input.

    Built in three places before — the node, info, and the loading
    reply — and the loading reply forgot the topic-less case, so a
    card starting without a camera reported publishing to
    "None/objects".
    """
    return f"{input_topic}/objects" if input_topic else DEFAULT_OUTPUT_TOPIC


def canonical_model_name(name: str) -> str:
    """Map a configured model name onto the one model this build ships."""
    base = (name or "").strip()
    if base.endswith(".pt") or base.endswith(".engine"):
        base = base.rsplit(".", 1)[0]
    return _MODEL_ALIASES.get(base, base or DEFAULT_MODEL)

TOOLS = [
    {
        "name": "vop",
        "type": "processor",
        "multiInstance": True,
        # `set_classes` is deliberately absent from the enum: the engine's
        # vocabulary is frozen at export time, so advertising the action would
        # promise the agent a capability that always fails. dispatch() still
        # answers it — with an explanation — because deployed cards and older
        # conversations can still send it.
        "description": "Video Object Perception — detect objects in camera feed (fixed open-vocabulary set, see info)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start", "stop", "info", "config",
                        "recognize_by_photo", "recognize_by_url",
                        "list_recognizable_objects", "lock_track", "unlock_track",
                    ],
                    "description": "Action to perform"
                },
                "track_id": {"type": "integer", "minimum": 1, "description": "Active track ID to lock"},
                "input_topic": {
                    "type": "string",
                    "description": "ROS2 image topic to subscribe (e.g. /hostname/camera/rgb). 可选：不填则卡片以按需模式启动，不订阅摄像头，只服务 recognize_by_photo / recognize_by_url"
                },
                # `format: file` makes the canvas render a file picker;
                # `uploadTo: mcp` posts it to /api/mcp/<id>/file/upload, which
                # streams the bytes to *this* service and returns the path they
                # landed on here — so the value this field receives is already a
                # path perception can open, with no shared mount.
                "image_path": {"type": "string", "format": "file", "accept": "image/*", "uploadTo": "mcp", "description": "图片文件。从卡片上传，或填一个容器可读的路径（如 /uploads/scene.jpg）。常见格式都支持，过大的图会本地缩放"},
                "url": {"type": "string", "description": "图片的 http(s) 地址，如 https://example.com/scene.jpg。下载后本地解码，格式限制同 image_path"},
                "confidence": {"type": "number", "description": "本次识别的置信度阈值（0-1）。不填则用卡片配置的值"},
            },
            "required": ["action"],
            "x-action-params": {
                "lock_track": {"params": ["track_id"], "description": "启用指定轨迹的短期外观匹配"},
                "unlock_track": {"params": [], "description": "关闭短期外观匹配"},
                "start":  {"params": ["input_topic"], "description": "启动。给 input_topic 则持续检测该摄像头话题；不给则以按需模式启动，只服务单张图片的识别"},
                "stop":   {"params": [], "description": "Stop detection"},
                "info":   {"params": ["input_topic"], "description": "Report state, topics and the frozen class list"},
                "config": {"params": [], "description": "Update confidence / fps"},
                "recognize_by_photo": {
                    "params": ["image_path", "confidence"],
                    "description": "认出一张图片里的物体 — 一次性识别，不需要摄像头也不需要先 start。返回每个物体的名称、画面中的相对位置与置信度",
                },
                "recognize_by_url": {
                    "params": ["url", "confidence"],
                    "description": "认出图片 URL 里的物体 — 与 recognize_by_photo 相同，只是图片来自 http(s) 而非本地文件",
                },
                "list_recognizable_objects": {
                    "params": [],
                    "description": "列出这个引擎能认出的全部物体类别。类别在导出 engine 时固定，运行时不可更改 — 先查这个，就知道某样东西问不问得出来",
                },
            },
        },
        "configSchema": {
            "type": "object",
            "properties": {
                "confidence": {"type": "number", "description": "Detection confidence threshold (0-1)", "default": 0.3, "scope": "instance"},
                "fps":        {"type": "integer", "description": "Max inference frames per second", "default": 5, "scope": "instance"},
                # Both govern the *streamed* payload only. The one-shot photo
                # actions always answer in full: that reply is asked for once
                # and read once, so nothing is gained by trimming it, and a
                # caller who cannot see the frame has no other way to get the
                # pixel box back.
                "publish_bbox":  {"type": "boolean", "description": "在流式结果里带上像素框 [x1,y1,x2,y2]。关掉只剩中心点，下游想按目标区域采样另一张对齐的图（如深度图）就只能取一小块", "default": True, "scope": "instance"},
                "stream_input_size": {"type": "string", "enum": ["640", "960"], "title": "流式推理分辨率", "description": "640 为默认，960 需要为当前 JetPack 安装对应引擎。", "default": "640", "scope": "instance"},
                "stream_class_filter": {"type": "string", "title": "流式类别过滤", "description": "仅跟踪和输出指定类别，例如 box。留空保留全部类别。", "default": "", "scope": "instance"},
                "publish_overlay": {"type": "boolean", "title": "跟踪预览", "description": "输出带检测框、类别和跟踪 ID 的视频。每帧额外编码一次 JPEG。", "default": False, "scope": "instance"},
                "publish_color": {"type": "string", "enum": list(COLOR_LEVELS), "description": "流式结果里的颜色详略：name=三元组+亮度（默认），full=全部 16 个字段，off=不发。每个对象每帧的差别是 27 B 与 239 B", "default": "name", "scope": "instance"},
            },
        },
        "topic_in":  [{"format": "image/jpeg", "desc": "camera image input"}],
        "topic_out": [
            {"format": "data/json", "desc": "detected objects with positions"},
            {"format": "image/jpeg", "desc": "跟踪预览（启用 publish_overlay 后输出）"},
        ],
    }
]


# ── ROS2 Node (one per instance/topic) ────────────────────────────────────────

class _VOPNode(Node):
    """Per-topic YOLO inference node."""

    def __init__(self, input_topic: Optional[str], model, confidence: float, fps: float,
                 node_suffix: str, vocabulary: Optional[list] = None,
                 publish_bbox: bool = True, publish_color: str = "name",
                 publish_overlay: bool = False, stream_class_filter: str = ""):
        super().__init__(f"vop_{node_suffix}" if node_suffix else "vop")
        # Topic-less is a supported mode, as in plugins/tts.py: a card driven
        # only by recognize_by_photo has no camera to subscribe to, but still
        # wants somewhere to publish so the canvas shows the flow. The fallback
        # output is fixed because there is no input topic to derive it from.
        self._input_topic = input_topic or ''
        self._output_topic = output_topic_for(input_topic)
        self._model = model
        self._vocabulary = list(vocabulary or [])
        box_labels = {"box", "cardboard box", "carton", "shipping box"}
        self._box_class_ids = [
            i for i, name in enumerate(self._vocabulary) if name.casefold() in box_labels
        ]
        self._box_class_id = next(
            (i for i in self._box_class_ids if self._vocabulary[i] == "box"), None
        )
        if self._box_class_ids and self._box_class_id is None:
            self._box_class_id = len(self._vocabulary)
            self._vocabulary.append("box")
        self._stream_class_filter = stream_class_filter.strip().casefold()
        if self._stream_class_filter in box_labels:
            self._stream_class_filter = "box"
        self._confidence = confidence
        self._fps = fps
        self._publish_bbox = bool(publish_bbox)
        self._publish_color = publish_color if publish_color in COLOR_LEVELS else "name"
        self._frame_interval = 1.0 / max(fps, 0.1)

        self._pub = self.create_publisher(String, self._output_topic, _PUB_QOS)
        self._pub_overlay = (
            self.create_publisher(CompressedImage, f"{self._output_topic}/overlay_img", _PUB_QOS)
            if input_topic and publish_overlay else None
        )
        self._sub: Optional[object] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._next_frame_time: Optional[float] = None
        self._detect_count = 0
        self._tracker = VOPTracker()
        self._tracking_lock = threading.Lock()
        self._running = False
        # Serializes start/stop on this node. The plugin calls both from HTTP
        # handler threads, and the canvas routinely does config→start→stop→start
        # within seconds; without this two starts can both pass the running
        # check and the second overwrites the first's subscription, orphaning a
        # live worker nothing can stop. Same rule as plugins/ocr.py.
        self._lifecycle_lock = threading.RLock()

    def request_stop(self) -> None:
        """Signal the worker to wind down without taking the lifecycle lock.

        stop() has to be able to cancel a start() that is still in progress, so
        the cancellation flag must be settable while that start holds the lock.
        """
        self._stop_event.set()

    def _status(self) -> dict:
        return {
            "state": "running" if self._running else "idle",
            "input": self._input_topic,
            "output": self._output_topic,
            "mode": "stream" if self._input_topic else "on_demand",
        }

    def start(self) -> dict:
        with self._lifecycle_lock:
            if self._running:
                return self._status()
            self._stop_event.clear()
            if self._input_topic and self._sub is None:
                self._sub = self.create_subscription(
                    CompressedImage, self._input_topic, self._image_cb, _LOW_LAT_QOS
                )
                self._worker = threading.Thread(target=self._inference_worker, daemon=True,
                                                name=f"vop_worker_{self._input_topic}")
                self._worker.start()
            # Without a topic there is nothing to subscribe to and no frames to
            # consume, so no worker is spawned; the node exists to own the
            # publisher that one-shot results go out on.
            self._running = True
            log.info(f"[vop] started: {self._input_topic or '(no topic, on-demand)'} "
                     f"→ {self._output_topic}")
            return self._status()

    def stop(self) -> dict:
        """Stop this node's worker. Does NOT touch the subscription.

        Destroying a subscription while the node is still registered with the
        executor races the executor's own wait list and kills the spin thread
        with `InvalidHandle: cannot use Destroyable because destruction was
        requested` — which takes every subscription in the process with it,
        silently, because nothing catches it. The subscription is torn down by
        destroy_node() in utils.ros_lifecycle.dispose_node, after the node has
        been removed from the executor. Same order plugins/ocr.py uses.
        """
        # Flag first, lock second: a start() holding the lock will see the flag
        # as soon as it releases, instead of this call queueing behind it.
        self._stop_event.set()
        with self._lifecycle_lock:
            if self._worker and self._worker.is_alive():
                self._worker.join(timeout=3.0)
            self._worker = None
            self._running = False
            log.info(f"[vop] stopped: {self._input_topic or '(no topic)'}")
            return self._status()

    def _image_cb(self, msg: CompressedImage):
        now = time.monotonic()
        due = self._next_frame_time
        if due is not None:
            # Small camera-arrival jitter should not halve the effective rate
            # when the configured FPS matches that of the camera.
            tolerance = min(0.005, self._frame_interval / 10)
            if now < due - tolerance:
                return
            if now >= due + self._frame_interval:
                due = now
        self._next_frame_time = (now if due is None else due) + self._frame_interval
        # Drop old frame if queue full (no backpressure)
        try:
            self._frame_queue.put_nowait(msg)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(msg)
            except queue.Full:
                pass

    def _inference_worker(self):
        import cv2
        from plugins.vision_runtime import decode_detections

        while not self._stop_event.is_set():
            try:
                image_msg = self._frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            started = time.time()
            frame_time = time.monotonic()
            try:
                frame = cv2.imdecode(
                    np.frombuffer(image_msg.data, np.uint8), cv2.IMREAD_COLOR
                )
                if frame is None:
                    continue
                outputs, meta = self._model.infer(frame)
                confidence = self._confidence
                boxes, scores, classes = decode_detections(
                    outputs, meta, min(confidence, LOW_CONFIDENCE)
                )
                if self._box_class_id is not None:
                    classes[np.isin(classes, self._box_class_ids)] = self._box_class_id
                if self._stream_class_filter:
                    keep = [self._class_name(int(cls_id)).casefold() == self._stream_class_filter
                            for cls_id in classes]
                    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                # The detector may assign multiple labels to identical geometry.
                best_by_box = {}
                for i, box in enumerate(boxes):
                    key = tuple(box)
                    previous = best_by_box.get(key)
                    if previous is None or scores[i] > scores[previous]:
                        best_by_box[key] = i
                unique = sorted(best_by_box.values())
                boxes, scores, classes = boxes[unique], scores[unique], classes[unique]
                keep = self._distinct_boxes(boxes, scores, classes)
                boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                with self._tracking_lock:
                    feature = (lambda box: self._appearance_descriptor(frame, box)
                               ) if self._tracker.locked_id is not None else None
                    tracks = self._tracker.update(
                        boxes, scores, classes, frame_time, confidence,
                        feature=feature, frame_width=frame.shape[1])
                visible = sorted(tracks)
                objects = self._extract_objects(boxes[visible], scores[visible], classes[visible], frame)
                for obj, index in zip(objects, visible):
                    obj["track_id"] = tracks[index]
                self._publish_objects(objects, started, image_msg.header)
                if self._pub_overlay is not None:
                    self._publish_overlay_frame(frame, boxes[visible], objects, image_msg.header)
            except Exception as e:
                log.error(f"[vop] inference error: {e}", exc_info=True)

    @staticmethod
    def _appearance_descriptor(frame, box):
        """Small spatial HSV histogram for the opt-in appearance prototype."""
        import cv2

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, box)
        inset = max(0, (x2 - x1) // 8)
        crop = frame[max(0, y1):min(h, y2), max(0, x1 + inset):min(w, x2 - inset)]
        if crop.shape[0] < 12 or crop.shape[1] < 8:
            return None
        hsv = cv2.cvtColor(cv2.resize(crop, (32, 48)), cv2.COLOR_BGR2HSV)
        parts = []
        for part in np.array_split(hsv, 3):
            hs = cv2.calcHist([part], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
            value = cv2.calcHist([part], [2], None, [8], [0, 256]).ravel()
            parts.extend((hs, value))
        descriptor = np.sqrt(np.concatenate(parts))
        return descriptor / np.linalg.norm(descriptor)

    def _publish_overlay_frame(self, frame, boxes, objects, source_header):
        import cv2

        # Boxes and pixels come from the same inference call.
        palette = ((67, 220, 250), (230, 167, 71), (110, 225, 110),
                   (190, 114, 244), (250, 190, 95), (112, 148, 255))
        height, width = frame.shape[:2]
        if width > 960:
            preview_height = max(1, round(height * 960 / width))
            frame = cv2.resize(frame, (960, preview_height), interpolation=cv2.INTER_AREA)
            boxes = boxes * np.array([960 / width, preview_height / height] * 2)
            height, width = preview_height, 960
        scale = max(0.5, width / 1920)
        stroke = max(2, round(scale * 3))
        for box, obj in zip(boxes, objects):
            left, top, right, bottom = (int(round(value)) for value in box)
            track_id = obj["track_id"]
            color = palette[(track_id - 1) % len(palette)]
            cv2.rectangle(frame, (left, top), (right, bottom), color, stroke)
            label = f"{obj['name']} #{track_id}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, stroke)
            x = max(0, min(left, width - text_width - 8))
            y = max(text_height + 6, min(top, height - baseline - 4))
            cv2.rectangle(frame, (x, y - text_height - 6),
                          (x + text_width + 8, y + baseline + 2), color, cv2.FILLED)
            cv2.putText(frame, label, (x + 4, y), font, scale, (0, 0, 0), stroke,
                        cv2.LINE_AA)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            message = CompressedImage()
            message.header = source_header
            message.format = "jpeg"
            message.data = encoded.tobytes()
            self._pub_overlay.publish(message)

    def _distinct_boxes(self, boxes, scores, classes):
        """Suppress high-overlap detections within selected classes."""
        keep = np.ones(len(classes), dtype=bool)
        for class_id in np.unique(classes):
            name = self._class_name(int(class_id)).casefold()
            threshold = {"box": 0.9, "person": 0.85}.get(name)
            if threshold is None:
                continue
            candidates = np.flatnonzero(classes == class_id)
            accepted = []
            for i in sorted(candidates, key=lambda index: -scores[index]):
                for j in accepted:
                    intersection_size = np.maximum(
                        0, np.minimum(boxes[i, 2:], boxes[j, 2:])
                        - np.maximum(boxes[i, :2], boxes[j, :2]),
                    )
                    intersection = np.prod(intersection_size)
                    union = (np.prod(boxes[i, 2:] - boxes[i, :2])
                             + np.prod(boxes[j, 2:] - boxes[j, :2]) - intersection)
                    if union > 0 and intersection >= threshold * union:
                        keep[i] = False
                        break
                if keep[i]:
                    accepted.append(i)
        return keep

    def _class_name(self, cls_id: int) -> str:
        """Resolve a class id through the engine's frozen vocabulary.

        vocab.json is written by the exporter from the same list, in the same
        order, that was baked into the weights. An id outside it stays numeric
        rather than becoming a confidently wrong word.
        """
        if 0 <= cls_id < len(self._vocabulary):
            return self._vocabulary[cls_id]
        return str(cls_id)

    def _extract_objects(self, boxes, scores, classes, frame) -> list:
        # `frame` is the decoded BGR array; a bare shape tuple is still
        # accepted (older callers and tests) and just yields no colour.
        pixels = frame if hasattr(frame, "shape") else None
        H, W = (pixels.shape if pixels is not None else frame)[:2]
        half_w, half_h = W / 2.0, H / 2.0
        objects = []
        for (x1, y1, x2, y2), score, cls_id in zip(boxes, scores, classes):
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            obj = {
                "name": self._class_name(int(cls_id)),
                "position": [
                    round(float((cx - half_w) / half_w), 3),
                    round(float((cy - half_h) / half_h), 3),
                ],
                "confidence": round(float(score), 2),
            }
            if self._publish_bbox:
                # The pixel box, which this loop has had all along and used to
                # throw away after computing the colour from it. A consumer that
                # wants to sample another aligned map (a depth frame, say) over
                # the object can only do it properly with the box: a centre point
                # gives it one small patch and no idea how big the thing is.
                obj["bbox"] = [round(float(v), 1) for v in (x1, y1, x2, y2)]
            if pixels is not None:
                # Colour of the box, so "the red ball" is answerable without
                # the model ever seeing pixels. Level-dependent — see color_block.
                obj.update(color_block(pixels, (x1, y1, x2, y2), self._publish_color))
            objects.append(obj)
        return objects

    def publish_objects(self, objects: list, started: Optional[float] = None):
        """Publish a detection payload. Used by the stream worker and by
        the one-shot photo actions, so both emit the same thing."""
        self._publish_objects(objects, started)

    def _publish_objects(self, objects: list, started: Optional[float] = None, source_header=None):
        self._detect_count += 1
        # `count` and `latency_ms` follow plugins/face.py: a consumer should not
        # have to len() the list to know whether anything was seen, and latency
        # is the number an operator actually watches. `timestamp` keeps its name
        # rather than becoming face's `ts` — renaming it would break every
        # existing reader of {topic}/objects for no gain.
        payload = {
            "timestamp": time.time(),
            "count": len(objects),
            "objects": objects,
        }
        if source_header is not None:
            stamp = source_header.stamp
            stamp_ns = getattr(stamp, "sec", 0) * 10**9 + getattr(stamp, "nanosec", 0)
            if stamp_ns > 0:
                payload["source_stamp_ns"] = str(stamp_ns)
                payload["source_frame_id"] = getattr(source_header, "frame_id", "")
        if started is not None:
            # Measured from the start of processing this frame, not from its
            # arrival: queue wait is a function of the fps cap, not of how long
            # detection takes, and mixing them makes the number unreadable.
            payload["latency_ms"] = int((time.time() - started) * 1000)
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._pub.publish(msg)


# ── Plugin class ──────────────────────────────────────────────────────────────

class VideoObjectPerceptionPlugin:
    PREFIX = "vop"

    def __init__(self, plugin_cfg: dict, namespace: str, executor):
        self._namespace = namespace
        self._executor = executor
        # Kept whole for the image-source helpers, which read image_roots and
        # max_image_bytes straight from it (see plugins/image_input.py).
        self._plugin_cfg = dict(plugin_cfg or {})
        self._confidence = float(plugin_cfg.get("confidence", 0.3))
        self._fps = int(plugin_cfg.get("fps", 5))
        self._publish_bbox = bool(plugin_cfg.get("publish_bbox", True))
        self._publish_overlay = bool(plugin_cfg.get("publish_overlay", False))
        self._publish_color = _color_level(plugin_cfg.get("publish_color"))
        self._model_name = canonical_model_name(plugin_cfg.get("model", DEFAULT_MODEL))
        self._vocabulary: list[str] = []      # filled from the bundle's vocab.json
        self._model = None  # lazy load
        self._stream_model_960 = None
        self._stream_vocab_960 = []
        self._model_loading = False
        self._model_load_error = None
        # The downloader's progress line while the engine bundle is being
        # fetched; None once it is in. Read by the "loading" replies below, so a
        # cold start reports how far along it is instead of a fixed sentence.
        self._model_load_status = None
        self._model_lock = threading.Lock()
        self._nodes: dict[str, _VOPNode] = {}
        self._instance_configs: dict[str, dict] = {}  # per-instance config overrides
        # What the camera feeding each instance said about its optics
        # (`motus.camera/1`, arrives as `camera_info` on `start`). vop's
        # `position` is a **normalised** lateral offset, so without a field of
        # view it is a dimensionless number to everyone downstream; passing the
        # declaration on is what makes it an angle. Guarded by `_nodes_lock`.
        self._upstream_camera: dict[str, dict] = {}
        # Guards _nodes and _instance_configs. Every dispatch() runs on its own
        # ThreadingHTTPServer thread, so an unguarded read-modify-write of
        # _nodes can leave a started node unreachable — see
        # perception/README.md § "Plugin Concurrency". Never held across
        # node.start()/stop() or a model load.
        self._nodes_lock = threading.RLock()
        # A configured `classes` list cannot be honoured any more (the engine's
        # vocabulary is frozen). Remember that it was asked for, so info() and
        # the next dispatch can say so instead of pretending it took effect.
        self._rejected_classes: list[str] = list(plugin_cfg.get("classes") or [])
        if self._rejected_classes:
            log.warning(
                "[vop] ignoring configured classes %s — this build runs a "
                "TensorRT engine with a frozen vocabulary; see info action",
                self._rejected_classes,
            )
        # The engine is loaded lazily on the first start, but the card has to be
        # able to say what this build can detect before anyone starts it —
        # otherwise a freshly deployed robot shows a vop card with no classes
        # and no way to find out what it would find. Fetching just vocab.json
        # (~2 KB, pinned) in the background gives an honest answer within
        # seconds without blocking dispatch or touching the GPU.
        threading.Thread(target=self._prefetch_vocabulary, daemon=True,
                         name="vop_vocab_prefetch").start()

    def _prefetch_vocabulary(self):
        """Populate _vocabulary from vocab.json alone, without loading the engine.

        Never fatal: a robot with no route to COS keeps a working vop (the
        engine download at start has its own error path) and simply reports an
        unknown vocabulary until then.
        """
        try:
            from utils.model_downloader import (
                VOP_MODEL_BUNDLES, ensure_verified_bundle, require_models_subpath,
                select_bundle_family,
            )

            model_dir = require_models_subpath(
                os.environ.get("VOP_MODEL_DIR", "/models/vop")
            )
            key = select_bundle_family(VOP_MODEL_BUNDLES)
            entry = VOP_MODEL_BUNDLES[key]
            vocab_only = {n: m for n, m in entry["files"].items() if n == "vocab.json"}
            if not vocab_only:
                return
            paths = ensure_verified_bundle(
                f"vop/{key}/vocab", model_dir, entry["base_url"], vocab_only
            )
            vocab = self._read_vocab(paths.get("vocab.json"))
            if vocab and not self._vocabulary:
                self._vocabulary = vocab
                log.info(f"[vop] vocabulary available before load: {len(vocab)} classes")
        except Exception as exc:
            log.warning(f"[vop] could not prefetch vocabulary ({exc}); "
                        "info will report it as unknown until the engine loads")

    def _frozen_vocab_error(self, requested) -> str:
        """The one explanation both rejection paths give."""
        if self._vocabulary:
            head = ", ".join(self._vocabulary[:12])
            more = f" (+{len(self._vocabulary) - 12} more)" if len(self._vocabulary) > 12 else ""
            covers = f"The engine detects {len(self._vocabulary)} classes: {head}{more}. "
        else:
            # Never say "0 classes" — it reads as "this detects nothing", which
            # is wrong and alarming. The list simply is not known yet.
            covers = ("The engine's class list is not loaded yet, so it cannot be "
                      "listed here; start the card, or check the vop card's info. ")
        return (
            f"This build runs a prebuilt TensorRT engine whose open-vocabulary "
            f"class list was frozen when the engine was exported, so classes "
            f"cannot be changed at runtime. Requested: {list(requested)}. "
            f"{covers}"
            f"To detect something outside that list, rebuild the engine with "
            f"tools/export_vision_engines.py and republish the bundle."
        )

    def _ensure_model(self):
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is not None:
                return

            # No YOLO_CONFIG_DIR / TORCH_HOME setup any more: ultralytics is not
            # in this path at all — the engine is run directly through
            # utils.tensorrt_runtime. Only the cv2 repair below still matters,
            # because the decode and letterbox use it.

            # Fix broken system cv2 on Jetson (circular import in mat_wrapper)
            # and patch missing imshow for headless environments
            try:
                import cv2
                # Test if cv2 is functional
                _ = cv2.IMREAD_COLOR
            except (ImportError, AttributeError):
                import importlib.util, sys as _sys
                import glob as _glob
                # Find the .so directly
                _so_candidates = _glob.glob("/usr/lib/python*/dist-packages/cv2/python-*/cv2.cpython-*.so")
                if _so_candidates:
                    _spec = importlib.util.spec_from_file_location("cv2", _so_candidates[0])
                    _mod = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    _sys.modules["cv2"] = _mod
                    import cv2
                else:
                    import cv2  # let it fail naturally

            if not hasattr(cv2, 'imshow'):
                cv2.imshow = lambda *a, **k: None
                cv2.waitKey = lambda *a, **k: 0
                cv2.destroyAllWindows = lambda *a, **k: None

            from plugins.vision_runtime import VisionEngineSession

            engine_path, vocab = self._resolve_engine()
            log.info(f"[vop] loading engine: {engine_path}")
            self._model = VisionEngineSession(engine_path)
            # The engine's own metadata wins over the bundled vocab.json: it was
            # written by the export that baked the classes into the weights, so
            # it cannot be stale or out of order. vocab.json only covers an
            # engine built without names.
            self._vocabulary = self._model.class_names() or vocab
            if not self._vocabulary:
                log.warning("[vop] engine carries no class names and no vocab.json "
                            "was readable — detections will be labelled by index")
            log.info(f"[vop] engine loaded: {self._model_name} "
                     f"input={self._model.input_size}, "
                     f"{len(self._vocabulary)} classes")

    def _resolve_engine(self) -> tuple[str, list[str]]:
        """Return (engine path, frozen vocabulary) for the configured model.

        A path given in config wins, so a dev box can point at a locally built
        engine; otherwise the pinned bundle for this machine's TensorRT is
        fetched. There is no `.pt` fallback: silently dropping back to PyTorch
        would cost 8x per frame and look like nothing was wrong.
        """
        configured = (self._model_name or "").strip()
        if configured.endswith(".engine") and os.path.isfile(configured):
            return configured, self._read_vocab(
                os.path.join(os.path.dirname(configured), "vocab.json")
            )

        from utils.model_downloader import ensure_vop_model
        from utils.model_progress import fetch_status

        model_dir = os.environ.get("VOP_MODEL_DIR", "/models/vop")
        progress_cb, _ = fetch_status(
            lambda text: setattr(self, "_model_load_status", text), "yoloe-26s-seg")
        paths = ensure_vop_model(model_dir, progress_cb=progress_cb)
        engine = next(p for name, p in paths.items() if name.endswith(".engine"))
        return engine, self._read_vocab(paths.get("vocab.json"))

    @staticmethod
    def _read_vocab(path: Optional[str]) -> list[str]:
        """Read the class list the engine was exported with.

        Missing or unreadable is not fatal: the engine still detects exactly
        what it was built for, and the only thing lost is this plugin's ability
        to name those classes in info() and in rejection messages. Detection
        results carry their own names from the engine metadata.
        """
        if not path or not os.path.isfile(path):
            log.warning("[vop] no vocab.json beside the engine; class list unknown")
            return []
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            log.warning(f"[vop] unreadable vocab.json ({exc}); class list unknown")
            return []
        names = data.get("classes") if isinstance(data, dict) else data
        return [str(n) for n in names] if isinstance(names, list) else []

    # ── one-shot recognition ─────────────────────────────────────────────

    def _require_engine(self):
        """Return a loaded engine, loading it on demand.

        A photo question is useful without any instance running — an operator
        asks "what is in this picture" before pointing a camera anywhere — so
        it triggers the same single-flight load a `start` would and waits for
        it, rather than reporting `loading` and making the caller poll. Each
        tools/call already has its own thread (ThreadingHTTPServer), so
        blocking here blocks nothing else. Same rule as plugins/face.py.
        """
        self._ensure_model()
        return self._model

    def _recognize_image(self, args: dict, url_action: str) -> dict:
        """Decode one image and run the detector over it once."""
        cfg = dict(self._plugin_cfg)
        try:
            data, source = load_image_bytes(args, cfg, url_action=url_action)
        except BadInput as error:
            return error.as_result()

        import cv2

        started = time.time()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return BadInput(
                "could not decode that file as an image — check it is a real "
                "picture and not, say, HTML returned by a redirect", source,
            ).as_result()

        try:
            model = self._require_engine()
        except Exception as error:  # noqa: BLE001 — surfaced to the caller
            log.error(f"[vop] engine load failed during recognize: {error}", exc_info=True)
            return {"ok": False, "reason": "engine_unavailable", "detail": str(error)}

        confidence = args.get("confidence")
        confidence = float(confidence) if confidence not in (None, "") else self._confidence

        from plugins.vision_runtime import decode_detections

        outputs, meta = model.infer(frame)
        boxes, scores, classes = decode_detections(outputs, meta, confidence)

        # Same shape the stream publishes, so a consumer written against
        # {topic}/objects needs no second parser — plus the pixel box, which a
        # caller who cannot see the frame has no other way to recover.
        height, width = frame.shape[:2]
        half_w, half_h = width / 2.0, height / 2.0
        objects = []
        for (x1, y1, x2, y2), score, cls_id in zip(boxes, scores, classes):
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            objects.append({
                "name": self._class_name_from_vocab(int(cls_id)),
                "position": [
                    round(float((cx - half_w) / half_w), 3),
                    round(float((cy - half_h) / half_h), 3),
                ],
                "confidence": round(float(score), 2),
                "bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                "color": color_stats(frame, (x1, y1, x2, y2)),
            })

        # Echo onto the card's output topic when one is running, so a topic-less
        # card wired into the canvas actually shows data flowing — which is the
        # only reason it is startable without a camera. Purely additive: the
        # answer goes back through MCP regardless, and a card that was never
        # started publishes nothing.
        #
        # Deliberately not reported back. Which topic the echo went out on is
        # not something the caller asked about, and every field in this reply is
        # re-read by the model on every turn. Same call as visual_depth's.
        self._publish_one_shot(args.get("instance_id", ""), objects, started)

        result = {
            "ok": True,
            "source": source,
            "image_size": [width, height],
            "confidence_threshold": confidence,
            "count": len(objects),
            # Same field the stream publishes, so the MCP reply and
            # {topic}/objects cannot disagree about how long this took.
            "latency_ms": int((time.time() - started) * 1000),
            "objects": objects,
            # Whole-frame statistics: an empty room has no boxes, but a
            # lights-on check still needs a brightness number to read.
            "frame_color": color_stats(frame),
        }
        return result

    def _publish_one_shot(self, instance_id: str, objects: list,
                          started: Optional[float] = None) -> Optional[str]:
        """Publish a one-shot result on the named instance, or the default one."""
        with self._nodes_lock:
            node = self._nodes.get(instance_id) if instance_id else None
            if node is None:
                node = self._nodes.get(_DEFAULT_INSTANCE)
            if node is None and len(self._nodes) == 1:
                node = next(iter(self._nodes.values()))
        if node is None:
            return None
        try:
            node.publish_objects(objects, started)
            return node._output_topic
        except Exception as error:  # noqa: BLE001 — never fail the answer on this
            log.warning(f"[vop] could not echo one-shot result: {error}")
            return None

    def _class_name_from_vocab(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self._vocabulary):
            return self._vocabulary[cls_id]
        return str(cls_id)

    def _load_stream_model_960(self):
        if self._stream_model_960 is None:
            from plugins.vision_runtime import VisionEngineSession

            path = os.environ.get("VOP_ENGINE_960")
            if path:
                if not os.path.isfile(path):
                    raise ValueError(f"960×960 VOP engine missing: {path}")
                vocab_path = os.path.join(os.path.dirname(path), "vocab.json")
            else:
                from utils.model_downloader import ensure_vop_960_model

                files = ensure_vop_960_model()
                path, vocab_path = files["yoloe-26s-seg.engine"], files["vocab.json"]
            model = VisionEngineSession(path)
            if tuple(model.input_size) != (960, 960):
                raise ValueError(f"Expected a 960×960 VOP engine at {path}, got {model.input_size}")
            self._stream_vocab_960 = model.class_names() or self._read_vocab(vocab_path)
            self._stream_model_960 = model
        return self._stream_model_960, self._stream_vocab_960

    def _start_node(self, node_key: str, input_topic: str):
        """Create and start a VOPNode for the given topic.

        Registers the node before starting it so a concurrent stop can always
        find and cancel it; the lock covers only the registration, never the
        start itself, so a stop is not queued behind a start it is trying to
        abort (perception/README.md § "Plugin Concurrency").
        """
        with self._nodes_lock:
            if node_key in self._nodes:
                return
            icfg = self._instance_configs.get(node_key, {})
            confidence = float(icfg.get("confidence", self._confidence))
            fps = int(icfg.get("fps", self._fps))
            publish_bbox = bool(icfg.get("publish_bbox", self._publish_bbox))
            publish_overlay = bool(icfg.get("publish_overlay", self._publish_overlay))
            publish_color = (_color_level(icfg["publish_color"])
                             if "publish_color" in icfg else self._publish_color)
            suffix = node_key.replace("/", "_").replace("-", "_").lstrip("_")
            input_for_node = input_topic or None
            model, vocabulary = self._model, self._vocabulary
            if input_for_node and icfg.get("stream_input_size") == "960":
                model, vocabulary = self._load_stream_model_960()
            node = _VOPNode(input_for_node, model, confidence, fps,
                            node_suffix=suffix, vocabulary=vocabulary,
                            publish_bbox=publish_bbox, publish_color=publish_color,
                            publish_overlay=publish_overlay,
                            stream_class_filter=icfg.get("stream_class_filter", ""))
            self._executor.add_node(node)
            self._nodes[node_key] = node
        node.start()
        log.info(f"[vop] node started (background): {input_topic}")

    def _loading_camera_info(self, args: dict, instance_id: str) -> dict:
        """`{"camera_info": [...]}` for an `info()` answered while loading.

        Recorded at `start`, which happens before the engine begins loading, so
        it is available here — the only reason it was ever missing is that this
        reply returned early.
        """
        from plugins.camera_info import inherit

        topic = args.get("input_topic") or ""
        if not topic:
            topics = args.get("input_topics") or []
            topic = topics[0] if topics else ""
        key = instance_id or topic or _DEFAULT_INSTANCE
        with self._nodes_lock:
            upstream = self._upstream_camera.get(key) or {}
        declared = inherit(upstream, topic=output_topic_for(topic),
                           fmt="data/json", stage="perception/vop")
        return {"camera_info": declared} if declared else {}

    def _retire_node(self, node_key: str) -> Optional[dict]:
        """Stop, unregister and destroy one node. Returns its stop() result."""
        with self._nodes_lock:
            node = self._nodes.pop(node_key, None)
            # Goes with the node: a re-wired card answering info() with the
            # optics of a camera it is no longer fed by is worse than answering
            # with nothing, because downstream cannot tell the difference.
            self._upstream_camera.pop(node_key, None)
        if node is None:
            return None
        node.request_stop()
        result = node.stop()
        # remove-then-destroy, via the shared helper: the node has to leave the
        # executor before any of its handles are destroyed, or the spin thread
        # dies on InvalidHandle. It must also be destroyed and not merely
        # removed, or the publisher and the ROS node name leak and the next
        # start on the same topic trips "Publisher already registered".
        dispose_node(self._executor, node, label=f"vop/{node_key}")
        return result

    def get_tools(self) -> list:
        """TOOLS, with the frozen vocabulary folded into the description.

        The dashboard renders a tool's `description` but ignores the rest of an
        info payload — `canvas.js` keeps `topic_out` and drops everything else.
        So `info`'s `classes` list, however complete, is invisible to an
        operator, and removing the `classes` config field took away the last
        place the UI showed anything about what vop can detect. The description
        is the one channel that reaches the card, so the summary goes there.

        Built per call rather than baked into TOOLS because the vocabulary
        arrives from the background prefetch after import; the registration
        heartbeat re-reads tools, so the card picks it up shortly after start.
        """
        if not self._vocabulary:
            return TOOLS
        sample = ", ".join(self._vocabulary[:8])
        tools = [dict(t) for t in TOOLS]
        tools[0]["description"] = (
            f"Video Object Perception — detects a FIXED set of "
            f"{len(self._vocabulary)} classes ({sample}, ...). The class list is "
            f"frozen into the TensorRT engine and cannot be changed at runtime; "
            f"call info for the full list."
        )
        return tools

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        instance_id = args.get("instance_id", "")

        if action == "info":
            # Report loading/error state
            if self._model_loading:
                return {
                    "name": "VideoObjectPerception", "manufacture": "Embodied", "model": self._model_name,
                    "state": "loading",
                    "desc": "Loading YOLO model...",
                    # **The declaration does not wait for the engine.**
                    #
                    # This reply used to drop it, and agent-core records
                    # whatever `info()` returns — so a consumer that started
                    # while this card was still loading got no camera
                    # declaration at all, and nothing said so. On r1_sz that
                    # cost navi its box path and the corridor's real geometry,
                    # and it only ever reproduced on a *cold* container, because
                    # a warm one starts immediately and never passes through
                    # here.
                    **self._loading_camera_info(args, instance_id),
                }
            if self._model_load_error:
                return {
                    "name": "VideoObjectPerception", "manufacture": "Embodied", "model": self._model_name,
                    "state": "error",
                    "desc": f"Model load failed: {self._model_load_error}",
                }
            with self._nodes_lock:
                nodes = dict(self._nodes)
            instances = {}
            for key, node in nodes.items():
                instances[key] = {
                    "input": node._input_topic,
                    "output": node._output_topic,
                    "confidence": node._confidence,
                    "fps": node._fps,
                    "publish_bbox": node._publish_bbox,
                    "locked_track_id": node._tracker.locked_id,
                    "lock_state": node._tracker.lock_state,
                    "publish_overlay": node._pub_overlay is not None,
                    "publish_color": node._publish_color,
                    "detect_count": node._detect_count,
                }
            # Determine topic info: from running instance, args, or empty
            input_topic = args.get("input_topic", "")
            if not input_topic:
                topics_list = args.get("input_topics") or []
                if topics_list:
                    input_topic = topics_list[0]
            # If instance_id specified and running, use its topics
            if instance_id and instance_id in nodes:
                input_topic = nodes[instance_id]._input_topic
            # If no explicit topic but there are running instances, use first one
            elif not input_topic and nodes:
                input_topic = next(iter(nodes.values()))._input_topic
            topics_in = [{"topic": input_topic, "format": "image/jpeg"}] if input_topic else []
            topics_out = ([{"topic": output_topic_for(input_topic), "format": "data/json"}]
                          if (input_topic or nodes) else [])
            with self._nodes_lock:
                overlay_enabled = self._instance_configs.get(instance_id, {}).get(
                    "publish_overlay", self._publish_overlay
                )
            if instance_id in nodes:
                overlay_enabled = nodes[instance_id]._pub_overlay is not None
            if input_topic and overlay_enabled:
                topics_out.append({
                    "topic": f"{output_topic_for(input_topic)}/overlay_img",
                    "format": "image/jpeg",
                })
            state = "running" if instances else "idle"
            info = {
                "name": "VideoObjectPerception", "manufacture": "Embodied", "model": self._model_name,
                "state": state,
                "vocabulary_frozen": True,
                # `None` rather than 0 while the list is still unknown: a card
                # that says "0 classes" reads as "detects nothing", which is
                # both wrong and the first thing an operator would report as a
                # bug. The list is fetched in the background at startup.
                "total_classes": len(self._vocabulary) if self._vocabulary else None,
                "classes": self._vocabulary,
                "classes_loaded": bool(self._vocabulary),
                "instances": instances,
                "topic_in": topics_in,
                "topic_out": topics_out,
                "desc": "YOLOE-26 open-vocabulary object detection (TensorRT, fixed class list)",
            }
            # Surface a `classes` that yaml asked for and this build cannot
            # honour. Without this the card looks perfectly healthy while
            # silently detecting a different set than its config states.
            if self._rejected_classes:
                info["ignored_config_classes"] = self._rejected_classes
                info["warning"] = self._frozen_vocab_error(self._rejected_classes)

            # Pass the camera's optics on. Nothing about the picture's geometry
            # changes here — vop reads the frame and publishes text — so the
            # declaration goes through with only `pipeline` extended, and in
            # particular `width`/`height` and `K` are left exactly as they came.
            #
            # It matters twice downstream. navi needs a field of view to turn
            # `position` into an angle at all; and it compares the `id` on this
            # port against the one on its depth input, which is the only thing
            # that catches camera A's detections being paired with camera B's
            # distances — wirable today, and wrong in a way nothing logs.
            if topics_out:
                from plugins.camera_info import inherit
                # Same key derivation `start` uses, so info() looks up the entry
                # that start recorded.
                key = instance_id if instance_id in nodes else (
                    next(iter(nodes), None) if nodes
                    else (instance_id or input_topic or _DEFAULT_INSTANCE))
                with self._nodes_lock:
                    upstream = self._upstream_camera.get(key) or {}
                declared = inherit(upstream, topic=topics_out[0]["topic"],
                                   fmt="data/json", stage="perception/vop")
                if declared:
                    info["camera_info"] = declared
                elif input_topic:
                    info["camera_info_note"] = (
                        "上游相机没有声明 camera_info —— 本卡片报的 position 是归一化"
                        "横向偏移，下游拿不到视场角就没法换算成角度，而导航的避障走廊"
                        "宽度正是按这个角度算的。相机卡片补上声明即可，见 "
                        "phanthymotus-driver/README_dev.md 的 Camera Parameters")
            return info

        elif action == "start":
            input_topic = args.get("input_topic")
            if not input_topic:
                topics_list = args.get("input_topics") or []
                if topics_list:
                    input_topic = topics_list[0]
            # No topic is a supported mode, as in plugins/tts.py: the card comes
            # up on-demand, loads the engine and owns a publisher, and answers
            # recognize_by_photo / recognize_by_url. It just has nothing to
            # subscribe to, so it consumes no frames.
            node_key = instance_id or input_topic or _DEFAULT_INSTANCE
            # Recorded before the node starts, and recorded even when empty, so a
            # restart that no longer carries a declaration replaces the old entry
            # rather than leaving one that claims a camera no longer wired.
            if input_topic:
                from plugins.camera_info import for_topic as _camera_for_topic
                with self._nodes_lock:
                    self._upstream_camera[node_key] = _camera_for_topic(
                        args.get("camera_info"), input_topic)
            with self._nodes_lock:
                running = self._nodes.get(node_key)
                use_960 = input_topic and self._instance_configs.get(node_key, {}).get(
                    "stream_input_size"
                ) == "960"
            if running is None:
                if self._model is None and not use_960:
                    if self._model_loading:
                        return {"state": "loading",
                                "message": (self._model_load_status
                                            or "Model is still loading, please wait...")}
                    if self._model_load_error:
                        return {"state": "error", "message": f"Model failed to load: {self._model_load_error}"}
                    # Model not loaded yet — start loading in background
                    def _bg_start():
                        self._model_loading = True
                        self._model_load_error = None
                        self._model_load_status = None
                        try:
                            self._ensure_model()
                            self._model_loading = False
                            self._model_load_status = None
                            self._start_node(node_key, input_topic)
                        except Exception as e:
                            self._model_loading = False
                            self._model_load_error = str(e)
                            log.error(f"[vop] model load failed: {e}", exc_info=True)
                    threading.Thread(target=_bg_start, daemon=True, name="vop_model_load").start()
                    return {"state": "loading", "input": input_topic or "",
                            "output": output_topic_for(input_topic),
                            "message": "Model loading in background, will start automatically"}
                try:
                    self._start_node(node_key, input_topic)
                except (ValueError, RuntimeError, OSError) as error:
                    log.error("[vop] failed to start instance %s: %s", node_key, error)
                    return {"state": "error", "message": str(error)}
                with self._nodes_lock:
                    running = self._nodes.get(node_key)
                if running is None:
                    # A concurrent stop retired it between start and lookup.
                    return {"state": "idle", "input": input_topic}
            return running.start()

        elif action == "stop":
            if instance_id:
                result = self._retire_node(instance_id)
                return result if result is not None else {"state": "idle"}
            with self._nodes_lock:
                keys = list(self._nodes.keys())
            results = [key for key in keys if self._retire_node(key) is not None]
            return {"state": "idle", "stopped_instances": results} if results else {"state": "idle"}

        elif action in ("lock_track", "unlock_track"):
            with self._nodes_lock:
                node = self._nodes.get(instance_id)
                if node is None and not instance_id and len(self._nodes) == 1:
                    node = next(iter(self._nodes.values()))
            if node is None or not node._input_topic:
                raise ValueError("Select a running VOP stream instance")
            with node._tracking_lock:
                if action == "lock_track":
                    track_id = args.get("track_id")
                    if type(track_id) is not int or track_id < 1:
                        raise ValueError("track_id must be a positive integer")
                    node._tracker.lock(track_id)
                else:
                    node._tracker.unlock()
                return {"locked_track_id": node._tracker.locked_id,
                        "lock_state": node._tracker.lock_state}

        elif action == "recognize_by_photo":
            return self._recognize_image(args, url_action="recognize_by_url")

        elif action == "recognize_by_url":
            return self._recognize_image(args, url_action="recognize_by_url")

        elif action == "list_recognizable_objects":
            # Answers "can I ask about X" without loading the engine: the
            # vocabulary is prefetched at startup from vocab.json alone.
            if not self._vocabulary:
                return {
                    "ok": False,
                    "reason": "vocabulary_unavailable",
                    "detail": "the class list has not been fetched yet — it is "
                              "loaded in the background at startup, and comes "
                              "with the engine bundle. Retry shortly, or start "
                              "the card to force the download.",
                }
            return {
                "ok": True,
                "model": self._model_name,
                "frozen": True,
                "count": len(self._vocabulary),
                "objects": list(self._vocabulary),
                "note": "This list is baked into the TensorRT engine at export "
                        "time and cannot be changed at runtime. Anything not "
                        "listed here will never be detected, however it is "
                        "phrased.",
            }

        elif action == "set_classes":
            # Kept reachable although it is no longer advertised in the tool
            # schema: deployed cards and in-flight conversations can still send
            # it, and an explicit refusal is worth far more than "unknown
            # action" or a success that changes nothing.
            raise ValueError(self._frozen_vocab_error(args.get("classes") or []))

        elif action == "config":
            cfg = {k: v for k, v in args.items() if k not in ('action', 'instance_id') and v is not None and v != ''}
            # An old card still carrying `classes` reaches here. Refuse the
            # whole config call rather than applying confidence/fps and
            # dropping classes on the floor: a half-applied config is the
            # failure mode this is meant to prevent.
            if cfg.get("classes"):
                self._rejected_classes = list(cfg["classes"])
                raise ValueError(self._frozen_vocab_error(cfg["classes"]))
            if "stream_input_size" in cfg:
                if not instance_id:
                    raise ValueError("stream_input_size requires instance_id")
                if cfg["stream_input_size"] not in ("640", "960"):
                    raise ValueError("stream_input_size must be 640 or 960")
            if instance_id:
                with self._nodes_lock:
                    self._instance_configs[instance_id] = cfg
                    running = instance_id in self._nodes
                # If instance is running, retire it; the next start picks up
                # the new config.
                if running:
                    self._retire_node(instance_id)
                return {"status": "configured", "instance_id": instance_id, "config": cfg}
            else:
                # Update global defaults
                if "confidence" in cfg:
                    self._confidence = float(cfg["confidence"])
                if "fps" in cfg:
                    self._fps = int(cfg["fps"])
                if "publish_bbox" in cfg:
                    self._publish_bbox = bool(cfg["publish_bbox"])
                if "publish_overlay" in cfg:
                    self._publish_overlay = bool(cfg["publish_overlay"])
                if "publish_color" in cfg:
                    self._publish_color = _color_level(cfg["publish_color"])
                return {"status": "configured", "config": cfg}

        return None
