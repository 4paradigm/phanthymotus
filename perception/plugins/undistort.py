"""
plugins/undistort.py — UndistortPlugin: 通用相机畸变校正卡片。

零配置、无卡片选项：接入一路 `image/jpeg` 视频流，自动从 Core 在 `start` 时传入的
上游 `motus.camera/1` 声明中读取 `K` / `D` / `distortion_model`，在帧尺寸上构建
并缓存 `cv2.remap` 查找表，输出校正后的 `image/jpeg` 视频流并更新下游
`camera_info`（`distortion_model="none"`, `D=[0, 0, 0, 0, 0]`, `K=new_K`）。

当上游未声明 `camera_info`、缺少有效内参或畸变系数全零时，不做猜测，原样透传
JPEG 并在 `info()` 中写明原因（`mode="passthrough"`）。
"""

from __future__ import annotations

import itertools
import logging
import math
import threading

import cv2
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from plugins.camera_info import SCHEMA, for_topic, inherit
from utils.latest_frame import LatestFrame
from utils.log_sampling import SampledLogGate, escape_log_text
from utils.qos import CAMERA_QOS
from utils.ros_lifecycle import dispose_node

log = logging.getLogger(__name__)

_PINHOLE_MODELS = ("plumb_bob", "rational_polynomial")
_FISHEYE_MODELS = ("equidistant", "fisheye")
_NODE_SEQUENCE = itertools.count()

TOOLS = [{
    "name": "undistort",
    "type": "processor",
    "multiInstance": True,
    "description": (
        "Undistort a camera JPEG stream automatically using the upstream camera's "
        "camera_info intrinsics and distortion parameters (no configuration required). "
        "Passes frames through unchanged when distortion parameters are absent or zero."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start", "stop", "info"]},
            "input_topic": {"type": "string", "description": "Uncorrected camera JPEG topic"},
        },
        "required": ["action"],
        "x-action-params": {
            "start": {"params": ["input_topic"]},
            "stop": {"params": []},
            "info": {"params": []},
        },
    },
    "topic_in": [{"format": "image/jpeg", "desc": "Uncorrected camera JPEG"}],
    "topic_out": [{"format": "image/jpeg", "desc": "Undistorted camera JPEG"}],
}]


def output_topics(input_topic: str) -> list:
    return [{**TOOLS[0]["topic_out"][0], "topic": f"{input_topic}/undistort"}]


def parse_intrinsics(camera: dict, width: int, height: int):
    """Return `(K, D, model, reason)` for a `width x height` frame.

    When distortion correction cannot be applied, returns `(None, None, model, reason)`.
    """
    if not camera:
        return None, None, "unknown", "no_camera_info"
    model = str(camera.get("distortion_model") or "").lower()
    if model in ("", "unknown"):
        vendor_model = str((camera.get("vendor") or {}).get("ros_distortion_model") or "").lower()
        if vendor_model:
            model = vendor_model
    if model == "none":
        return None, None, "none", "no_distortion"
    if model not in _PINHOLE_MODELS and model not in _FISHEYE_MODELS:
        return None, None, model or "unknown", "unsupported_model"

    K, src_w, src_h = camera.get("K"), camera.get("width"), camera.get("height")
    if K is None or not src_w or not src_h:
        return None, None, model, "missing_intrinsics"
    try:
        k = np.array(K, dtype=np.float64).reshape(3, 3)
        sx, sy = float(width) / float(src_w), float(height) / float(src_h)
    except (TypeError, ValueError, ZeroDivisionError):
        return None, None, model, "invalid_intrinsics"
    if not (np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0 and sx > 0 and sy > 0):
        return None, None, model, "invalid_intrinsics"
    k[0] *= sx
    k[1] *= sy

    D = camera.get("D")
    if D is None:
        return None, None, model, "no_distortion"
    try:
        d = np.array(D, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None, None, model, "invalid_distortion"
    if d.size == 0:
        return None, None, model, "no_distortion"
    if not np.isfinite(d).all():
        return None, None, model, "invalid_distortion"
    if model in _FISHEYE_MODELS:
        if d.size < 4:
            return None, None, model, "invalid_distortion"
        d = d[:4]
    elif d.size not in (4, 5, 8, 12, 14):
        return None, None, model, "invalid_distortion"
    if not np.any(d != 0.0):
        return None, None, model, "no_distortion"
    return k, d, model, "ok"


def build_undistort_maps(camera: dict, width: int, height: int):
    """Build `(map1, map2, new_K, reason)` or `(None, None, None, reason)`."""
    K, D, model, reason = parse_intrinsics(camera, width, height)
    if K is None:
        return None, None, None, reason
    size = (width, height)
    if model in _FISHEYE_MODELS:
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D.reshape(4, 1), size, np.eye(3), balance=0.0,
        )
        if not (np.isfinite(new_K).all() and new_K[0, 0] > 0 and new_K[1, 1] > 0):
            return None, None, None, "invalid_intrinsics"
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D.reshape(4, 1), np.eye(3), new_K, size, cv2.CV_16SC2,
        )
    else:
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, size, alpha=0.0, newImgSize=size)
        if not (np.isfinite(new_K).all() and new_K[0, 0] > 0 and new_K[1, 1] > 0):
            return None, None, None, "invalid_intrinsics"
        map1, map2 = cv2.initUndistortRectifyMap(
            K, D, None, new_K, size, cv2.CV_16SC2,
        )
    return map1, map2, new_K, "ok"


def rectified_camera_info(camera: dict, topic: str, width: int, height: int, new_K) -> list:
    """Emit downstream `motus.camera/1` for the rectified output port."""
    if new_K is None:
        return inherit(camera, topic=topic, fmt="image/jpeg", stage="undistort",
                       width=width, height=height)
    fx, fy = float(new_K[0, 0]), float(new_K[1, 1])
    hfov = math.atan((width / 2.0) / fx) if fx > 0 else None
    vfov = math.atan((height / 2.0) / fy) if fy > 0 else None
    return inherit(
        camera,
        topic=topic,
        fmt="image/jpeg",
        stage="undistort",
        width=width,
        height=height,
        K=np.asarray(new_K, dtype=np.float64).ravel().tolist(),
        D=[0.0, 0.0, 0.0, 0.0, 0.0],
        distortion_model="none",
        half_fov_rad=hfov,
        half_fov_v_rad=vfov,
    )


class _UndistortNode(Node):
    def __init__(self, input_topic: str, camera: dict):
        super().__init__(f"undistort_{next(_NODE_SEQUENCE)}")
        self.input_topic = input_topic
        self.camera = camera
        self.topic_out = output_topics(input_topic)
        self._out_topic = self.topic_out[0]["topic"]
        self._frames = LatestFrame()
        self._stopping = threading.Event()
        self._log_gate = SampledLogGate()
        self._cache_size = None
        self._map1 = None
        self._map2 = None
        self._new_K = None
        self._mode = "waiting"
        self._reason = "waiting_for_frame"
        self._last_error = ""
        self._frames_published = 0
        self._lock = threading.Lock()
        self._pub = self.create_publisher(CompressedImage, self._out_topic, CAMERA_QOS)
        self.create_subscription(CompressedImage, input_topic, self._frames.push, CAMERA_QOS)
        self._worker = threading.Thread(target=self._run, name=self.get_name(), daemon=True)
        # Precompute maps (or passthrough reason) before returning from start()
        # so downstream cards receive rectified new_K / D=0 instead of unrectified
        # upstream parameters when agent-core caches info() at graph start.
        if not self.camera:
            self._mode = "passthrough"
            self._reason = "no_camera_info"
        else:
            src_w, src_h = self.camera.get("width"), self.camera.get("height")
            if src_w and src_h:
                try:
                    self._ensure_maps(int(src_w), int(src_h))
                except Exception as exc:
                    self._mode = "passthrough"
                    self._reason = "invalid_intrinsics"
                    self._last_error = f"could not precompute undistort maps: {exc}"

    def start(self):
        self._worker.start()

    def stop(self):
        self._stopping.set()
        self._frames.close()
        if self._worker.ident is not None:
            self._worker.join(timeout=2)

    def info(self) -> dict:
        state = "running" if self._worker.is_alive() else "error"
        with self._lock:
            mode = self._mode
            reason = self._reason
            last_error = self._last_error
            frames_published = self._frames_published
            cache_size = self._cache_size
            new_K = self._new_K
        out = {
            "state": state,
            "mode": mode,
            "reason": reason,
            "frames_published": frames_published,
            "topic_in": [{"topic": self.input_topic, "format": "image/jpeg"}],
            "topic_out": self.topic_out,
            "last_error": last_error,
        }
        w, h = cache_size if cache_size else (self.camera.get("width"), self.camera.get("height"))
        declared = (
            rectified_camera_info(self.camera, self._out_topic, w, h, new_K)
            if (w and h) else []
        )
        if declared:
            out["camera_info"] = declared
        return out

    def _ensure_maps(self, width: int, height: int):
        if self._cache_size == (width, height):
            return self._map1, self._map2, self._new_K, self._reason
        map1, map2, new_K, reason = build_undistort_maps(self.camera, width, height)
        with self._lock:
            self._cache_size = (width, height)
            self._map1 = map1
            self._map2 = map2
            self._new_K = new_K
            self._reason = reason
            self._mode = "rectified" if map1 is not None else "passthrough"
        return map1, map2, new_K, reason

    def _run(self):
        while not self._stopping.is_set():
            msg = self._frames.pop(timeout=1.0)
            if msg is None:
                continue
            try:
                out_msg = self._process(msg)
            except Exception as exc:
                err = f"could not undistort frame: {exc}"
                with self._lock:
                    self._last_error = err
                should_log, _, _ = self._log_gate.check("error")
                if should_log:
                    log.warning("[undistort] %s: %s", self.input_topic, escape_log_text(err))
                continue
            if self._stopping.is_set():
                break
            self._pub.publish(out_msg)
            with self._lock:
                self._last_error = ""
                self._frames_published += 1

    def _process(self, msg) -> CompressedImage:
        raw = bytes(msg.data)
        if not self.camera:
            return self._wrap_jpeg(msg.header, raw)

        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("not a decodable JPEG")
        height, width = image.shape[:2]
        map1, map2, _new_K, _reason = self._ensure_maps(width, height)
        if map1 is None:
            return self._wrap_jpeg(msg.header, raw)
        rectified = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)
        ok, encoded = cv2.imencode(".jpg", rectified)
        if not ok:
            raise RuntimeError("could not encode the undistorted JPEG")
        return self._wrap_jpeg(msg.header, encoded.tobytes())

    @staticmethod
    def _wrap_jpeg(header, data: bytes) -> CompressedImage:
        out = CompressedImage()
        out.header = header
        out.format = "jpeg"
        out.data = data
        return out


class UndistortPlugin:
    PREFIX = "undistort"

    def __init__(self, cfg: dict, executor):
        del cfg
        self._executor = executor
        self._nodes: dict = {}
        self._lock = threading.Lock()

    def get_tools(self):
        return TOOLS

    def dispatch(self, name: str, args: dict):
        args = args or {}
        action = args.get("action", name)
        instance = args.get("instance_id") or ""
        topic = args.get("input_topic") or ""
        key = instance or topic
        if action == "start":
            return self._start(key, topic, args.get("camera_info"))
        if action == "stop":
            self._stop(key)
            return {"state": "idle"}
        if action == "info":
            with self._lock:
                node = self._nodes.get(key)
                if node is not None:
                    return node.info()
            ports = output_topics(topic) if topic.startswith("/") else TOOLS[0]["topic_out"]
            return {"state": "idle", "topic_out": ports}
        return None

    def _start(self, key: str, topic: str, camera_info) -> dict:
        if not topic.startswith("/"):
            return {"state": "error", "error": "Connect a camera: input_topic must be an absolute JPEG topic."}
        camera = for_topic(camera_info, topic)
        if camera.get("schema") != SCHEMA:
            camera = {}
        with self._lock:
            try:
                node = _UndistortNode(topic, camera)
            except Exception as exc:
                return {"state": "error", "error": str(exc)}
            previous = self._nodes.pop(key, None)
            if previous is not None:
                self._dispose(previous)
            self._executor.add_node(node)
            self._nodes[key] = node
            node.start()
            return node.info()

    def _stop(self, key: str = ""):
        with self._lock:
            nodes = [self._nodes.pop(key)] if key in self._nodes else []
            if not key:
                nodes, self._nodes = list(self._nodes.values()), {}
            for node in nodes:
                self._dispose(node)

    def _dispose(self, node: _UndistortNode):
        node.stop()
        dispose_node(self._executor, node, label=node.input_topic)

    def shutdown(self):
        self._stop()
