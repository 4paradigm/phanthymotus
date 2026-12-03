"""
plugins/aruco.py — ArucoPlugin: ArUco 标记定位。

订阅相机 image/jpeg，找出同一帧里所选词典的全部标记，发布每个标记的 ID、
像素角点，以及它在相机光学坐标系（+X 右、+Y 下、+Z 前）中的位姿。

位姿需要相机内参，取自 Core 在 start 时传入的上游 motus.camera/1 声明：有 K
就用 K，只有视场角就由视场角推出焦距。两样都没有时只报 ID 和角点、不报位姿
—— 拿一个假设的视场角算出来的米数看着可信、实际可能差得很远，这正是
camera_info 要杜绝的那类错误（见 plugins/camera_info.py）。
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import threading

import cv2
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from plugins.camera_info import SCHEMA, for_topic
from utils.latest_frame import LatestFrame
from utils.log_sampling import SampledLogGate, escape_log_text
from utils.qos import CAMERA_QOS
from utils.ros_lifecycle import dispose_node

log = logging.getLogger(__name__)

DICTIONARIES = ("DICT_4X4_50", "DICT_5X5_50", "DICT_6X6_250", "DICT_7X7_50")
DEFAULTS = {"dictionary": "DICT_4X4_50", "marker_size_m": 0.1, "rate_hz": 5.0, "publish_overlay": True}
_NODE_SEQUENCE = itertools.count()

TOOLS = [{
    "name": "aruco",
    "type": "processor",
    "multiInstance": True,
    "description": "Locate ArUco markers in a camera feed: ID, pixel corners and, when the camera declares "
                   "its intrinsics, the 3D pose in the camera optical frame (metres).",
    "inputSchema": {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": ["start", "stop", "info", "config"]},
                       "input_topic": {"type": "string", "description": "Camera JPEG topic"}},
        "required": ["action"],
        "x-action-params": {"start": {"params": ["input_topic"]}, "stop": {"params": []},
                            "info": {"params": []}, "config": {"params": []}},
    },
    "configSchema": {"type": "object", "properties": {
        "dictionary": {"type": "string", "enum": list(DICTIONARIES), "default": DEFAULTS["dictionary"],
                       "scope": "instance", "description": "The dictionary the markers were printed from"},
        "marker_size_m": {"type": "number", "exclusiveMinimum": 0, "default": DEFAULTS["marker_size_m"],
                          "scope": "instance",
                          "description": "Outer side of the black square in metres, white margin excluded"},
        "rate_hz": {"type": "number", "minimum": 0.1, "maximum": 30, "default": DEFAULTS["rate_hz"],
                    "scope": "instance", "description": "Maximum frames processed per second"},
        "publish_overlay": {"type": "boolean", "default": DEFAULTS["publish_overlay"], "scope": "instance",
                            "description": "Publish a JPEG with marker outlines and axes"},
    }},
    "topic_in": [{"format": "image/jpeg", "desc": "Camera JPEG"}],
    "topic_out": [{"format": "data/json", "desc": "Marker IDs and poses"},
                  {"format": "image/jpeg", "desc": "Marker outlines and axes"}],
}]


def output_topics(input_topic: str) -> list:
    return [{**TOOLS[0]["topic_out"][0], "topic": f"{input_topic}/aruco"},
            {**TOOLS[0]["topic_out"][1], "topic": f"{input_topic}/aruco/overlay"}]


def normalize_options(options: dict) -> dict:
    """Coerced options, or ValueError naming the bad one."""
    out = dict(options)
    if out["dictionary"] not in DICTIONARIES:
        raise ValueError(f"dictionary must be one of {', '.join(DICTIONARIES)}")
    try:
        out["marker_size_m"] = float(out["marker_size_m"])
        out["rate_hz"] = float(out["rate_hz"])
    except (TypeError, ValueError):
        raise ValueError("marker_size_m and rate_hz must be numbers") from None
    if not (math.isfinite(out["marker_size_m"]) and out["marker_size_m"] > 0):
        raise ValueError("marker_size_m must be a positive number of metres")
    if not 0.1 <= out["rate_hz"] <= 30:
        raise ValueError("rate_hz must be between 0.1 and 30")
    overlay = out["publish_overlay"]
    out["publish_overlay"] = overlay if isinstance(overlay, bool) else str(overlay).lower() in ("1", "true")
    return out


def camera_matrix(camera: dict, width: int, height: int):
    """`(K, D, source)` for a width x height frame; `(None, None, "none")` without intrinsics."""
    K, w, h = camera.get("K"), camera.get("width"), camera.get("height")
    if K is not None and w and h:
        try:
            k = np.array(K, dtype=np.float64).reshape(3, 3)
        except (TypeError, ValueError):
            k = None
        if k is not None and np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0:
            # K is in pixels of the declared size; follow a resize, axis by axis.
            k[0] *= width / w
            k[1] *= height / h
            D = camera.get("D") if camera.get("distortion_model") in ("plumb_bob", "rational_polynomial") else None
            try:
                d = np.array(D, dtype=np.float64).ravel() if D else None
            except (TypeError, ValueError):
                d = None
            if d is not None and (d.size not in (4, 5, 8) or not np.isfinite(d).all()):
                d = None
            return k, d, "camera_info"

    def focal(key, extent):
        angle = camera.get(key)
        if isinstance(angle, (int, float)) and 0 < angle < math.pi / 2:
            return extent / 2 / math.tan(angle)
        return None

    fx, fy = focal("half_fov_rad", width), focal("half_fov_v_rad", height)
    if fx is None and fy is None:
        return None, None, "none"
    fx, fy = fx or fy, fy or fx  # one known angle: square pixels
    return np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]]), None, "half_fov"


def make_detector(dictionary: str):
    """`detect(gray) -> (corners, ids, rejected)` across the OpenCV 4.6 / 4.7+ API split."""
    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        raise RuntimeError(f"OpenCV {getattr(cv2, '__version__', '?')} in this image has no aruco module")
    marker_dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    if hasattr(aruco, "ArucoDetector"):
        return aruco.ArucoDetector(marker_dictionary, aruco.DetectorParameters()).detectMarkers
    parameters = aruco.DetectorParameters_create()
    return lambda gray: aruco.detectMarkers(gray, marker_dictionary, parameters=parameters)


def solve_pose(corners, size_m: float, K, D):
    """`(rvec, tvec, reprojection_px)` of one square marker, or None."""
    half = size_m / 2
    # SOLVEPNP_IPPE_SQUARE's corner order, which is also the detector's.
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(square, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = list(zip(rvecs, tvecs))
    # Head-on, IPPE can return only flipped solutions (141 px off on a clean
    # synthetic frame) while reporting them as its best; the iterative solver does not.
    ok, rvec, tvec = cv2.solvePnP(square, corners, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        candidates.append((rvec, tvec))
    best = None
    for rvec, tvec in candidates:
        projected, _ = cv2.projectPoints(square, rvec, tvec, K, D)
        error = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - corners) ** 2, axis=1))))
        if np.isfinite(error) and (best is None or error < best[2]):
            best = rvec, tvec, error
    return best


class _ArucoNode(Node):
    def __init__(self, input_topic: str, options: dict, camera: dict):
        super().__init__(f"aruco_{next(_NODE_SEQUENCE)}")
        self.input_topic = input_topic
        self.options = options
        self.camera = camera
        self.topic_out = output_topics(input_topic)
        self.last_error = ""
        self._detect = make_detector(options["dictionary"])
        self._frames = LatestFrame()
        self._stopping = threading.Event()
        self._log_gate = SampledLogGate()
        self._poses = self.create_publisher(String, self.topic_out[0]["topic"], 1)
        self._overlay = (self.create_publisher(CompressedImage, self.topic_out[1]["topic"], 1)
                         if options["publish_overlay"] else None)
        self.create_subscription(CompressedImage, input_topic, self._frames.push, CAMERA_QOS)
        self._worker = threading.Thread(target=self._run, name=self.get_name(), daemon=True)

    def start(self):
        self._worker.start()

    def stop(self):
        self._stopping.set()
        self._frames.close()
        if self._worker.ident is not None:
            self._worker.join(timeout=2)

    def info(self) -> dict:
        state = "running" if self._worker.is_alive() else "error"
        return {"state": state, "topic_in": [{"topic": self.input_topic, "format": "image/jpeg"}],
                "topic_out": self.topic_out, "intrinsics": camera_matrix(self.camera, 1, 1)[2],
                "last_error": self.last_error}

    def _run(self):
        interval = 1.0 / self.options["rate_hz"]
        while not self._stopping.is_set():
            msg = self._frames.pop(timeout=1.0)
            if msg is None:
                continue
            try:
                payload, overlay = self._process(msg)
                self.last_error = ""
            except Exception as exc:
                self.last_error = f"could not process camera frame: {exc}"
                payload, overlay = {**self._header(msg), "markers": [], "error": self.last_error}, None
            should_log, _, _ = self._log_gate.check("error" if self.last_error else "ok")
            if self.last_error and should_log:
                log.warning("[aruco] %s: %s", self.input_topic, escape_log_text(self.last_error))
            if self._stopping.is_set():
                break
            message = String()
            message.data = json.dumps(payload)
            self._poses.publish(message)
            if overlay is not None:
                self._overlay.publish(overlay)
            self._stopping.wait(interval)

    def _header(self, msg) -> dict:
        stamp = msg.header.stamp
        return {"camera_id": self.camera.get("id", ""), "frame_id": msg.header.frame_id,
                "stamp": {"sec": getattr(stamp, "sec", 0), "nanosec": getattr(stamp, "nanosec", 0)},
                "dictionary": self.options["dictionary"], "marker_size_m": self.options["marker_size_m"]}

    def _process(self, msg):
        image = cv2.imdecode(np.frombuffer(bytes(msg.data), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("not a decodable JPEG")
        height, width = image.shape[:2]
        K, D, source = camera_matrix(self.camera, width, height)
        corners, ids, _ = self._detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        markers = []
        for marker_id, quad in zip(np.ravel(ids) if ids is not None else (), corners):
            quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
            marker = {"id": int(marker_id), "corners_px": np.round(quad, 1).tolist()}
            pose = solve_pose(quad, self.options["marker_size_m"], K, D) if K is not None else None
            if pose is not None:
                rvec, tvec, error = pose
                marker.update(translation_m=np.round(tvec.ravel(), 4).tolist(),
                              rotation_rvec_rad=np.round(rvec.ravel(), 4).tolist(),
                              distance_m=round(float(np.linalg.norm(tvec)), 4),
                              reprojection_px=round(error, 2))
                if self._overlay is not None:
                    cv2.drawFrameAxes(image, K, D, rvec, tvec, self.options["marker_size_m"] / 2)
            markers.append(marker)
        payload = {**self._header(msg), "intrinsics": source, "markers": sorted(markers, key=lambda m: m["id"])}
        if self._overlay is None:
            return payload, None
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("could not encode the overlay JPEG")
        overlay = CompressedImage()
        overlay.header = msg.header
        overlay.format = "jpeg"
        overlay.data = encoded.tobytes()
        return payload, overlay


class ArucoPlugin:
    PREFIX = "aruco"

    def __init__(self, cfg: dict, executor):
        self._executor = executor
        self._defaults = normalize_options({**DEFAULTS, **{k: cfg[k] for k in DEFAULTS if k in cfg}})
        self._overrides: dict = {}
        self._nodes: dict = {}
        # Held across start/stop: nothing here loads a model, so the longest wait
        # is one frame's processing while a worker winds down.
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
            return self._start(key, instance, topic, args.get("camera_info"))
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
        if action == "config":
            return self._config(instance, args)
        return None

    def _options(self, instance: str) -> dict:
        return normalize_options({**self._defaults, **self._overrides.get(instance, {})})

    def _config(self, instance: str, args: dict) -> dict:
        changes = {k: args[k] for k in DEFAULTS if args.get(k) not in (None, "")}
        with self._lock:
            # ValueError becomes a JSON-RPC error, which makes Core abort the start
            # rather than run on the previous settings.
            options = normalize_options({**self._defaults, **self._overrides.get(instance, {}), **changes})
            if instance:
                self._overrides[instance] = {k: options[k] for k in changes}
            else:
                self._defaults = options
        return {"state": "configured", "message": "Settings take effect on the next start."}

    def _start(self, key: str, instance: str, topic: str, camera_info) -> dict:
        if not topic.startswith("/"):
            return {"state": "error", "error": "Connect a camera: input_topic must be an absolute JPEG topic."}
        camera = for_topic(camera_info, topic)
        if camera.get("schema") != SCHEMA:
            camera = {}
        with self._lock:
            try:
                node = _ArucoNode(topic, self._options(instance), camera)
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

    def _dispose(self, node: _ArucoNode):
        node.stop()
        dispose_node(self._executor, node, label=node.input_topic)

    def shutdown(self):
        self._stop()
