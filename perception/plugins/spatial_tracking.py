"""Synchronize VOP tracks with calibrated depth and publish a 3D scene."""

from collections import OrderedDict, deque
import json
import math
import threading
import zlib

import cv2
import numpy as np

from plugins.spatial_geometry import foreground_points, project_depth
from utils.ros_lifecycle import dispose_node

STATE = "/perception/spatial_tracking/objects"
VIEW = "/perception/spatial_tracking/view"
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]
COLORS = [(215, 235, 75), (80, 160, 255), (205, 115, 255), (115, 245, 135)]


def render_scene(objects):
    image = np.full((480, 640, 3), (32, 26, 21), dtype=np.uint8)
    points = [point for obj in objects for point in obj["corners"] + obj["trail"]]
    extent = max(2.0, max((abs(v) for point in points for v in point), default=0))
    scale = 155 / extent

    def pixel(point):
        x, y, z = point
        return round(320 + scale * (.65 * x - .9 * y)), round(365 - scale * (.28 * x + .25 * y + z))

    def line(a, b, color, width=1):
        cv2.line(image, pixel(a), pixel(b), color, width, cv2.LINE_AA)

    for i in range(-4, 9):
        step = i * extent / 8
        line((step, -extent / 2, 0), (step, extent, 0), (73, 63, 56))
        line((-extent / 2, step, 0), (extent, step, 0), (73, 63, 56))
    for axis, color in enumerate(((80, 85, 255), (85, 235, 90), (255, 155, 75))):
        endpoint = np.eye(3)[axis] * extent / 5
        line((0, 0, 0), endpoint, color, 2)
        cv2.putText(image, "XYZ"[axis], pixel(endpoint), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1)
    for obj in objects:
        color = COLORS[obj["track_id"] % len(COLORS)]
        for first, second in EDGES:
            line(obj["corners"][first], obj["corners"][second], color, 2)
        for first, second in zip(obj["trail"], obj["trail"][1:]):
            line(first, second, (95, 215, 255), 2)
        label = f'{obj["name"]} #{obj["track_id"]}'
        x, y = pixel(obj["corners"][-1])
        (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
        cv2.putText(image, label, (min(max(x, 4), max(4, image.shape[1] - width - 4)), y),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode spatial scene")
    return encoded.tobytes()


class SpatialTracker:
    def __init__(self, profile, ground_classes):
        profile = json.loads(profile) if isinstance(profile, str) else profile
        self.calibration = profile["calibration"]
        self.basis = np.asarray(profile["ground_basis"], dtype=float)
        self.offset = np.asarray(profile["ground_offset_m"], dtype=float)
        self.frame_id = profile["frame_id"]
        if (self.basis.shape != (3, 3) or self.offset.shape != (3,)
                or not np.isfinite(self.offset).all()
                or not np.allclose(self.basis @ self.basis.T, np.eye(3), atol=1e-4)
                or np.linalg.det(self.basis) < 0
                or not isinstance(self.frame_id, str) or not self.frame_id):
            raise ValueError("Invalid ground transform")
        for key in ("rgb", "depth"):
            camera = self.calibration[key]
            if (len(camera["coeffs"]) != 5 or any(camera["coeffs"])
                    or any(not math.isfinite(camera[k]) for k in ("fx", "fy", "ppx", "ppy"))
                    or min(camera["fx"], camera["fy"], camera["width"], camera["height"]) <= 0):
                raise ValueError("Expected valid zero-distortion camera intrinsics")
        if (not 0 < self.calibration["depth_scale_m"] <= 0.01
                or np.asarray(self.calibration["rotation_column_major"]).shape != (9,)
                or np.asarray(self.calibration["translation_m"]).shape != (3,)
                or not np.isfinite(self.calibration["rotation_column_major"]).all()
                or not np.isfinite(self.calibration["translation_m"]).all()):
            raise ValueError("Invalid depth calibration")
        self.ground_classes = {name.strip().casefold() for name in ground_classes.split(",") if name.strip()}
        self.tracks = {}
        self.last_stamp = None

    def process(self, stamp, depth, detections):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError("Source timestamps must increase")
        points, pixels = project_depth(depth, self.calibration)
        self.last_stamp = stamp
        self.tracks = {key: history for key, history in self.tracks.items()
                       if stamp - history[0] <= 2_000_000_000}
        objects = []
        seen = set()
        for detection in detections:
            track_id, box = detection.get("track_id"), detection.get("bbox")
            if type(track_id) is not int or track_id <= 0 or track_id in seen:
                continue
            if (not isinstance(box, list) or len(box) != 4
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                continue
            seen.add(track_id)
            name = str(detection.get("name", "object"))
            foreground, status = foreground_points(points, pixels, box, .16)
            if foreground is None:
                continue
            low, high = np.percentile(foreground @ self.basis.T + self.offset, [5, 95], axis=0)
            grounded = name.casefold() in self.ground_classes and float(high[2]) > 0
            if grounded:
                low[2] = 0
            history = self.tracks.get(track_id)
            if history is None or stamp - history[0] > 500_000_000:
                window, trail = deque(maxlen=5), deque(maxlen=60)
            else:
                _, window, trail = history
            window.append(np.stack([low, high]))
            low, high = np.median(window, axis=0)
            center = ((low + high) / 2).tolist()
            trail.append((stamp, center))
            while stamp - trail[0][0] > 2_000_000_000:
                trail.popleft()
            self.tracks[track_id] = (stamp, window, trail)
            corners = [[x, y, z] for x in (low[0], high[0])
                       for y in (low[1], high[1]) for z in (low[2], high[2])]
            objects.append(dict(name=name, track_id=track_id, bbox=box, center_m=center,
                                size_m=(high - low).tolist(), corners=corners,
                                grounded=grounded, depth_status=status,
                                trail=[point for _, point in trail]))
        return dict(source_stamp_ns=str(stamp), frame_id=self.frame_id, objects=objects)


class SpatialTrackingPlugin:
    PREFIX = "spatial_tracking"

    def __init__(self, config, executor):
        self.executor = executor
        self.profile = config.get("profile", "")
        self.ground_classes = config.get("ground_classes", "")
        self.node = None
        self.lock = threading.RLock()
        self.status = "idle"

    def get_tools(self):
        return [{
            "name": self.PREFIX,
            "type": "processor",
            "multiInstance": False,
            "description": "VOP Track ID + calibrated depth → ground-frame 3D boxes and trails.",
            "inputSchema": {"type": "object", "properties": {"action": {
                "type": "string", "enum": ["start", "stop", "info", "config"]}}, "required": ["action"]},
            "topic_in": [{"format": "data/json", "desc": "VOP objects with source timestamps"},
                         {"format": "image/depth-zlib", "desc": "Native depth from the same camera"}],
            "topic_out": [{"topic": STATE, "format": "data/json"},
                          {"topic": VIEW, "format": "image/jpeg"}],
            "configSchema": {"type": "object", "properties": {
                "profile": {"type": "string", "default": "", "scope": "instance",
                            "description": "Calibration and ground transform JSON"},
                "ground_classes": {"type": "string", "default": "", "scope": "instance",
                                   "description": "Comma-separated classes known to be on the floor"},
            }},
        }]

    def dispatch(self, name, args):
        args = args or {}
        action = args.get("action", name)
        with self.lock:
            if action == "info":
                return {"state": self.status, "topic_out": self.get_tools()[0]["topic_out"]}
            if action == "stop":
                self.shutdown()
                return {"state": "idle"}
            if action == "config":
                if self.node is not None:
                    return {"state": "error", "message": "Stop spatial tracking before changing calibration"}
                self.profile = args.get("profile", self.profile)
                self.ground_classes = args.get("ground_classes", self.ground_classes)
                return {"state": "configured", "topic_out": self.get_tools()[0]["topic_out"]}
            if action != "start":
                return None
            if self.node is not None:
                return {"state": "running"}
            try:
                self._start(args)
            except (ValueError, KeyError, TypeError, RuntimeError) as error:
                self.shutdown()
                return {"state": "error", "message": str(error)}
            return {"state": "running"}

    def _start(self, args):
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        topics = list(args.get("input_topics") or [])
        if args.get("input_topic") and args["input_topic"] not in topics:
            topics.append(args["input_topic"])
        objects = next((topic for topic in topics if topic.endswith("/objects")), None)
        depth = next((topic for topic in topics if topic.endswith("/depth")), None)
        if not objects or not depth:
            raise ValueError("Connect VOP objects and native camera depth")
        profile = args.get("profile") or self.profile
        if not profile:
            raise ValueError("Set the camera calibration and ground transform profile")
        tracker = SpatialTracker(profile, args.get("ground_classes", self.ground_classes))
        node = self.node = Node(self.PREFIX)
        output = node.create_publisher(String, STATE, 1)
        view = node.create_publisher(CompressedImage, VIEW, 1)
        depths, pending = OrderedDict(), OrderedDict()

        def publish(stamp):
            if stamp not in depths or stamp not in pending:
                return
            data, header = depths.pop(stamp)
            detections = pending.pop(stamp)
            if tracker.last_stamp is not None and stamp <= tracker.last_stamp:
                return
            try:
                result = tracker.process(stamp, data, detections)
                jpeg = render_scene(result["objects"])
            except (ValueError, RuntimeError, zlib.error, cv2.error) as error:
                node.get_logger().warning(str(error), throttle_duration_sec=5)
                return
            output.publish(String(data=json.dumps(result, allow_nan=False)))
            image = CompressedImage(format="jpeg", data=jpeg)
            image.header.stamp = header.stamp
            image.header.frame_id = tracker.frame_id
            view.publish(image)

        def store(cache, stamp, value):
            cache[stamp] = value
            if len(cache) > 24:
                cache.popitem(last=False)
            publish(stamp)

        def receive_depth(message):
            stamp = message.header.stamp
            ns = stamp.sec * 10**9 + stamp.nanosec
            if ns > 0:
                store(depths, ns, (bytes(message.data), message.header))

        def receive_objects(message):
            try:
                payload = json.loads(message.data)
                stamp = int(payload["source_stamp_ns"])
                detections = payload["objects"]
                if stamp <= 0 or not isinstance(detections, list):
                    raise ValueError("Missing valid source stamp or objects")
            except (ValueError, KeyError, TypeError):
                node.get_logger().warning("VOP input requires source_stamp_ns and objects",
                                          throttle_duration_sec=5)
                return
            store(pending, stamp, [obj for obj in detections if isinstance(obj, dict)])

        node.create_subscription(String, objects, receive_objects, qos_profile_sensor_data)
        node.create_subscription(CompressedImage, depth, receive_depth, qos_profile_sensor_data)
        self.executor.add_node(node)
        self.status = "running"

    def shutdown(self):
        with self.lock:
            if self.node is not None:
                dispose_node(self.executor, self.node)
                self.node = None
            self.status = "idle"
