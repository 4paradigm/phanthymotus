"""Synchronize VOP tracks with calibrated depth and publish a 3D scene."""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import threading
import time
import zlib

import cv2
import numpy as np

from plugins.spatial_geometry import foreground_points, project_depth
from utils.ros_lifecycle import dispose_node

STATE = "/perception/spatial_tracking/objects"
VIEW = "/perception/spatial_tracking/view"
TF_FALLBACK_NS = 500_000_000
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]
COLORS = [(215, 235, 75), (80, 160, 255), (205, 115, 255), (115, 245, 135)]


def quaternion_rotation(x, y, z, w):
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid TF quaternion")
    x, y, z, w = (v / norm for v in (x, y, z, w))
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


class PlanarOdometry:
    """Start-local flat-ground frame using G1 locomotion state."""

    def __init__(self, camera_offset_xy, waist_pivot_z=None):
        self.offset = np.asarray(camera_offset_xy, dtype=float)
        if self.offset.shape != (2,) or not np.isfinite(self.offset).all():
            raise ValueError("相机水平安装偏移无效")
        self.samples = deque(maxlen=60)
        self.waist_samples = deque(maxlen=60)
        self.waist_pivot_z = waist_pivot_z
        self.origin = None

    def add(self, stamp, message):
        x, y = map(float, message["position"][:2])
        yaw = float(message["imu"]["rpy"][2])
        if all(math.isfinite(value) for value in (x, y, yaw)):
            self.samples.append((stamp, x, y, yaw))

    def add_waist(self, stamp, message):
        angles = {joint["idx"]: float(joint["q"]) for joint in message["joints"]
                  if joint["idx"] in (12, 13, 14)}
        yaw, roll, pitch = (angles[index] for index in (12, 13, 14))
        if all(math.isfinite(value) for value in (yaw, roll, pitch)):
            self.waist_samples.append((stamp, yaw, roll, pitch))

    def transform(self, stamp):
        if not self.samples:
            return None
        sample = min(self.samples, key=lambda item: abs(item[0] - stamp))
        if abs(sample[0] - stamp) > 200_000_000:
            return None
        articulating = self.waist_pivot_z is not None
        if articulating:
            if not self.waist_samples:
                return None
            waist = min(self.waist_samples, key=lambda item: abs(item[0] - stamp))
            if abs(waist[0] - stamp) > 200_000_000:
                return None
        _, x, y, yaw = sample
        if self.origin is None:
            self.origin = (x, y, yaw)
        x0, y0, yaw0 = self.origin

        def rotation(angle):
            c, s = math.cos(angle), math.sin(angle)
            return np.array([[c, -s], [s, c]])

        body_rotation = np.eye(3)
        body_rotation[:2, :2] = rotation(yaw - yaw0)
        offset = np.r_[rotation(-yaw0) @ [x - x0, y - y0], 0.]
        camera_offset = np.r_[self.offset, 0.]
        if not articulating:
            return body_rotation, offset + body_rotation @ camera_offset

        _, waist_yaw, roll, pitch = waist
        waist_rotation = np.eye(3)
        waist_rotation[:2, :2] = rotation(waist_yaw)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        roll_rotation = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        pitch_rotation = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        waist_rotation = waist_rotation @ roll_rotation @ pitch_rotation
        pivot = np.array([0., 0., self.waist_pivot_z])
        return (body_rotation @ waist_rotation,
                offset + body_rotation @ (pivot + waist_rotation @ (camera_offset - pivot)))


def render_scene(objects):
    image = np.full((480, 640, 3), (32, 26, 21), dtype=np.uint8)
    points = [point for obj in objects for point in obj["corners"] + obj["trail"]]
    extent = max(2.0, max((abs(v) for point in points for v in point), default=0))
    # View from behind the camera, looking forward and slightly down.
    focal = 380
    setback = max(2.0, extent * 0.85)
    eye_height = setback * 0.73
    pitch_sin, pitch_cos = math.sin(.42), math.cos(.42)
    yaw_sin, yaw_cos = math.sin(.09), math.cos(.09)

    def pixel(point):
        x, y, z = point
        forward = yaw_cos * x - yaw_sin * y + setback
        left = yaw_sin * x + yaw_cos * y
        up = z - eye_height
        distance = max(0.15, pitch_cos * forward - pitch_sin * up)
        vertical = pitch_sin * forward + pitch_cos * up
        return round(320 - focal * left / distance), round(300 - focal * vertical / distance)

    def line(a, b, color, width=1):
        cv2.line(image, pixel(a), pixel(b), color, width, cv2.LINE_AA)

    for i in range(25):
        step = i * extent / 8
        line((step, -2 * extent, 0), (step, 2 * extent, 0), (73, 63, 56))
    for i in range(-16, 17):
        step = i * extent / 8
        line((0, step, 0), (3 * extent, step, 0), (73, 63, 56))
    for axis, color in enumerate(((80, 85, 255), (85, 235, 90), (255, 155, 75))):
        endpoint = np.eye(3)[axis] * extent / 5
        line((0, 0, 0), endpoint, color, 2)
        cv2.putText(image, "XYZ"[axis], pixel(endpoint), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1)
    for obj in objects:
        color = COLORS[obj["track_id"] % len(COLORS)]
        for first, second in EDGES:
            line(obj["corners"][first], obj["corners"][second], color)
        for first, second in zip(obj["trail"], obj["trail"][1:]):
            line(first, second, (95, 215, 255))
        label = f'{obj["name"]} #{obj["track_id"]}'
        x, y = pixel(obj["corners"][-1])
        (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
        cv2.putText(image, label, (min(max(x, 4), max(4, image.shape[1] - width - 4)), y),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("无法编码三维场景预览")
    return encoded.tobytes()


class SpatialTracker:
    def __init__(self, profile, ground_classes):
        if not isinstance(ground_classes, str):
            raise ValueError("已知落地类别必须是用英文逗号分隔的文本")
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
            raise ValueError("地面坐标变换无效")
        for key in ("rgb", "depth"):
            camera = self.calibration[key]
            if (len(camera["coeffs"]) != 5 or any(camera["coeffs"])
                    or any(not math.isfinite(camera[k]) for k in ("fx", "fy", "ppx", "ppy"))
                    or min(camera["fx"], camera["fy"], camera["width"], camera["height"]) <= 0):
                raise ValueError("请提供有效的零畸变相机内参")
        if (not 0 < self.calibration["depth_scale_m"] <= 0.01
                or np.asarray(self.calibration["rotation_column_major"]).shape != (9,)
                or np.asarray(self.calibration["translation_m"]).shape != (3,)
                or not np.isfinite(self.calibration["rotation_column_major"]).all()
                or not np.isfinite(self.calibration["translation_m"]).all()):
            raise ValueError("深度相机标定无效")
        self.ground_classes = {name.strip().casefold() for name in ground_classes.split(",") if name.strip()}
        self.tracks = {}
        self.last_stamp = None

    def process(self, stamp, depth, detections, motion=None, optical_pose=None):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError("源帧时间戳必须递增")
        points, pixels = project_depth(depth, self.calibration)
        self.last_stamp = stamp
        self.tracks = {key: history for key, history in self.tracks.items()
                       if stamp - history[0] <= 2_000_000_000}
        objects = []
        depth_rejections = []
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
                depth_rejections.append(dict(track_id=track_id, reason=status))
                continue
            if optical_pose is not None:
                _, rotation, offset = optical_pose
                ground = foreground @ rotation.T + offset
            else:
                ground = foreground @ self.basis.T + self.offset
            if motion is not None and optical_pose is None:
                rotation, offset = motion
                x, y, z = ground.T
                ground = np.column_stack([r[0] * x + r[1] * y + r[2] * z + v
                                          for r, v in zip(rotation, offset)])
            low, high = np.percentile(ground, [5, 95], axis=0)
            grounded = (optical_pose is None and name.casefold() in self.ground_classes
                        and float(high[2]) > 0)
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
        frame_id = (optical_pose[0] if optical_pose is not None else
                    "g1_start_ground" if motion is not None else self.frame_id)
        return dict(source_stamp_ns=str(stamp), frame_id=frame_id, objects=objects,
                    depth_rejections=depth_rejections)


class SpatialTrackingPlugin:
    PREFIX = "spatial_tracking"

    def __init__(self, config, executor):
        self.executor = executor
        self.profile = config.get("profile", "")
        self.default_profile = config.get("default_profile", {})
        self.odometry_topic = config.get("odometry_topic", "")
        self.tf_fixed_frame = config.get("tf_fixed_frame", "")
        self.tf_optical_frame = config.get("tf_optical_frame", "")
        self.visual_pose_correction = config.get("visual_pose_correction", False)
        self.waist_topic = config.get("waist_topic", "")
        self.camera_offset_xy = config.get("camera_offset_xy", [0, 0])
        self.ground_classes = config.get("ground_classes", "")
        self.node = None
        self.tf_listener = None
        self.workers = None
        self.lock = threading.RLock()
        self.status = "idle"

    def get_tools(self):
        return [{
            "name": self.PREFIX,
            "type": "processor",
            "multiInstance": False,
            "description": "使用 VOP 跟踪编号和标定后的深度，输出地面坐标系中的三维框和轨迹。",
            "inputSchema": {"type": "object", "properties": {"action": {
                "type": "string", "enum": ["start", "stop", "info", "config"]}}, "required": ["action"]},
            "topic_in": [{"format": "data/json", "desc": "带源帧时间戳的 VOP 检测结果"},
                         {"format": "image/depth-zlib", "desc": "同一台相机的原始深度图"}],
            "topic_out": [{"topic": STATE, "format": "data/json"},
                          {"topic": VIEW, "format": "image/jpeg"}],
            "configSchema": {"type": "object", "properties": {
                "profile": {"type": "string", "default": "", "scope": "instance",
                            "description": "相机标定与地面坐标变换（JSON）"},
                "ground_classes": {"type": "string", "default": "", "scope": "instance",
                                   "description": "已知落地的类别（例如 box，多个类别用英文逗号分隔）"},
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
                    return {"state": "error", "message": "请先停止三维跟踪，再修改标定"}
                ground_classes = args.get("ground_classes", self.ground_classes)
                if not isinstance(ground_classes, str):
                    return {"state": "error", "message": "已知落地类别必须是用英文逗号分隔的文本"}
                self.profile = args.get("profile", self.profile)
                self.ground_classes = ground_classes
                return {"state": "configured", "topic_out": self.get_tools()[0]["topic_out"]}
            if action != "start":
                return None
            if self.node is not None:
                return {"state": "running"}
            try:
                self._start(args)
            except (ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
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
            raise ValueError("请连接 VOP 检测输出和相机原始深度")
        profile = args.get("profile") or self.profile or self.default_profile
        if not profile:
            raise ValueError("请填写相机标定与地面坐标变换")
        tracker = SpatialTracker(profile, args.get("ground_classes", self.ground_classes))
        visual_pose = None
        if self.visual_pose_correction:
            if not self.tf_fixed_frame:
                raise ValueError("固定场景视觉校正需要 TF 参考坐标系")
            from plugins.spatial_visual_pose import FixedScenePose

            visual_pose = FixedScenePose(tracker.calibration)
        # Nominal G1 D435-to-torso Z offset. The rest comes from the fitted floor.
        waist_pivot_z = float(tracker.offset[2]) - .41987 if self.waist_topic else None
        odometry = (PlanarOdometry(self.camera_offset_xy, waist_pivot_z)
                    if self.odometry_topic and not self.tf_fixed_frame else None)
        node = self.node = Node(self.PREFIX)
        tf_buffer = None
        if self.tf_fixed_frame:
            from rclpy.time import Time
            from tf2_ros import Buffer, TransformException, TransformListener

            tf_buffer = Buffer()
            self.tf_listener = TransformListener(tf_buffer, node, spin_thread=False)
        output = node.create_publisher(String, STATE, 1)
        view = node.create_publisher(CompressedImage, VIEW, 1)
        workers = self.workers = ThreadPoolExecutor(max_workers=3, thread_name_prefix=self.PREFIX)
        depths, pending, rgb = OrderedDict(), OrderedDict(), OrderedDict()
        pose_unavailable = False
        stale_visible = False
        preview_history = {}
        latest_preview = None
        preview_job = None
        pose_job = None
        last_pose_stamp = 0
        pose_alignment = None
        ready_pose = None
        geometry_job = None

        def preview_objects(objects, stamp, visible_ids):
            for obj in objects:
                preview_history[obj["track_id"]] = (stamp, obj)
            active = {obj["track_id"] for obj in objects}
            preview = list(objects)
            for key, (seen, obj) in list(preview_history.items()):
                if stamp - seen > 500_000_000 or key not in visible_ids:
                    del preview_history[key]
                elif key not in active:
                    preview.append(obj)
            return preview

        def publish_result(result, header, preview):
            nonlocal latest_preview
            output.publish(String(data=json.dumps(result, allow_nan=False)))
            latest_preview = (header.stamp, result["frame_id"], preview)

        def publish_preview():
            with self.lock:
                if self.node is node:
                    advance_preview()

        def advance_preview():
            nonlocal latest_preview, preview_job
            if preview_job is not None:
                job, stamp, frame = preview_job
                if not job.done():
                    return
                preview_job = None
                try:
                    image = CompressedImage(format="jpeg", data=job.result())
                    image.header.stamp = stamp
                    image.header.frame_id = frame
                    view.publish(image)
                except (ValueError, RuntimeError, cv2.error) as error:
                    node.get_logger().warning(str(error), throttle_duration_sec=5)
            if latest_preview is not None:
                stamp, frame, preview = latest_preview
                latest_preview = None
                preview_job = (workers.submit(render_scene, preview), stamp, frame)

        def invalidate_pose(stamp, header, frame_id, visible_ids):
            nonlocal pose_unavailable, stale_visible
            tracker.last_stamp = stamp
            previous = preview_objects([], stamp, visible_ids)
            if previous or not pose_unavailable or stale_visible:
                publish_result(dict(source_stamp_ns=str(stamp), frame_id=frame_id,
                                    pose_status="unavailable", objects=[]), header, previous)
                pose_unavailable = True
            stale_visible = bool(previous)

        def publish(stamp, optical_pose=None, pose_ms=0.0, pose_source=None):
            nonlocal geometry_job
            if stamp not in depths or stamp not in pending:
                return
            data, header = depths[stamp]
            detections, source_frame, arrived = pending[stamp]
            visible_ids = {obj["track_id"] for obj in detections if type(obj.get("track_id")) is int}
            if tracker.last_stamp is not None and stamp <= tracker.last_stamp:
                depths.pop(stamp)
                pending.pop(stamp)
                return
            if visual_pose is not None and optical_pose is None:
                depths.pop(stamp)
                pending.pop(stamp)
                invalidate_pose(stamp, header, self.tf_fixed_frame, visible_ids)
                return
            if tf_buffer is not None and visual_pose is None:
                try:
                    optical_pose = lookup_pose(stamp, source_frame)
                except (TransformException, ValueError):
                    if time.monotonic() - arrived < .2:
                        return
                    depths.pop(stamp)
                    pending.pop(stamp)
                    invalidate_pose(stamp, header, self.tf_fixed_frame, visible_ids)
                    node.get_logger().warning("缺少该帧相机位姿，暂停世界轨迹", throttle_duration_sec=5)
                    return
            depths.pop(stamp)
            pending.pop(stamp)
            motion = odometry.transform(stamp) if odometry else None
            if odometry and motion is None:
                invalidate_pose(stamp, header, "g1_start_ground", visible_ids)
                node.get_logger().warning("缺少同步的 G1 里程计，跳过本帧", throttle_duration_sec=5)
                return
            if visual_pose is not None:
                job = workers.submit(fit_geometry, stamp, data, detections, motion,
                                     optical_pose, arrived, pose_ms, pose_source)
                geometry_job = (job, stamp, header, visible_ids)
                return
            try:
                result = fit_geometry(stamp, data, detections, motion, optical_pose, arrived, pose_ms)
            except (ValueError, RuntimeError, zlib.error, cv2.error) as error:
                node.get_logger().warning(str(error), throttle_duration_sec=5)
                return
            publish_geometry(result, stamp, header, visible_ids)

        def fit_geometry(stamp, data, detections, motion, optical_pose, arrived, pose_ms,
                         pose_source=None):
            started = time.monotonic()
            result = tracker.process(stamp, data, detections, motion, optical_pose)
            result["pose_status"] = "available"
            if pose_source is not None:
                result["pose_source"] = pose_source
            result["timing_ms"] = {
                "wait": round(max(0.0, 1000 * (started - arrived) - pose_ms), 1),
                "pose": round(pose_ms, 1),
                "geometry": round(1000 * (time.monotonic() - started), 1),
            }
            return result

        def publish_geometry(result, stamp, header, visible_ids):
            nonlocal pose_unavailable, stale_visible
            publish_result(result, header, preview_objects(result["objects"], stamp, visible_ids))
            pose_unavailable = False
            stale_visible = False

        def store(cache, stamp, value):
            cache[stamp] = value
            if len(cache) > 24:
                cache.popitem(last=False)
            if visual_pose is None:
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
                    raise ValueError("缺少有效的源帧时间戳或检测结果")
            except (ValueError, KeyError, TypeError):
                node.get_logger().warning("VOP 输入必须包含源帧时间戳和检测结果",
                                          throttle_duration_sec=5)
                return
            store(pending, stamp, ([obj for obj in detections if isinstance(obj, dict)],
                                   str(payload.get("source_frame_id") or ""), time.monotonic()))

        node.create_subscription(String, objects, receive_objects, qos_profile_sensor_data)
        node.create_subscription(CompressedImage, depth, receive_depth, qos_profile_sensor_data)
        if visual_pose is not None:
            def receive_rgb(message):
                stamp = message.header.stamp
                ns = stamp.sec * 10**9 + stamp.nanosec
                if ns > 0:
                    store(rgb, ns, bytes(message.data))

            node.create_subscription(CompressedImage, depth.rsplit("/", 1)[0] + "/rgb",
                                     receive_rgb, qos_profile_sensor_data)
        def lookup_pose(stamp, source_frame):
            transform = tf_buffer.lookup_transform(
                self.tf_fixed_frame, self.tf_optical_frame or source_frame,
                Time(nanoseconds=stamp)).transform
            q, t = transform.rotation, transform.translation
            offset = np.array([t.x, t.y, t.z])
            if not np.isfinite(offset).all():
                raise ValueError("TF translation is not finite")
            return self.tf_fixed_frame, quaternion_rotation(q.x, q.y, q.z, q.w), offset

        def estimate_pose(jpeg, detections, depth_payload, anchor_pose):
            started = time.monotonic()
            def project_reference_depth():
                return project_depth(depth_payload, tracker.calibration)

            pose = visual_pose.update(jpeg, detections, project_reference_depth, anchor_pose)
            return pose, (time.monotonic() - started) * 1000

        def resolve_pose(stamp, source_frame, visual):
            nonlocal pose_alignment
            if visual is None and (pose_alignment is None or
                                   stamp - pose_alignment[0] > TF_FALLBACK_NS):
                return None, None
            try:
                _, tf_rotation, tf_offset = lookup_pose(stamp, source_frame)
            except (TransformException, ValueError):
                return (visual, "visual") if visual is not None else (None, None)
            if visual is not None:
                frame, rotation, offset = visual
                alignment = rotation @ tf_rotation.T
                pose_alignment = stamp, frame, alignment, offset - alignment @ tf_offset
                return visual, "visual"
            _, frame, alignment, translation = pose_alignment
            return (frame, alignment @ tf_rotation, alignment @ tf_offset + translation), "aligned_tf"

        def process_pose():
            with self.lock:
                if self.node is node:
                    advance_pose()
                    advance_geometry()

        def advance_pose():
            nonlocal pose_job, ready_pose, last_pose_stamp
            if pose_job is not None:
                job, stamp = pose_job
                if not job.done():
                    return
                pose_job = None
                try:
                    pose, pose_ms = job.result()
                except (ValueError, RuntimeError, zlib.error, cv2.error) as error:
                    node.get_logger().warning(str(error), throttle_duration_sec=5)
                    pose, pose_ms = None, 0.0
                if stamp in pending:
                    _, source_frame, _ = pending[stamp]
                    pose, pose_source = resolve_pose(stamp, source_frame, pose)
                    ready_pose = (stamp, pose, pose_ms, pose_source)
            candidates = pending.keys() & depths.keys()
            complete = [stamp for stamp in candidates & rgb.keys() if stamp > last_pose_stamp]
            if complete:
                stamp = max(complete)
                detections, source_frame, _ = pending[stamp]
                anchor_pose = None
                if visual_pose.reference is None:
                    try:
                        anchor_pose = lookup_pose(stamp, source_frame)
                    except (TransformException, ValueError):
                        return
                last_pose_stamp = stamp
                pose_job = (workers.submit(estimate_pose, rgb.pop(stamp), detections,
                                           depths[stamp][0], anchor_pose), stamp)

        def advance_geometry():
            nonlocal geometry_job, ready_pose, last_pose_stamp
            if geometry_job is not None:
                job, stamp, header, visible_ids = geometry_job
                if not job.done():
                    return
                geometry_job = None
                try:
                    publish_geometry(job.result(), stamp, header, visible_ids)
                except (ValueError, RuntimeError, zlib.error, cv2.error) as error:
                    node.get_logger().warning(str(error), throttle_duration_sec=5)
            if ready_pose is not None:
                stamp, pose, pose_ms, pose_source = ready_pose
                ready_pose = None
                publish(stamp, pose, pose_ms, pose_source)
                for cache in (pending, depths, rgb):
                    for old in [key for key in cache if key <= stamp]:
                        cache.pop(old)
            elif pose_job is None:
                deadline = time.monotonic() - .2
                expired = [stamp for stamp in pending.keys() & depths.keys()
                           if stamp > last_pose_stamp and pending[stamp][2] <= deadline]
                if expired:
                    last_pose_stamp = max(expired)
                    _, source_frame, _ = pending[last_pose_stamp]
                    pose, pose_source = resolve_pose(last_pose_stamp, source_frame, None)
                    publish(last_pose_stamp, pose, pose_source=pose_source)

        def retry_tf():
            for stamp in sorted(pending.keys() & depths.keys()):
                publish(stamp)

        node.create_timer(.01, publish_preview)
        if visual_pose is not None:
            node.create_timer(.01, process_pose)
        elif tf_buffer is not None:
            node.create_timer(.02, retry_tf)
        if odometry:
            def receive_odometry(message):
                try:
                    odometry.add(time.time_ns(), json.loads(message.data))
                except (ValueError, TypeError, IndexError, KeyError):
                    node.get_logger().warning("G1 里程计数据无效", throttle_duration_sec=5)

            node.create_subscription(String, self.odometry_topic, receive_odometry, qos_profile_sensor_data)
            if self.waist_topic:
                def receive_waist(message):
                    try:
                        odometry.add_waist(time.time_ns(), json.loads(message.data))
                    except (ValueError, TypeError, IndexError, KeyError):
                        node.get_logger().warning("G1 腰部关节数据无效", throttle_duration_sec=5)

                node.create_subscription(String, self.waist_topic, receive_waist, qos_profile_sensor_data)
        self.executor.add_node(node)
        self.status = "running"

    def shutdown(self):
        with self.lock:
            if self.node is not None:
                dispose_node(self.executor, self.node)
                self.node = None
            if self.workers is not None:
                self.workers.shutdown(wait=True)
                self.workers = None
            self.tf_listener = None
            self.status = "idle"
