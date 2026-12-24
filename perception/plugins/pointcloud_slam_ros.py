"""Native RTAB-Map gateway for admitted PointCloud2 and existing external VO."""
import json
import hashlib
import math
import threading
import time
import logging
import struct
import zlib
from collections import deque, OrderedDict
from pathlib import Path
import shutil
from types import SimpleNamespace
import uuid
from copy import copy, deepcopy
from array import array
from concurrent.futures import Future, TimeoutError
from contextlib import nullcontext

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField, CompressedImage
from std_msgs.msg import String, UInt8MultiArray

from .pointcloud_slam_rtabmap import BackendProgress, NativeWriterExited, RtabmapProcess, paired_sensor_odom
from .pointcloud_slam_snapshot import rebuild as rebuild_snapshot
from .pointcloud_slam_preview import DEFAULT_PREVIEW_POINTS, PREVIEW_TOPIC, with_places, update_place_position
from .pointcloud_slam_stream import SlamStream
from .pointcloud_slam_odom import relative_odom_covariance
from .pointcloud_slam_transforms import rigid, pose_matrix
from .pointcloud_slam_motion import ScanMotion, MotionPending
from .pointcloud_slam_rotation import SlamRotationHint
from .spatial_input import POSE_QUEUE_DEPTH


_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                  history=HistoryPolicy.KEEP_LAST, depth=2,
                  durability=DurabilityPolicy.VOLATILE)
_POSE_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=POSE_QUEUE_DEPTH)
log = logging.getLogger(__name__)


def discover_input_bindings(input_topics, *, camera_infos=None):
    """Resolve native publisher types, allowing one second for DDS discovery."""
    if (not isinstance(input_topics, list) or len(input_topics) not in (2, 3) or
            any(not isinstance(topic, str) or not topic.strip() for topic in input_topics) or
            len(set(input_topics)) != len(input_topics)):
        raise ValueError('two required native ROS topics and at most one optional RGB topic required')
    formats = {'sensor_msgs/msg/PointCloud2': 'sensor/pointcloud2',
               'std_msgs/msg/String': 'state/odom',
               'sensor_msgs/msg/CompressedImage': 'image/jpeg'}
    infos = camera_infos if isinstance(camera_infos, dict) else {}
    node = Node('pointcloud_slam_input_discovery')
    try:
        deadline = time.monotonic() + 1.
        while True:
            bindings = {}
            compressed = []
            for topic in input_topics:
                # Core may monitor even a native cloud through a String subscriber.
                # Only publisher endpoints identify the connected producer's type.
                types = {endpoint.topic_type for endpoint in node.get_publishers_info_by_topic(topic)}
                if not types:
                    continue
                if len(types) != 1 or not types <= formats.keys():
                    raise ValueError('ambiguous or unsupported native ROS input type: ' + topic)
                msg_type = next(iter(types))
                if msg_type == 'sensor_msgs/msg/CompressedImage':
                    compressed.append(topic)
                    decl = infos.get(topic)
                    if isinstance(decl, dict) and decl.get('format') == 'image/depth-zlib':
                        bindings[topic] = 'image/depth-zlib'
                    else:
                        bindings[topic] = 'image/jpeg'
                else:
                    bindings[topic] = formats[msg_type]
            if len(bindings) == len(input_topics):
                if (len(compressed) == 2
                        and all(bindings[t] == 'image/jpeg' for t in compressed)):
                    depth_hits = [t for t in compressed if 'depth' in t.lower()]
                    if len(depth_hits) == 1:
                        bindings[depth_hits[0]] = 'image/depth-zlib'
                kinds = list(bindings.values())
                geom_count = kinds.count('sensor/pointcloud2') + kinds.count('image/depth-zlib')
                if (kinds.count('state/odom') != 1 or geom_count != 1 or
                        kinds.count('image/jpeg') != len(input_topics) - 2):
                    raise ValueError('native ROS inputs require one String pose and one PointCloud2 or depth-zlib input')
                return bindings
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                missing = ', '.join(topic for topic in input_topics if topic not in bindings)
                raise ValueError('native ROS input discovery timed out: ' + missing)
            time.sleep(min(.05, remaining))
    finally:
        node.destroy_node()


from .pointcloud_normalization import DynamicPointFilter, decode_cloud, normalize_cloud, repack_xyz_cloud


_MAP_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST, depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
_RGB_WAIT_MS = 20
_RGB_RESERVATION_SKEW_NS = 20_000_000
# Sub-millisecond hardware-synced RGB-D pair (e.g. RealSense ~20 us skew).
_RGB_HARDWARE_SYNC_SKEW_NS = 1_000_000
# A measured observation can become a durable visual anchor. Keep its own
# projection up to one 2 Hz scan period (500 ms) for Jetson GIL contention.
_MEASURED_RGB_WAIT_MS = 500
_FIRST_MAP_RGB_WAIT_MS = 400
# Allow one default RTAB-Map detection period for native startup and a usable root.
_MAP_ROOT_WINDOW_S = 1.
# Keep on-demand scan motion active briefly after an async RGB fallback.
_MOTION_FALLBACK_WINDOW_S = 5.
# Stationary admission gating defaults (strictly tighter than RTAB-Map's 0.10 m / 0.10 rad
# LinearUpdate/AngularUpdate so resumed motion forwards immediately, while periodic latest-frame
# refreshes stay well below VisualRecovery's 5.5 s witnessed gap and DynamicPointFilter's 3.0 s window).
_DEFAULT_STATIONARY_LINEAR_M = 0.08
_DEFAULT_STATIONARY_ANGULAR_RAD = 0.08
_DEFAULT_STATIONARY_REFRESH_S = 2.5
_STATIONARY_NODE_PROGRESS_LINEAR_M = 0.02
_STATIONARY_NODE_PROGRESS_ANGULAR_RAD = 0.02
_NATIVE_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST, depth=2, durability=DurabilityPolicy.VOLATILE)


def _pose_delta(pose_a, pose_b):
    """Return (translation_m, rotation_rad) between two 4x4 rigid transforms."""
    trans = float(np.linalg.norm(pose_b[:3, 3] - pose_a[:3, 3]))
    trace = float(np.trace(pose_a[:3, :3].T @ pose_b[:3, :3]))
    angle = math.acos(max(-1.0, min(1.0, 0.5 * (trace - 1.0))))
    return trans, angle


def _native_pose(pose):
    return pose_matrix(SimpleNamespace(
        position=(pose.position.x, pose.position.y, pose.position.z),
        quaternion=(pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)))


def _quaternion(matrix):
    """Convert an already validated rotation to an xyzw unit quaternion."""
    r = matrix[:3, :3]
    trace = np.trace(r)
    if trace > 0:
        scale = 2 * math.sqrt(trace + 1.)
        return ((r[2, 1]-r[1, 2])/scale, (r[0, 2]-r[2, 0])/scale,
                (r[1, 0]-r[0, 1])/scale, scale/4)
    i = int(np.argmax(np.diag(r)))
    j, k = (i+1) % 3, (i+2) % 3
    scale = 2 * math.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
    values = [0., 0., 0., (r[k, j]-r[j, k])/scale]
    values[i], values[j], values[k] = scale/4, (r[j, i]+r[i, j])/scale, (r[k, i]+r[i, k])/scale
    return values


def _uint8_array(values):
    """Pack a NumPy array into array('B') without an intermediate bytes copy."""
    buf = np.ascontiguousarray(values)
    out = array('B')
    out.frombytes(memoryview(buf).cast('B'))
    return out


class _StorageLimit(RuntimeError):
    pass


class RtabmapNode(Node):
    """A short-lock input gate, native process worker and bounded map display.

    Each mapping session has a private ROS graph and native database.
    Process startup, shutdown, disk checks and map conversion never hold the
    capture lock. freeze_capture therefore remains a quick publication barrier.
    """
    def __init__(self, odom_topic, cloud_topic, settings, *, session_dir,
                 input_contract=None, capture_stop=None, input_registry=None, input_declarations=None,
                 restored_map=None, cloud_format='sensor/pointcloud2'):
        self._restored_map = deepcopy(restored_map)
        self._input_registry, self._input_leases = input_registry, []
        self._odom_topic = odom_topic
        self._cloud_format = cloud_format
        self._cloud_camera = deepcopy((input_declarations or {}).get(cloud_topic) or {})
        from nav_msgs.msg import Odometry
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage
        from rtabmap_msgs.msg import Info, MapGraph, SensorData
        self._Odometry, self._TransformStamped, self._TFMessage = Odometry, TransformStamped, TFMessage
        self._Info, self._MapGraph, self._SensorData = Info, MapGraph, SensorData
        self._settings = deepcopy(settings)
        self._settings.update((input_contract or {}).get('settings', {}))
        rotation_profile = self._settings.get('imu_rotation_hint')
        self._rotation_hint = SlamRotationHint(rotation_profile) if rotation_profile is not None else None
        self._rgb = None
        self._rgb_mode, self._rgb_reason = 'pointcloud', None
        self._rgb_subscription_error = None
        self._rgb_task = None
        self._root_deadline = None
        self._root_wait_done = threading.Event()
        self._rgb_preparation_ms = deque(maxlen=64)
        self._rgb_timeouts = self._rgb_published = 0
        self._rgb_timeout_streak = 0
        self._retired_subscriptions = []
        # The built-in RGB-D odometer can restart in a new coordinate frame.
        # Scan geometry must verify the new origin even without an RGB wire.
        rgb_connected = self._settings.get('rgb_input') is not None
        generic_visual = odom_topic.startswith('/rgbd_odometry/') and odom_topic.endswith('/state/odom')
        self._scan_origin_recovery = not rgb_connected and generic_visual
        self._settings['rgbd_image_recovery'] = rgb_connected and generic_visual
        # A remapped stream may start with a legacy pose and declare its chassis
        # origin later. Keep one native subscription and database across that change.
        self._settings['chassis_origin_recovery'] = True
        self._settings['scan_origin_recovery'] = not rgb_connected
        self._raw_scan_input = not rgb_connected and not self._scan_origin_recovery
        if rgb_connected:
            from .pointcloud_slam_rgb import RgbLoopInput
            self._rgb = RgbLoopInput(self._settings['rgb_input'], self._settings,
                                     max_pending=self._settings.get('max_pending', 10),
                                     on_decoded=self._reserve_decoded_rgb)
        for key, default in dict(voxel_size_m=.08, max_working_nodes=3000, max_update_ms=3000,
                max_disk_bytes=2*1024**3, reserve_bytes=1024**3,
                preview_interval_s=1., preview_max_points=DEFAULT_PREVIEW_POINTS).items():
            self._settings.setdefault(key, default)
        for key in ('max_working_nodes', 'max_disk_bytes', 'preview_max_points'):
            if type(self._settings[key]) is not int or self._settings[key] <= 0:
                raise ValueError(key + ' must be a positive integer')
        if type(self._settings['reserve_bytes']) is not int or self._settings['reserve_bytes'] < 0:
            raise ValueError('reserve_bytes must be a nonnegative integer')
        for key in ('voxel_size_m', 'max_update_ms', 'preview_interval_s'):
            value = self._settings[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(key + ' must be positive and finite')
        if self._settings['preview_max_points'] > 80000:
            raise ValueError('preview_max_points must not exceed 80000')
        self._lock, self._result_lock, self._close_lock = threading.RLock(), threading.RLock(), threading.Lock()
        self._capture_stop = threading.Event()
        self._project_stop = capture_stop if capture_stop is not None else threading.Event()
        self._worker_stop, self._status_stop, self._wake = threading.Event(), threading.Event(), threading.Event()
        self._queue = deque()
        self._dynamic_filter = DynamicPointFilter()
        self._motion_waiting = deque()
        self._motion_mounts = OrderedDict()
        self._motion_generation = 0
        self._admission_seq = self._published_seq = self._pose_loss_seq = 0
        self._motion = None
        self._motion_fallback_until = None
        self._recent_clouds = deque(maxlen=2)
        self._cloud_ingress = OrderedDict()
        self._rgb_reservations = OrderedDict()
        self._map_decision = None
        self._covariance_source = None
        self._segments, self._active = [], None
        self._worker = self._status_worker = None
        self._started = self._closed = False
        self._start_done = threading.Event()
        self._start_done.set()
        self._runtime_error = ''
        self._stop_reason = ''
        self._forwarded = self._dropped = 0
        self._stationary_skipped = self._stationary_refreshes = 0
        native_params = self._settings.get('native_parameters') or {}
        node_linear = float(native_params.get('RGBD/LinearUpdate', 0.1))
        node_angular = float(native_params.get('RGBD/AngularUpdate', 0.1))
        stat_linear = self._settings.get('stationary_linear_m', _DEFAULT_STATIONARY_LINEAR_M)
        stat_angular = self._settings.get('stationary_angular_rad', _DEFAULT_STATIONARY_ANGULAR_RAD)
        stat_refresh = self._settings.get('stationary_refresh_interval_s', _DEFAULT_STATIONARY_REFRESH_S)
        for key, value in (('stationary_linear_m', stat_linear), ('stationary_angular_rad', stat_angular)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(key + ' must be a nonnegative finite number')
        if isinstance(stat_refresh, bool) or not isinstance(stat_refresh, (int, float)) or not math.isfinite(stat_refresh) or stat_refresh <= 0:
            raise ValueError('stationary_refresh_interval_s must be positive and finite')
        self._node_linear_update_m = node_linear
        self._node_angular_update_rad = node_angular
        self._stationary_gating_enabled = (
            node_linear > 0.0 and node_angular > 0.0
            and float(stat_linear) > 0.0 and float(stat_angular) > 0.0
        )
        self._stationary_linear_m = min(float(stat_linear), node_linear) if self._stationary_gating_enabled else 0.0
        self._stationary_angular_rad = min(float(stat_angular), node_angular) if self._stationary_gating_enabled else 0.0
        self._stationary_refresh_s = float(stat_refresh)
        self._backend_pacing_timeout_s = min(2.0, max(0.5, self._settings['max_update_ms'] / 1000.))
        self._paced_drops = self._pacing_timeouts = 0
        self._native_rejections = {'graph': 0, 'cloud': 0}
        self._native_rejection_streaks = {'graph': 0, 'cloud': 0}
        self._disk_bytes = 0
        self._session_dir = Path(session_dir).resolve()
        self._namespace = '/pointcloud_slam/session_' + uuid.uuid4().hex
        self._map_topic = PREVIEW_TOPIC
        self._receipt_clock = time.monotonic
        super().__init__('pointcloud_slam_gateway')
        if self._rgb is not None and self._rgb.camera is not None:
            self._motion = ScanMotion(self,self._namespace+'/motion',self._settings,
                                      self._session_dir/'motion',self._wake)
        self._measurement_clock_ns = lambda: getattr(self.get_clock().now(), 'nanoseconds', None)
        pose_capture_mount = self._settings.get('pose_capture_mount', False) or (
            input_contract is not None and not self._settings.get('manual_extrinsic') and
            not any(entry.get('extrinsic') for entry in input_contract.get('inputs', {}).values()))
        cloud_camera = (input_declarations or {}).get(cloud_topic)
        baseline = self._settings.get('color_from_depth')
        if isinstance(cloud_camera, dict):
            from .camera_geometry import camera_parameter
            baseline = camera_parameter(cloud_camera, 'color_from_depth', baseline)
        keys = ('cloud_frame', 'child_frame', 'clock_id', 'child_from_cloud', 'max_gap_ms',
                'max_age_s', 'max_pending', 'max_cloud_points', 'max_measurement_age_ms', 'max_future_skew_ms')
        try:
            self.stream = SlamStream(**{key: self._settings[key] for key in keys},
                extrinsic_mode=self._settings.get('extrinsic_mode', 'static'),
                input_contract=input_contract, on_frame=self._queue_frame,
                on_observation=self._observe_motion if self._motion is not None else None,
                on_unlocalized_frame=None if self._raw_scan_input else self._queue_frame,
                on_pose_loss=self._retire_pose_work, scan_origin_recovery=self._scan_origin_recovery,
                pose_capture_mount=pose_capture_mount, color_from_depth=baseline)
            self.stream.ingress_clock_id = input_registry.clock_id if input_registry else None
            if self._rotation_hint is not None:
                self.create_subscription(String, self._rotation_hint.topic, self._gyro, _POSE_QOS)
            self._capture_clouds = None
            if self._settings.get('capture_mount'):
                if input_contract:
                    raise ValueError('capture mount cannot replace an explicit SLAM input contract')
                from .pointcloud_slam_capture_mount import CaptureClouds
                self._capture_clouds = CaptureClouds(
                    self._settings['capture_mount'],
                    max_pending=self.stream.max_pending,
                    max_dynamic_skew_ms=self._settings.get('max_dynamic_mount_skew_ms'))
                self.create_subscription(String, self._settings['capture_mount']['declaration']['topic'],
                                         self._capture_mount, _QOS)
            self._map_pub = self.create_publisher(UInt8MultiArray, self._map_topic, _QOS)
            cloud_kind = CompressedImage if self._cloud_format == 'image/depth-zlib' else PointCloud2
            cloud_cb = self._depth_cloud if self._cloud_format == 'image/depth-zlib' else self._cloud
            for topic, kind, callback in ((odom_topic, String, self._odom),
                                          (cloud_topic, cloud_kind, cloud_cb)):
                if input_registry is None:
                    self.create_subscription(kind, topic, callback, _POSE_QOS if topic == odom_topic else _QOS)
                else:
                    declaration = (input_contract or {}).get("inputs", {}).get(topic) or (input_declarations or {}).get(topic, {})
                    if topic == odom_topic:
                        declaration = dict(declaration, format='state/odom')
                    elif not declaration and self._settings.get('time_basis','source_capture')=='source_capture':
                        # Existing configured v1 path already requires capture
                        # headers in this clock. New receipt paths declare v2.
                        declaration={'vendor':{'clock_id':self.stream.clock_id,'timestamp_semantics':'source_capture_mapped'}}
                    self._input_leases.append(input_registry.acquire(topic, kind, declaration, callback))
            if input_contract and input_contract.get('frame_metadata_topic'):
                self.create_subscription(String, input_contract['frame_metadata_topic'], self._cloud_metadata, _QOS)
            if self._rgb is not None and self._rgb.camera is not None:
                topic = self._settings['rgb_input']['topic']
                try:
                    if input_registry is None:
                        self.create_subscription(CompressedImage, topic, self._rgb_image, _QOS)
                    else:
                        self._input_leases.append(input_registry.acquire(
                            topic, CompressedImage, self._rgb.camera, self._rgb_image))
                except Exception as error:
                    self._rgb_subscription_error = 'RGB subscription unavailable: ' + str(error)
        except Exception:
            for lease in self._input_leases:
                lease.close()
            self.destroy_node()
            raise

    def _rgb_image(self, msg, context=None):
        if not self._stopped():
            self._rgb.image(msg, context, now_ns=self._measurement_clock_ns())

    def _reserve_decoded_rgb(self, stamp):
        with self._lock:
            if self._stopped():
                return
            cloud_stamp = next(
                (key[0] for key in self._cloud_ingress if abs(key[0] - stamp) <= _RGB_HARDWARE_SYNC_SKEW_NS),
                None,
            )
            if cloud_stamp is None:
                cloud_stamp = next(
                    (item[0] for item in self._queue if abs(item[0] - stamp) <= _RGB_HARDWARE_SYNC_SKEW_NS),
                    None,
                )
            if cloud_stamp is None:
                return
            rgb = self._rgb.take(cloud_stamp, self._measurement_clock_ns(), max_skew_ns=_RGB_HARDWARE_SYNC_SKEW_NS)
            if rgb is not None:
                self._rgb_reservations[cloud_stamp] = rgb
                while len(self._rgb_reservations) > self.stream.max_pending*3:
                    self._rgb_reservations.popitem(last=False)

    def _stopped(self):
        return self._capture_stop.is_set() or self._project_stop.is_set()

    def _should_feed_motion(self, now=None):
        if self.stream._odom_state != 'tracking' or not self.stream._poses:
            return True
        if self._motion_fallback_until is not None:
            current = self._receipt_clock() if now is None else now
            if current < self._motion_fallback_until:
                return True
            self._motion_fallback_until = None
        return False

    def _submit_motion_cloud(self, stamp, cloud, matrix):
        if not self._stopped() and self._motion is not None:
            _, _, points = decode_cloud(cloud, max_points=self.stream.max_cloud_points)
            self._motion.submit(stamp, points, matrix)

    def _flush_motion_buffer(self, *, exclude_stamp=None):
        if self._stopped() or self._motion is None or not self._recent_clouds:
            return
        now = self._receipt_clock()
        max_span_s = max(1.5, self.stream.max_age_s)
        buffered = list(self._recent_clouds)
        self._recent_clouds.clear()
        for buf_stamp, buf_cloud, buf_matrix, buf_received in buffered:
            if exclude_stamp is not None and buf_stamp == exclude_stamp:
                continue
            if now - buf_received > max_span_s:
                continue
            self._submit_motion_cloud(buf_stamp, buf_cloud, buf_matrix)

    def _request_scan_motion(self):
        with self._lock:
            if self._stopped() or self._motion is None:
                return
            now = self._receipt_clock()
            self._motion_fallback_until = now + _MOTION_FALLBACK_WINDOW_S
            buffered = list(self._recent_clouds)
            self._recent_clouds.clear()
            max_span_s = max(1.5, self.stream.max_age_s)
        for buf_stamp, buf_cloud, buf_matrix, buf_received in buffered:
            if now - buf_received > max_span_s:
                continue
            self._submit_motion_cloud(buf_stamp, buf_cloud, buf_matrix)

    def _observe_motion(self, stamp, cloud, matrix):
        if self._stopped() or self._motion is None:
            return
        if not self._should_feed_motion():
            self._recent_clouds.append((stamp, cloud, matrix.copy(), self._receipt_clock()))
            return
        self._flush_motion_buffer(exclude_stamp=stamp)
        self._submit_motion_cloud(stamp, cloud, matrix)

    def _measurement_now(self):
        return self._measurement_clock_ns() if self.stream.max_measurement_age_ms is not None else None

    def _odom(self, msg, context=None):
        try:
            from .spatial_contract import normalize_pose_time
            sample = normalize_pose_time(json.loads(msg.data), context)
        except (TypeError, ValueError):
            sample = None
        derived = (context if context is not None and self._input_registry is not None and
                   self._input_registry.is_derived(self._odom_topic, msg, context) else None)
        with self._lock:
            if not self._stopped():
                try:
                    if self._capture_clouds is not None:
                        self._capture_clouds.validate_pose(sample, self.stream)
                    self.stream.odom(sample, now=self._receipt_clock(), measurement_now_ns=self._measurement_now(),
                        received=context.ingress_monotonic_ns/1e9 if context is not None and
                        context.ingress_clock_id==self.stream.ingress_clock_id else None, context=derived)
                except ValueError as error:
                    self.stream.last_error = str(error)
        self._wake.set()

    def _retire_pose_work(self):
        # Retire work that depended on the old pose without cancelling recovery scans.
        self._pose_loss_seq = self._admission_seq
        if self._motion is not None and self.stream._odom_state != 'tracking':
            self._flush_motion_buffer()

    def _gyro(self, msg):
        try:
            packet = json.loads(msg.data)
        except (TypeError, ValueError):
            packet = None
        with self._lock:
            if not self._stopped():
                self._rotation_hint.observe(packet)

    def _capture_mount(self, msg):
        try:
            packet = json.loads(msg.data)
            with self._lock:
                if not self._stopped():
                    if self._rgb is not None:
                        self._rgb.mount(packet, self._measurement_clock_ns())
                    self._capture_clouds.mount(packet, self.stream, now=self._receipt_clock(),
                                               measurement_now_ns=self._measurement_clock_ns())
        except (TypeError, ValueError) as error:
            with self._lock:
                self.stream.last_error = str(error)
                self._queue.clear()
        self._wake.set()

    def _cloud_metadata(self, msg):
        try:
            packet = json.loads(msg.data)
            with self._lock:
                if not self._stopped():
                    self.stream.cloud_metadata(packet, now=self._receipt_clock(), measurement_now_ns=self._measurement_now())
        except (TypeError, ValueError) as error:
            with self._lock:
                self.stream.last_error = str(error)
        self._wake.set()

    def _depth_cloud(self, msg, context=None):
        if self._stopped():
            return
        try:
            from .pointcloud_normalization import decode_depth_to_cloud
            _, _, _, cloud_msg, measured_depth = decode_depth_to_cloud(
                msg, self._cloud_camera,
                max_depth_m=float(self._settings.get('max_mapping_range_m', 5.5)),
            )
            self._cloud(cloud_msg, context=context, measured_depth=measured_depth)
        except ValueError as error:
            with self._lock:
                self.stream.last_error = str(error)
            self._wake.set()

    def _cloud(self, msg, context=None, *, measured_depth=None):
        if self._stopped():
            return
        try:
            if context is not None:
                from .pointcloud_slam_capture_mount import validate_cloud_clock
                stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
                validate_cloud_clock(context, self.stream.clock_id, stamp, self._settings.get('capture_mount'))
                if context.time_basis=='receipt_estimated':
                    msg = copy(msg)
                    msg.header = deepcopy(msg.header)
                    msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(context.observation_stamp_ns,10**9)
            stamp, frame, _ = decode_cloud(msg, max_points=self.stream.max_cloud_points)
            received = (context.ingress_monotonic_ns/1e9 if context is not None and
                        context.ingress_clock_id == self.stream.ingress_clock_id else self._receipt_clock())
            payload_digest = hashlib.sha256(msg.data).hexdigest()
            digest = payload_digest if self.stream.input_contract else None
            with self._lock:
                if not self._stopped():
                    key = (stamp, frame, payload_digest)
                    # Keep measured depth with its cloud across the bounded pose wait.
                    depth = (
                        measured_depth if measured_depth is not None
                        else (self._input_registry.derived_depth(context)
                              if self._rgb is not None and context is not None and self._input_registry is not None
                              else None)
                    )
                    self._cloud_ingress[key] = (received, context, depth, payload_digest)
                    while len(self._cloud_ingress) > self.stream.max_pending*3:self._cloud_ingress.popitem(last=False)
                    if self._rgb is not None:
                        searching = self._searching_rgbd()
                        rgb = self._rgb.take(stamp, self._measurement_clock_ns(),
                            max_skew_ns=_RGB_RESERVATION_SKEW_NS if searching else _RGB_HARDWARE_SYNC_SKEW_NS)
                        if rgb is not None:
                            # Own this image with its waiting cloud, independently
                            # of the decoder's rolling cache and runtime backlog.
                            self._rgb_reservations[stamp] = rgb
                        while len(self._rgb_reservations) > self.stream.max_pending*3:
                            self._rgb_reservations.popitem(last=False)
                    if self._capture_clouds is not None:
                        self._capture_clouds.cloud(stamp, frame, msg, msg.width*msg.height, self.stream,
                            now=self._receipt_clock(), measurement_now_ns=self._measurement_clock_ns(), received=received)
                    else:
                        self.stream.cloud(stamp, frame, msg, point_count=msg.width*msg.height,
                            now=self._receipt_clock(), measurement_now_ns=self._measurement_now(), data_sha256=digest, received=received)
        except ValueError as error:
            with self._lock:
                self.stream.last_error = str(error)
        self._wake.set()

    def _searching_rgbd(self):
        return (self._settings['rgbd_image_recovery'] and self._active is not None and
                self._active['native_recovery']['state'] == 'searching')

    def _queue_frame(self, stamp, cloud, pose, matrix, context):
        key = (stamp,cloud.header.frame_id,hashlib.sha256(cloud.data).hexdigest())
        ingress = self._cloud_ingress.pop(key, None)
        if ingress is None:
            raise ValueError('cloud original ingress context expired')
        received, observation, depth, payload_digest = ingress
        predicted = pose is not None and pose.prediction_anchor_ns is not None
        if pose is not None and pose.chassis_origin is not None:
            self._settings['rgbd_image_recovery'] = False
            self.stream.on_unlocalized_frame = self._queue_frame
        if pose is not None and pose.external_origin is not None:
            self.stream.on_unlocalized_frame = self._queue_frame
        if predicted and (self.stream.on_unlocalized_frame is None or self._active is None):
            self._rgb_reservations.pop(stamp, None)
            self._dropped += 1
            return
        self._map_decision = dict(action='accept' if pose is not None else 'localize',
            reason='numeric cloud and pose' if pose is not None else 'external pose absent; native registration required')
        if predicted:
            self._map_decision = dict(action='register', reason='inertial guess requires native scan registration')
        measured_frame = pose is not None and not predicted
        if len(self._queue) >= self.stream.max_pending:
            evict_index = next(
                (i for i, queued in enumerate(self._queue)
                 if queued[2] is None or queued[2].prediction_anchor_ns is not None),
                None,
            )
            if evict_index is not None:
                evicted = self._queue[evict_index]
                del self._queue[evict_index]
                self._rgb_reservations.pop(evicted[0], None)
                self._motion_mounts.pop(evicted[0], None)
                self._dropped += 1
            elif measured_frame:
                evicted = self._queue.popleft()
                self._rgb_reservations.pop(evicted[0], None)
                self._motion_mounts.pop(evicted[0], None)
                self._dropped += 1
            else:
                # Retain already-paired measured anchor frames rather than
                # evicting them for unlocalized/predicted recovery scans.
                self._rgb_reservations.pop(stamp, None)
                self._dropped += 1
                return
        self._admission_seq += 1
        # Fix both deadlines at admission so retries cannot extend the wait.
        now = time.monotonic()
        rgb_deadline = now + (2 if pose is not None else 1) * _MEASURED_RGB_WAIT_MS / 1000.
        motion_deadline = now + self.stream.max_age_s - (self._receipt_clock() - received)
        self._queue.append((stamp, cloud, pose, matrix, received, self._admission_seq, observation,
                            (rgb_deadline, motion_deadline), depth,
                            bool(context and context.get('pose_capture_mount')), payload_digest))
        self._coalesce_queue_locked()
        if pose is not None:
            # A usable newer observation supersedes optional unlocalized work;
            # never replay a delayed frame into an already advanced native map.
            self._dropped += len(self._motion_waiting)
            self._motion_generation += 1
            for pending in self._motion_waiting:
                self._rgb_reservations.pop(pending[0],None)
                self._motion_mounts.pop(pending[0],None)
            self._motion_waiting.clear()
            self._motion_mounts.clear()
        if measured_frame and self._motion is not None and not self._should_feed_motion():
            pause = getattr(self._motion, 'pause', None)
            if pause is not None:
                pause()
        self._wake.set()

    def start(self):
        with self._lock:
            if self._started or self._closed or self._stopped():
                return
            self._started = True
            self._start_done.clear()
        try:
            self._session_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                if self._stopped():
                    return
                self._worker = threading.Thread(target=self._run, name='rtabmap_mapping', daemon=True)
                self._status_worker = threading.Thread(target=self._status_loop, name='rtabmap_status', daemon=True)
                if self._rgb is not None:
                    self._rgb.start()
                self._worker.start()
                self._status_worker.start()
        finally:
            self._start_done.set()

    def freeze_capture(self):
        self._capture_stop.set()
        self._root_wait_done.set()
        with self._lock:
            if self._rgb_task is not None:
                # Wake the mapping worker. An in-progress projection may finish
                # off-lock but its result cannot be consumed after capture stops.
                self._rgb_task[1].cancel()
            self._queue.clear()
            self._motion_waiting.clear()
            self._motion_mounts.clear()
            self._recent_clouds.clear()
            self._motion_fallback_until = None
            self._rgb_reservations.clear()
            self._cloud_ingress.clear()
            self.stream._pending.clear()
            self.stream._unmatched_clouds.clear()
            if self._capture_clouds is not None:
                self._capture_clouds.pending.clear()
        self._wake.set()

    def _check_budget(self):
        used = 0
        for path in self._session_dir.rglob('*'):
            try:
                if path.is_file():
                    used += path.stat().st_size
            except FileNotFoundError:
                pass  # SQLite may remove its journal between discovery and stat.
        self._disk_bytes = used
        if used > self._settings['max_disk_bytes']:
            raise _StorageLimit('RTAB-Map session disk budget reached; native data retained')
        if shutil.disk_usage(self._session_dir).free < self._settings['reserve_bytes']:
            raise _StorageLimit('RTAB-Map reserved free disk space reached; native data retained')

    def _activate(self, pose):
        self._check_budget()
        if self._active is not None:
            with self._result_lock:
                self._active['closing'] = True
            self._active['process'].close()
            self._active['finalized'] = True
            # Keep subscriptions alive until dispose_node removes the node from
            # the executor; segment['closing']=True already gates callbacks and
            # avoids rclpy InvalidHandle races during executor.spin().
            self._retired_subscriptions.extend(self._active['subscriptions'])
            self._active['subscriptions'] = []
        if self._stopped():
            return None
        index = len(self._segments)
        namespace = self._namespace + '/segment_' + str(index)
        restored = self._restored_map if index == 0 else None
        database = (Path(restored['database']) if restored else
                    self._session_dir / ('segment_' + str(index)) / 'rtabmap.db')
        process = RtabmapProcess(database, namespace, self._settings,
                                **({'restored': True} if restored else {}))
        executable = process.validate_runtime()
        height_support = bool(executable and (Path(executable).parents[2] /
                              'share/rtabmap_slam/motus_temporal_ground_height_v1').is_file())
        segment = dict(segment_id=restored['segment_id'] if restored else pose.segment_id or 'segment_'+str(index),
            frame_id=restored['frame_id'] if restored else '', source_frame_id=pose.frame_id if pose else '',
            pose_reference=getattr(pose, 'pose_reference', None),
            process=process, gravity_height=height_support, snapshot=restored.get('snapshot') if restored else None,
            places=deepcopy(restored.get('places', [])) if restored else [],
            submitted_poses=OrderedDict(), submitted_sensor_poses=OrderedDict(),
            last_published_pose=None, last_forwarded_sensor_pose=None,
            last_forwarded_stamp_ns=None, last_forwarded_receipt=None,
            last_forwarded_had_rgb=False, last_node_sensor_pose=None,
            place_anchor=None, graph=None, cloud=None, finalized=False, closing=False,
            native_loop_closures=0, native_proximity_detections=0, native_updates=0,
            native_recovery={'state': 'unavailable'},
            last_info=None, subscriptions=[], last_preview=0., preview_key=None,
            preview_pending=False, forwarded=0,
            in_flight_stamp=None, in_flight_since=None, in_flight_receipt=None,
            in_flight_timed_out=False,
            progress=BackendProgress(timeout_s=max(10.,4*self._settings['max_update_ms']/1000)))
        with self._result_lock:
            self._segments.append(segment)
            self._active = segment
        segment['odom_pub'] = (None if paired_sensor_odom(self._settings) else
                               self.create_publisher(self._Odometry, namespace + '/odom', _NATIVE_QOS))
        segment['cloud_pub'] = self.create_publisher(
            self._SensorData, namespace + '/sensor_data', _NATIVE_QOS)
        segment['tf_pub'] = self.create_publisher(self._TFMessage,
            namespace + ('/tf' if self.stream.extrinsic_mode == 'dynamic' else '/tf_static'),
            _NATIVE_QOS if self.stream.extrinsic_mode == 'dynamic' else _MAP_QOS)
        segment['odom_tf_pub'] = (segment['tf_pub'] if self.stream.extrinsic_mode == 'dynamic' else
            self.create_publisher(self._TFMessage, namespace + '/tf', _NATIVE_QOS))
        for message, suffix, callback, qos in [
                (PointCloud2, '/cloud_map', self._native_cloud, _MAP_QOS),
                (self._MapGraph, '/mapGraph', self._native_graph, _MAP_QOS),
                (self._Info, '/info', self._native_info, _NATIVE_QOS)]:
            segment['subscriptions'].append(self.create_subscription(message, namespace + suffix,
                lambda msg, target=segment, handler=callback: handler(msg, target), qos))
        process.start()
        # Native initialization can exceed ten seconds during model warmup.
        # Bound process discovery independently of input measurement timestamps.
        deadline = time.monotonic() + 30.
        while not self._stopped():
            if process.poll() is not None:
                raise RuntimeError('RTAB-Map exited during startup (exit ' + str(process.poll()) + ')')
            if (segment['cloud_pub'].get_subscription_count() and
                    (segment['odom_pub'] is None or segment['odom_pub'].get_subscription_count())):
                return segment
            if time.monotonic() >= deadline:
                raise RuntimeError('RTAB-Map input discovery timed out')
            self._capture_stop.wait(.05)
        return segment

    def _is_retained_anchor(self, pose):
        """Keep an already-paired measured anchor from the active or just-suspended run."""
        if pose is None or pose.prediction_anchor_ns is not None or pose.external_continuity is None:
            return False
        active = self._active
        if active is None or active['forwarded'] <= 0:
            return False
        suspended = self.stream._suspended_run
        return (self.stream.continuity_token == pose.external_continuity or
                (suspended is not None and suspended[1].external_continuity == pose.external_continuity))

    def _backend_pacing_active(self):
        active = self._active
        if active is None:
            return False
        with self._result_lock:
            return active['progress'].activity_stamp > 0

    def _backend_pacing_remaining(self, segment):
        """Return seconds to wait before forwarding another frame, or 0.0 if ready."""
        if segment is None:
            return 0.0
        with self._result_lock:
            # Pace only after RTAB-Map has emitted stamped /info or /mapGraph
            # activity, so startup and mock/stub backends without /info never stall.
            if segment['progress'].activity_stamp <= 0:
                return 0.0
            in_flight = segment.get('in_flight_stamp')
            if in_flight is None or segment['progress'].activity_stamp >= in_flight:
                segment['in_flight_stamp'] = None
                segment['in_flight_since'] = None
                segment['in_flight_receipt'] = None
                segment['in_flight_timed_out'] = False
                return 0.0
            since_mono = segment.get('in_flight_since')
            since_receipt = segment.get('in_flight_receipt')
        timeout_s = self._backend_pacing_timeout_s
        elapsed_mono = (time.monotonic() - since_mono) if since_mono is not None else timeout_s
        elapsed_receipt = (self._receipt_clock() - since_receipt) if since_receipt is not None else 0.0
        remaining = timeout_s - max(elapsed_mono, elapsed_receipt)
        if remaining <= 0.0:
            with self._result_lock:
                if segment.get('in_flight_stamp') == in_flight and not segment.get('in_flight_timed_out'):
                    segment['in_flight_timed_out'] = True
                    self._pacing_timeouts += 1
            return 0.0
        return remaining

    def _coalesce_queue_locked(self):
        """When backend pacing is active, retain only the freshest frame per class."""
        if len(self._queue) <= 1 or not self._backend_pacing_active():
            return
        rgb_owner = self._rgb_task[2] if self._rgb_task is not None else None
        last_measured = None
        for i, queued in enumerate(self._queue):
            pose = queued[2]
            if pose is not None and pose.prediction_anchor_ns is None:
                last_measured = i
        last_recovery = None
        start = 0 if last_measured is None else last_measured + 1
        for i in range(start, len(self._queue)):
            pose = self._queue[i][2]
            if pose is None or pose.prediction_anchor_ns is not None:
                last_recovery = i
        keep = {idx for idx in (last_measured, last_recovery) if idx is not None}
        retained = deque()
        for i, queued in enumerate(self._queue):
            if i in keep or (rgb_owner is not None and queued[1] is rgb_owner):
                retained.append(queued)
            else:
                self._rgb_reservations.pop(queued[0], None)
                self._motion_mounts.pop(queued[0], None)
                self._dropped += 1
                self._paced_drops += 1
        self._queue = retained

    def _retire_overtaken(self, item):
        if len(item) < 6:
            return False
        sequence = item[5]
        pose = item[2]
        if sequence >= self._published_seq and (
                pose is None or sequence > self._pose_loss_seq or self._is_retained_anchor(pose)):
            return False
        self._rgb_reservations.pop(item[0],None)
        self._motion_mounts.pop(item[0],None)
        self._dropped += 1
        return True

    def _stationary_gate_decision(self, segment, stamp, pose, matrix, received):
        """Decide whether a measured frame should forward, refresh, or be skipped while stationary."""
        if not self._stationary_gating_enabled:
            return 'forward'
        if segment is None or pose is None or pose.prediction_anchor_ns is not None or matrix is None:
            return 'forward'
        if self._root_deadline and not self._root_wait_done.is_set():
            return 'forward'
        with self._result_lock:
            connected = segment['progress'].connected_nodes
            activity = segment['progress'].activity_stamp
            recovery_state = segment['native_recovery'].get('state', 'unavailable')
            last_node_pose = segment.get('last_node_sensor_pose')
        # Gate only after RTAB-Map has an established connected map and is not in recovery.
        if activity <= 0 or connected is None or connected < 1:
            return 'forward'
        if self._rgb is not None or self._settings.get('scan_origin_recovery') or self._restored_map is not None:
            if recovery_state != 'external':
                return 'forward'
        elif recovery_state not in ('external', 'unavailable'):
            return 'forward'
        with self._lock:
            prev_pose = segment.get('last_published_pose')
            prev_sensor = segment.get('last_forwarded_sensor_pose')
            prev_stamp = segment.get('last_forwarded_stamp_ns')
            prev_receipt = segment.get('last_forwarded_receipt')
            had_rgb = segment.get('last_forwarded_had_rgb', False)
        if prev_pose is None or prev_sensor is None or prev_stamp is None:
            return 'forward'
        # Never block a stationary visual anchor when RGB frames are actively arriving.
        if (self._rgb is not None and not self._rgb_subscription_error and not had_rgb
                and self._rgb.info().get('received', 0) > 0):
            return 'forward'
        # Forward immediately on any odometry origin, segment, continuity, or gravity transition.
        if (pose.segment_id != prev_pose.segment_id
                or pose.external_origin != prev_pose.external_origin
                or pose.chassis_origin != prev_pose.chassis_origin
                or pose.visual_origin != prev_pose.visual_origin
                or pose.external_continuity != prev_pose.external_continuity
                or pose.gravity_aligned != prev_pose.gravity_aligned):
            return 'forward'
        sensor_pose = pose_matrix(pose) @ matrix
        trans_fwd, angle_fwd = _pose_delta(prev_sensor, sensor_pose)
        if trans_fwd >= self._stationary_linear_m or angle_fwd >= self._stationary_angular_rad:
            return 'forward'
        if last_node_pose is not None:
            trans_node, angle_node = _pose_delta(last_node_pose, sensor_pose)
            if ((trans_node >= self._node_linear_update_m or angle_node >= self._node_angular_update_rad)
                    and (trans_fwd >= _STATIONARY_NODE_PROGRESS_LINEAR_M
                         or angle_fwd >= _STATIONARY_NODE_PROGRESS_ANGULAR_RAD)):
                return 'forward'
        elapsed_stamp = (stamp - prev_stamp) / 1e9 if stamp >= prev_stamp else 0.0
        elapsed_receipt = (received - prev_receipt) if (prev_receipt is not None and received >= prev_receipt) else 0.0
        if max(elapsed_stamp, elapsed_receipt) >= self._stationary_refresh_s:
            return 'refresh'
        return 'skip'

    def _publish_pair(self, segment, item, motion_generation=None):
        if motion_generation is None:
            motion_generation = self._motion_generation
        with self._lock:
            if self._retire_overtaken(item):
                return
        stamp, raw_cloud, pose, matrix, received = item[:5]
        cloud = raw_cloud
        observation = item[6] if len(item) > 6 else None
        deadlines = item[7] if len(item) > 7 else (0., 0.)
        depth = item[8] if len(item) > 8 else None
        dynamic_mount = self.stream.extrinsic_mode == 'dynamic' or (len(item) > 9 and item[9])
        payload_digest = item[10] if len(item) > 10 else None
        predicted = pose is not None and pose.prediction_anchor_ns is not None
        measured = pose if not predicted else None
        gate_decision = self._stationary_gate_decision(segment, stamp, measured, matrix, received)
        if gate_decision == 'skip':
            with self._lock:
                self._rgb_reservations.pop(stamp, None)
                self._motion_mounts.pop(stamp, None)
                if len(item) > 5:
                    self._published_seq = max(self._published_seq, item[5])
                self._stationary_skipped += 1
            return
        # Normalize and dynamic-filter on the worker thread (never holding self._lock)
        # so RGB preparation and odometry/cloud ingress are never blocked.
        max_range = self._settings.get('max_mapping_range_m')
        range_kw = {}
        if not isinstance(max_range, bool) and isinstance(max_range, (int, float)) and max_range > 0:
            range_kw = dict(max_range_m=float(max_range),
                            far_outlier_range_m=min(3.0, float(max_range) * .75))
        try:
            normalized = normalize_cloud(cloud, observation, None,
                                         max_points=self.stream.max_cloud_points,
                                         source_digest=payload_digest, **range_kw)
        except ValueError:
            with self._lock:
                self._rgb_reservations.pop(stamp, None)
                self._motion_mounts.pop(stamp, None)
                self._dropped += 1
            return
        cloud = normalized.message
        decoded_points = normalized.points
        if (measured is not None and self._settings.get('filter_dynamic_objects', True)
                and decoded_points is not None and matrix is not None
                and getattr(self, '_last_filtered_stamp', None) != stamp):
            self._last_filtered_stamp = stamp
            filtered_pts = self._dynamic_filter.filter_points(
                decoded_points, pose_matrix(pose) @ matrix, stamp,
                origin_key=getattr(pose, 'external_origin', None),
            )
            if len(filtered_pts) != len(decoded_points):
                cloud, _ = repack_xyz_cloud(cloud, filtered_pts)
                decoded_points = filtered_pts
        transform = self._TransformStamped()
        transform.header = deepcopy(cloud.header)
        transform.header.frame_id = segment['process'].namespace.lstrip('/') + '/base'
        transform.child_frame_id = segment['process'].namespace.lstrip('/') + '/cloud'
        for key, value in zip(('x', 'y', 'z'), matrix[:3, 3]):
            setattr(transform.transform.translation, key, float(value))
        for key, value in zip(('x', 'y', 'z', 'w'), _quaternion(matrix)):
            setattr(transform.transform.rotation, key, float(value))
        tf = self._TFMessage(); tf.transforms = [transform]
        odom = self._Odometry()
        odom.header = deepcopy(cloud.header)
        odom.header.frame_id = segment['process'].namespace.lstrip('/') + '/odom'
        odom.child_frame_id = transform.header.frame_id
        if measured is not None:
            for key, value in zip(('x', 'y', 'z'), pose.position):
                setattr(odom.pose.pose.position, key, value)
            for key, value in zip(('x', 'y', 'z', 'w'), pose.quaternion):
                setattr(odom.pose.pose.orientation, key, value)
        else:
            # Pinned transformFromPoseMsg maps an all-zero quaternion to null.
            # This is an explicit absent estimate, never the last valid pose.
            odom.pose.pose.orientation.w = 0.
        if measured is not None and pose.covariance is not None:
            with self._lock:
                previous_pose = segment.get('last_published_pose')
            relative_cov = list(relative_odom_covariance(measured, previous_pose))
            odom.pose.covariance = relative_cov
            odom.twist.covariance = list(relative_cov)
        # Native odomUpdate looks up this exact pose even with an Odometry input.
        odom_transform = self._TransformStamped()
        odom_transform.header = deepcopy(odom.header)
        odom_transform.child_frame_id = odom.child_frame_id
        for key in ('x', 'y', 'z'):
            setattr(odom_transform.transform.translation, key, getattr(odom.pose.pose.position, key))
        odom_transform.transform.rotation = deepcopy(odom.pose.pose.orientation)
        odom_tf = self._TFMessage(); odom_tf.transforms = [odom_transform]
        if dynamic_mount:
            odom_tf.transforms.append(transform)
        cloud.header.frame_id = transform.child_frame_id
        native, rgb_generation = self._sensor_data(
            cloud, pose, matrix, motion_generation, observation, deadlines, depth,
            decoded_points=decoded_points, task_cloud=raw_cloud,
        )
        payload = b''
        if predicted:
            # The standard odometry input stays null. Even an older native
            # runtime cannot mistake this private hint for a tracking pose.
            payload = struct.pack('<8s7d', b'MOTUSIMU', *pose.position, *pose.quaternion)
        if (self._root_deadline and pose is not None and not native.left.data and
                (self._rgb_task is None or self._rgb_task[1].done()) and self._prefer_next_root_observation()):
            return
        with self._lock:
            if self._stopped() or self._retire_overtaken(item):
                return
            if pose is None and motion_generation != self._motion_generation:
                return
            if pose is not None and not self.stream._poses and not self._is_retained_anchor(pose):
                return
            token = self.stream.continuity_token
            if token is None and self.stream._suspended_run is not None:
                token = self.stream._suspended_run[1].external_continuity
            if measured is not None:
                # Optional preparation can outlive the source run of a queued pose.
                run = token if token is not None and measured.external_continuity == token else None
                if measured.chassis_origin is not None or measured.external_origin is not None:
                    gauge = measured.chassis_origin or measured.declared_origin
                    origin = hashlib.blake2b(json.dumps(gauge).encode(), digest_size=16).digest()
                    gravity = (segment.get('gravity_height') and run and measured.gravity_aligned
                               and abs(measured.stamp_ns-stamp) <= 50_000_000)
                    payload = (b'MOTUSCG1' if gravity else b'MOTUSCH1') + origin + (run or bytes(16))
                elif self._scan_origin_recovery or (
                        measured.visual_origin is not None and measured.external_continuity is None):
                    origin = hashlib.blake2b(json.dumps(measured.visual_origin).encode(), digest_size=16).digest()
                    payload = b'MOTUSOR1' + origin
                elif self._raw_scan_input and run is None:
                    payload = b'MOTUSRAW'
                else:
                    payload = b'MOTUSOD1' + run if run else b''
            hint = self._rotation_hint
            if hint is not None and not predicted:
                anchor = measured or self.stream._pose_anchor
                base_frame = anchor.child_frame_id if anchor is not None else self.stream.child_frame
                basis = observation.time_basis if observation is not None else self._settings.get('time_basis', 'source_capture')
                if (basis == 'source_capture' and base_frame == hint.child_frame and
                        (observation is None or observation.observation_stamp_ns == stamp)):
                    payload = hint.payload(stamp) + payload
            if payload:
                native.user_data = array('B', zlib.compress(payload)+struct.pack('<iii', 1, len(payload), 0))
            if not dynamic_mount:
                segment['tf_pub'].publish(tf)
            if measured is not None:
                segment['odom_tf_pub'].publish(odom_tf)
            elif dynamic_mount:
                # Keep the numerical mount, without publishing an invalid odom TF.
                segment['odom_tf_pub'].publish(tf)
            if segment['odom_pub'] is None:
                from rclpy.serialization import serialize_message
                wire = serialize_message(odom)
                # Preserve RTAB-Map's compressed recovery evidence ahead of
                # the private CDR envelope. The native adapter strips the suffix.
                native.user_data = array('B', bytes(native.user_data) + wire +
                                         struct.pack('<H8s', len(wire), b'MOTUSMP1'))
            else:
                segment['odom_pub'].publish(odom)
            # A decode fault may invalidate the optional image during projection;
            # the admitted scan and pose continue through the same native node.
            guard = self._rgb.publication(rgb_generation) if self._rgb is not None else nullcontext(True)
            with guard as valid_rgb:
                if self._rgb is not None and native.left.data and not valid_rgb:
                    native.left.data, native.right.data = b'', b''
                    native.left_camera_info, native.local_transform = [], []
                    self._rgb_mode, self._rgb_reason = 'pointcloud', 'RGB expired or invalidated before native publication'
                segment['cloud_pub'].publish(native)
                if self._rgb is not None and native.left.data:
                    self._rgb_published += 1
            if len(item)>5:
                self._published_seq = max(self._published_seq,item[5])
            self._forwarded += 1
            if gate_decision == 'refresh':
                self._stationary_refreshes += 1
            segment['forwarded'] += 1
            sensor_pose = (pose_matrix(measured) @ matrix) if (measured is not None and matrix is not None) else None
            if measured is not None:
                segment['last_published_pose'] = measured
                if sensor_pose is not None:
                    segment['last_forwarded_sensor_pose'] = sensor_pose
                segment['last_forwarded_stamp_ns'] = stamp
                segment['last_forwarded_receipt'] = received
                segment['last_forwarded_had_rgb'] = bool(native.left.data)
            with self._result_lock:
                if measured is not None and measured.external_continuity is not None:
                    submitted = segment['submitted_poses']
                    submitted[stamp] = measured
                    if len(submitted) > self.stream.max_pending + 32:
                        submitted.popitem(last=False)
                if sensor_pose is not None:
                    submitted_sensors = segment['submitted_sensor_poses']
                    submitted_sensors[stamp] = sensor_pose
                    if len(submitted_sensors) > self.stream.max_pending + 32:
                        submitted_sensors.popitem(last=False)
                segment['progress'].forward(stamp,self._receipt_clock())
                if stamp > segment['progress'].activity_stamp:
                    segment['in_flight_stamp'] = stamp
                    segment['in_flight_since'] = time.monotonic()
                    segment['in_flight_receipt'] = self._receipt_clock()
                    segment['in_flight_timed_out'] = False
                else:
                    segment['in_flight_stamp'] = None
                    segment['in_flight_since'] = None
                    segment['in_flight_receipt'] = None
                    segment['in_flight_timed_out'] = False
            self._covariance_source = ('inertial_guess' if predicted else 'native_visual' if pose is None else
                'upstream' if pose.covariance is not None else 'backend_default')
            startup_backlog = self._root_deadline and native.left.data and bool(self._queue)
        if startup_backlog:
            # Avoid flooding the just-discovered native subscriber with a burst
            # before it has accepted any root. Inputs continue to queue normally.
            remaining = min(_FIRST_MAP_RGB_WAIT_MS / 1000., self._root_deadline - time.monotonic())
            if remaining > 0:
                self._root_wait_done.wait(remaining)

    def _prefer_next_root_observation(self):
        while not self._root_wait_done.is_set() and not self._stopped():
            remaining = self._root_deadline - time.monotonic()
            if remaining <= 0:
                break
            self._wake.clear()
            with self._lock:
                if self._queue:
                    self._dropped += 1
                    self._wake.set()
                    return True
            self._wake.wait(remaining)
        return False  # One bounded fallback scan when RGB-D never becomes usable.

    def _sensor_data(self, cloud, pose, matrix, motion_generation=None, observation=None, deadlines=(0., 0.),
                     measured_depth=None, *, decoded_points=None, task_cloud=None):
        """Scan is mandatory; optional source-timed imagery may fail independently."""
        if motion_generation is None:
            motion_generation = self._motion_generation
        if decoded_points is not None:
            stamp = self._stamp(cloud)
            points = decoded_points
        else:
            stamp, _, points = decode_cloud(cloud, max_points=self.stream.max_cloud_points)
        rgb_deadline, motion_deadline = deadlines
        data = self._SensorData()
        data.header = deepcopy(cloud.header)
        # Keep gyro search initialization out of native gravity/pose observations.
        # The native IMU converter uses a null local transform to mean absent.
        data.imu_local_transform.rotation.w = 0.
        if self._raw_scan_input:
            data.laser_scan = copy(cloud)
            data.laser_scan.header = deepcopy(cloud.header)
            # Match pinned util3d::laserScanFromPointCloud's XYZ format while
            # preserving intensity, normals, colors and vendor fields on the wire.
            fields = {field.name: field.datatype for field in cloud.fields}
            normals = any(name in fields for name in ('normal_x', 'normal_y', 'normal_z'))
            intensity = fields.get('intensity') == PointField.FLOAT32
            color = 'rgb' in fields or 'rgba' in fields
            data.laser_scan_format = 5 + 3 * normals + (1 if intensity else 2 if color else 0)
        else:
            data.laser_scan = copy(cloud)
            data.laser_scan.header = deepcopy(cloud.header)
            xyz_dense = (
                len(cloud.fields) == 3
                and [f.name for f in cloud.fields] == ['x', 'y', 'z']
                and [f.offset for f in cloud.fields] == [0, 4, 8]
                and all(f.datatype == 7 and f.count == 1 for f in cloud.fields)
                and cloud.point_step == 12
                and cloud.row_step == len(points) * 12
                and not cloud.is_bigendian
                and cloud.width == len(points)
                and cloud.height == 1
                and len(cloud.data) == len(points) * 12
            )
            if not xyz_dense:
                data.laser_scan.fields = [PointField(name=name, offset=i*4, datatype=7, count=1)
                                         for i, name in enumerate(('x', 'y', 'z'))]
                data.laser_scan.width, data.laser_scan.height = len(points), 1
                data.laser_scan.point_step, data.laser_scan.row_step = 12, len(points)*12
                data.laser_scan.is_bigendian, data.laser_scan.is_dense = False, True
                data.laser_scan.data = _uint8_array(np.ascontiguousarray(points, dtype='<f4'))
            elif not isinstance(cloud.data, array):
                data.laser_scan.data = array('B', cloud.data)
            data.laser_scan_format = 5
        data.laser_scan_max_pts, data.laser_scan_max_range = 0, 0.
        data.laser_scan_local_transform = self._native_transform(matrix)
        self._rgb_mode, self._rgb_reason = 'pointcloud', self._rgb_subscription_error
        if pose is not None and pose.prediction_anchor_ns is not None:
            with self._lock:
                self._rgb_reservations.pop(stamp, None)
            return data, None  # Keep the guessed motion out of the measured scan.
        if self._rgb is None or self._rgb_subscription_error or self._rgb.camera is None:
            return data, None
        owner_cloud = cloud if task_cloud is None else task_cloud
        key = (pose.segment_id if pose is not None else None, stamp, id(owner_cloud))
        # Seed a new map with visual evidence when a connected JPEG has arrived.
        # An existing database must establish its own map-to-odometry relation.
        if self._root_deadline is None:
            self._root_deadline = (time.monotonic() + _MAP_ROOT_WINDOW_S
                if self._restored_map is None and pose is not None and self._rgb.info()['received'] else 0.)
        budget_ms = _MEASURED_RGB_WAIT_MS if pose is not None else _RGB_WAIT_MS
        if not self._root_wait_done.is_set() and time.monotonic() < self._root_deadline:
            budget_ms = _FIRST_MAP_RGB_WAIT_MS
        try:
            # At most one optional job exists. A hung decoder/projection cannot
            # queue work or hold required scans beyond this small wait budget.
            task = self._rgb_task
            ready = task is not None and task[1].done()
            if ready and task[0] != key:
                with self._lock:
                    owned = any(frame[1] is task[2]
                        for pending in (self._queue, self._motion_waiting) for frame in pending)
                if owned:
                    raise MotionPending('completed RGB preparation is waiting for its observation')
            if task is None or ready and task[0] != key:
                future = Future()
                self._rgb_task = (key, future, owner_cloud, time.monotonic())

                def prepare():
                    started = time.perf_counter()
                    try:
                        depth = measured_depth
                        if depth is None and observation is not None and self._input_registry is not None:
                            depth = self._input_registry.derived_depth(observation)
                        result = self._rgb_attachment(cloud.header, stamp, pose, matrix, points,
                                                      motion_generation, depth)
                        with self._lock:
                            if not future.cancelled():
                                self._rgb_preparation_ms.append((time.perf_counter()-started)*1000.)
                                future.set_result(result)
                        self._wake.set()
                    except Exception as error:
                        with self._lock:
                            if not future.cancelled():
                                future.set_exception(error)

                threading.Thread(target=prepare, daemon=True, name='slam-optional-projection').start()
            if self._rgb_task[0] != key:
                raise TimeoutError('previous RGB preparation is still busy')
            if self._stopped():
                return data, None
            result = self._rgb_task[1].result(timeout=budget_ms / 1000.)
            self._rgb_timeout_streak = 0
            self._rgb_task = None
            if result is not None:
                left, right, info, local, generation = result
                data.left, data.right = left, right
                data.left_camera_info, data.local_transform = [info], [local]
                self._rgb_mode = 'image'
                return data, generation
        except MotionPending as error:
            if self._rgb_task is not None and self._rgb_task[0] == key:
                self._rgb_task = None
            with self._lock:
                rgb = self._rgb_reservations.get(stamp)
                if rgb is not None and 0 < abs(rgb[0]-stamp) <= _RGB_RESERVATION_SKEW_NS and self._searching_rgbd():
                    # A decoded image can come from ingress or from the worker.
                    # A following scan may bracket it within the original ingress window.
                    rgb_deadline = max(rgb_deadline, motion_deadline)
                if pose is None and time.monotonic() < rgb_deadline:
                    raise
                self._rgb_reservations.pop(stamp, None)
                self._motion_mounts.pop(stamp, None)
            self._rgb_reason = str(error)
        except TimeoutError:
            with self._lock:
                self._rgb_timeouts += 1
                self._rgb_timeout_streak += 1
            with self._result_lock:
                searching = self._active is not None and self._active['native_recovery']['state'] == 'searching'
            if self._settings['rgbd_image_recovery'] and self._rgb_task[0] == key and pose is None:
                rgb_deadline = min(rgb_deadline, self._rgb_task[3] + _MEASURED_RGB_WAIT_MS / 1000.)
            if time.monotonic() < rgb_deadline and (pose is None or (searching and self._rgb_task[0] == key)):
                # Give a late image one bounded chance to accompany its scan.
                raise MotionPending('optional RGB preparation is pending within the bounded worker')
            self._rgb_reason = f'optional RGB preparation exceeded {budget_ms} ms; scan forwarded without images'
        except Exception as error:
            if self._rgb_task is not None and self._rgb_task[0] == key:
                self._rgb_task = None
            self._rgb_reason = str(error)
        return data, None

    def _rgb_attachment(self, header, stamp, pose, matrix, points, motion_generation=None, measured_depth=None):
        from sensor_msgs.msg import Image, CameraInfo
        from .pointcloud_slam_alignment import align_pose, crosses_origin
        from .pointcloud_slam_rgb import project_depth, project_measured_depth
        now_ns = self._measurement_clock_ns()
        with self._lock:
            rgb = self._rgb_reservations.pop(stamp, None)
            saved_mount = self._motion_mounts.pop(stamp, None)
        if rgb is None:
            # Prefer a sub-ms hardware-synced frame (decoded or retained JPEG)
            # before falling back to a looser-skew decoded frame, so throttled
            # background decoding never defeats the identity depth fast path.
            rgb = self._rgb.take(stamp, now_ns, wait_s=.02, max_skew_ns=_RGB_HARDWARE_SYNC_SKEW_NS)
        if rgb is None:
            rgb = self._rgb.take_retained(stamp, max_skew_ns=_RGB_HARDWARE_SYNC_SKEW_NS)
        if rgb is None:
            rgb = self._rgb.take(stamp, now_ns, max_skew_ns=_RGB_RESERVATION_SKEW_NS)
        if rgb is None:
            rgb = self._rgb.take_retained(stamp, max_skew_ns=_RGB_RESERVATION_SKEW_NS)
        if rgb is None:
            rgb = self._rgb.take(stamp, now_ns)
        if rgb is None:
            return None
        with self._lock:
            rgb_stamp, image, generation = rgb
            poses = list(self.stream._poses)
            fallback = matrix
            if (saved_mount is None and abs(rgb_stamp - stamp) >= 1_000_000 and self._rgb.mounts is None and
                    self.stream._external_body_frame is not None):
                if self._capture_clouds is not None:
                    fallback = self._capture_clouds.matrix_at(rgb_stamp, self.stream.cloud_frame)
                elif self.stream._pose_capture_mount:
                    capture = self.stream._mount_context(rgb_stamp, self.stream.cloud_frame)
                    fallback = capture['child_from_cloud'] if capture is not None else None
            mount = (saved_mount if saved_mount is not None else
                     self._rgb.capture_mount(rgb_stamp, fallback, now_ns))
            if mount is None and abs(rgb_stamp - stamp) < 1_000_000 and fallback is not None:
                mount = (fallback if self._rgb.depth_from_color is None
                         else fallback @ self._rgb.depth_from_color)
            if mount is None:
                return None
        # Express the camera at its real capture time relative to the scan's
        # reference pose. Neither source header is retimed to manufacture sync.
        if pose is None:
            if abs(rgb_stamp - stamp) >= 1_000_000:
                try:
                    if self._motion is None:
                        raise MotionPending('measured motion unavailable without external poses')
                    local = self._motion.timeline.relative(rgb_stamp,stamp) @ mount
                except MotionPending:
                    if self._motion is not None:
                        self._request_scan_motion()
                    with self._lock:
                        if not self._stopped() and motion_generation == self._motion_generation:
                            self._rgb_reservations[stamp] = rgb
                            self._motion_mounts[stamp] = mount.copy()
                            while len(self._motion_mounts)>self.stream.max_pending*3:
                                expired,_=self._motion_mounts.popitem(last=False)
                                self._rgb_reservations.pop(expired,None)
                    raise
            else:
                local = mount
        else:
            if abs(rgb_stamp - stamp) < 1_000_000:
                # Sub-millisecond hardware-synced RGB-D pair (e.g. RealSense ~18 us skew):
                # avoid tiny odom-interpolation jitter that would defeat the identity depth fast path.
                local = mount
            else:
                crossed = False
                try:
                    rgb_pose = align_pose(poses, rgb_stamp, max_gap_ms=self.stream.max_gap_ms)
                    if crosses_origin(pose, rgb_pose):
                        crossed = True
                        raise ValueError('cannot compensate RGB motion across declared odometry origins')
                    local = np.linalg.inv(pose_matrix(pose)) @ pose_matrix(rgb_pose) @ mount
                except ValueError:
                    if self._motion is None:
                        raise
                    self._request_scan_motion()
                    local = self._motion.timeline.relative(rgb_stamp, stamp) @ mount
        registration = np.linalg.inv(local) @ matrix
        if measured_depth is None:
            depth = project_depth(points[::max(1, (len(points)+29999)//30000)], registration,
                                  self._rgb.K, self._rgb.width, self._rgb.height)
        else:
            depth = project_measured_depth(measured_depth, registration, self._rgb.K,
                                           self._rgb.width, self._rgb.height)
        depth_f32 = np.asarray(depth, dtype=np.float32)
        valid = np.isfinite(depth_f32) & (depth_f32 > np.float32(0.)) & (depth_f32 <= np.float32(65.535))
        if not np.any(valid):
            raise ValueError('measured scan has no depth in the RGB field of view')
        with np.errstate(invalid='ignore', over='ignore'):
            scaled = np.where(valid, np.rint(depth_f32 * np.float32(1000.)), np.float32(0.))
        np.clip(scaled, np.float32(0.), np.float32(65535.), out=scaled)
        depth_mm = scaled.astype('<u2')
        zero_valid = valid & (depth_mm == 0)
        if np.any(zero_valid):
            depth_mm[zero_valid] = 1
        left, right = Image(), Image()
        left.header = deepcopy(header)
        left.header.stamp.sec, left.header.stamp.nanosec = divmod(rgb_stamp, 10**9)
        left.height, left.width = self._rgb.height, self._rgb.width
        # ROS accepts typed uint8 arrays directly. Assigning bytes instead runs
        # Python validation per byte, which can exhaust the optional budget.
        left.encoding, left.step = 'bgr8', left.width*3
        left.data = _uint8_array(image)
        right.header = deepcopy(header)
        right.height, right.width = depth_mm.shape
        # 16UC1 millimeters halves DDS payload size, avoids RTAB-Map's
        # Mem/SaveDepth16Format warning, and compresses sharply in SQLite.
        right.encoding, right.step = '16UC1', right.width*2
        right.data = _uint8_array(depth_mm)
        info = CameraInfo()
        info.header, info.height, info.width = deepcopy(left.header), left.height, left.width
        info.distortion_model, info.d = 'plumb_bob', [0.]*5
        info.k, info.r = self._rgb.K.reshape(-1).tolist(), np.eye(3).reshape(-1).tolist()
        info.p = np.column_stack((self._rgb.K, np.zeros(3))).reshape(-1).tolist()
        return left, right, info, self._native_transform(local), generation

    def _native_transform(self, matrix):
        transform = self._TransformStamped().transform
        for key, value in zip(('x', 'y', 'z'), matrix[:3, 3]):
            setattr(transform.translation, key, float(value))
        for key, value in zip(('x', 'y', 'z', 'w'), _quaternion(matrix)):
            setattr(transform.rotation, key, float(value))
        return transform

    def _run(self):
        while not self._worker_stop.is_set() and not self._stopped():
            self._wake.clear()
            active = self._active
            if active is not None:
                pace_wait = self._backend_pacing_remaining(active)
                if pace_wait > 0.:
                    if active['process'].poll() is not None:
                        self._runtime_error = 'RTAB-Map process exited (exit ' + str(active['process'].poll()) + ')'
                        self.freeze_capture()
                        break
                    self._wake.wait(min(.25, pace_wait))
                    continue
            with self._lock:
                self._coalesce_queue_locked()
                item = None
                if self._rgb_task is not None and self._rgb_task[1].done() and not self._stopped():
                    # Consume a completed attachment before another pending
                    # observation can replace its single preparation future.
                    for pending in (self._queue, self._motion_waiting):
                        ready = next((i for i, frame in enumerate(pending)
                            if frame[1] is self._rgb_task[2]), None)
                        if ready is not None:
                            item = pending[ready]
                            del pending[ready]
                            break
                waiting_for_rgb = False
                if item is None:
                    waiting_for_rgb = bool(self._motion_waiting and self._motion_waiting[0][0] in self._rgb_reservations and
                        self._searching_rgbd())
                    pending = self._motion_waiting if waiting_for_rgb or not self._queue else self._queue
                    item = pending.popleft() if pending and not self._stopped() else None
                if item is not None and self._retire_overtaken(item):
                    item = None
                generation = self._motion_generation
                has_pending = bool(self._queue) and not waiting_for_rgb
            if item is None:
                if not has_pending:
                    self._wake.wait(.25)
                continue
            try:
                if self._active is None:
                    if item[2] is None and self._restored_map is None:
                        continue  # There is no existing map to relocalize in yet.
                    segment = self._activate(item[2])
                else:
                    segment = self._active
                if segment is None:
                    continue
                if segment['process'].poll() is not None:
                    raise RuntimeError('RTAB-Map process exited (exit ' + str(segment['process'].poll()) + ')')
                self._publish_pair(segment, item, generation)
            except MotionPending as error:
                has_more = False
                with self._lock:
                    self._rgb_reason=str(error)
                    if not self._stopped() and generation == self._motion_generation:
                        if len(self._motion_waiting)>=self.stream.max_pending:
                            expired=self._motion_waiting.popleft()
                            self._rgb_reservations.pop(expired[0],None)
                            self._motion_mounts.pop(expired[0],None)
                            self._dropped+=1
                        self._motion_waiting.append(item)
                    else:
                        self._rgb_reservations.pop(item[0],None)
                        self._motion_mounts.pop(item[0],None)
                        self._dropped+=1
                    has_more = bool(self._queue) and not waiting_for_rgb
                if not has_more:
                    self._wake.wait(.25)
            except ValueError as error:
                with self._lock:
                    self.stream.last_error = str(error)
            except _StorageLimit as error:
                self._stop_reason = str(error)
                self.freeze_capture()
                break
            except Exception as error:
                self._runtime_error = str(error)
                self.freeze_capture()
                break

    def _status_loop(self):
        while not self._status_stop.wait(min(.25, self._settings['preview_interval_s'])):
            try:
                with self._lock:
                    if not self._stopped():
                        self.stream.poll(now=self._receipt_clock())
                self._check_budget()
                active = self._active
                if active is not None and not active['finalized'] and not active['closing'] and active['process'].poll() is not None and not self._stopped():
                    raise RuntimeError('RTAB-Map process exited (exit ' + str(active['process'].poll()) + ')')
                if active is not None:
                    self._flush_preview(active)
            except _StorageLimit as error:
                self._stop_reason = str(error)
                self.freeze_capture()
            except (OSError, RuntimeError) as error:
                self._runtime_error = str(error)
                self.freeze_capture()

    @staticmethod
    def _stamp(msg):
        return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

    def _native_rejected(self, kind, error):
        """Report the first rejection, then every 100 additional consecutive errors."""
        with self._result_lock:
            self._native_rejections[kind] += 1
            self._native_rejection_streaks[kind] += 1
            total = self._native_rejections[kind]
            streak = self._native_rejection_streaks[kind]
        if (streak - 1) % 100 == 0:
            # Native input may be externally sourced; never log unbounded or multiline details.
            detail = ''.join(char if char.isprintable() else ' '
                             for char in str(error)[:200])
            log.warning('Invalid native RTAB-Map %s (streak=%d, total=%d): %s',
                        kind, streak, total, detail)

    def _native_accepted(self, kind):
        with self._result_lock:
            self._native_rejection_streaks[kind] = 0

    def _native_graph(self, msg, segment):
        try:
            if not msg.poses_id or len(msg.poses_id) != len(msg.poses):
                return
            indices = [i for i, node_id in enumerate(msg.poses_id) if node_id > 0]
            if not indices:
                return
            index = max(indices, key=lambda i: msg.poses_id[i])
            pose = _native_pose(msg.poses[index])
            stamp = self._stamp(msg)
            nodes = {msg.poses_id[i] for i in indices}
            links = [(link.from_id, link.to_id, link.type) for link in getattr(msg, 'links', ())]
            wake_worker = False
            with self._result_lock:
                segment['graph'] = (stamp, msg.header.frame_id, pose)
                segment['graph_node'] = msg.poses_id[index]
                anchor = segment.get('place_anchor')
                if anchor is not None:
                    node, _, source = anchor
                    segment['place_anchor'] = ((node, _native_pose(msg.poses[msg.poses_id.index(node)]), source)
                                               if node in nodes else None)
                self._confirm_place_anchor(segment)
                if segment.get('places'):
                    positions = dict(zip(msg.poses_id, msg.poses))
                    for place in segment['places']:
                        anchor = positions.get(place.get('node_id'))
                        if anchor is not None:
                            update_place_position(place, _native_pose(anchor))
                prev_growth = segment['progress'].new_connected_nodes
                segment['progress'].graph(stamp, self._receipt_clock(), nodes, links)
                if segment.get('last_node_sensor_pose') is None or segment['progress'].new_connected_nodes > prev_growth:
                    node_sensor = segment['submitted_sensor_poses'].get(stamp)
                    if node_sensor is not None:
                        segment['last_node_sensor_pose'] = node_sensor
                in_flight = segment.get('in_flight_stamp')
                if in_flight is not None and stamp >= in_flight:
                    segment['in_flight_stamp'] = None
                    segment['in_flight_since'] = None
                    segment['in_flight_receipt'] = None
                    segment['in_flight_timed_out'] = False
                    wake_worker = True
            if wake_worker:
                self._wake.set()
            self._publish_snapshot(segment)
            self._native_accepted('graph')
        except (AttributeError, TypeError, ValueError, OverflowError) as error:
            self._native_rejected('graph', error)

    def _native_cloud(self, msg, segment):
        try:
            stamp, frame, points = decode_cloud(msg, max_points=self._settings['preview_max_points'], sample=True)
            with self._result_lock:
                segment['cloud'] = (stamp, frame, points)
            self._publish_snapshot(segment)
            self._native_accepted('cloud')
        except ValueError as error:
            self._native_rejected('cloud', error)

    def _publish_snapshot(self, segment):
        from .pointcloud_slam_preview import encode_mapping
        with self._result_lock:
            graph, cloud = segment['graph'], segment['cloud']
            if graph is None or cloud is None or graph[:2] != cloud[:2]:
                return
            _, frame, pose = graph
            if not isinstance(frame, str) or not frame.strip():
                return
            packet = encode_mapping(cloud[2], pose, max_points=self._settings['preview_max_points'],
                                    pose_reference=segment.get('pose_reference'))
            if segment.get('preview_key') == graph[:2] and segment['snapshot'] == packet:
                return
            segment['snapshot'], segment['frame_id'] = packet, frame
            segment['preview_key'] = graph[:2]
            segment['preview_pending'] = True
            self._flush_preview(segment)

    @staticmethod
    def _confirm_place_anchor(segment):
        graph = segment.get('graph')
        if (graph and segment['native_recovery']['state'] == 'external' and
                segment.get('current_ref') == (segment['graph_node'], graph[0])):
            source = segment['submitted_poses'].get(graph[0])
            if source is not None:
                segment['place_anchor'] = (segment['graph_node'], graph[2], source)

    def places(self):
        with self._result_lock:
            return deepcopy(self._active['places']) if self._active else []

    def change_place(self, name, *, remove):
        with self._lock, self._result_lock:
            segment = self._active
            if not segment or self._stopped() or segment['closing']:
                raise ValueError('no active map segment')
            places = segment['places']
            existing = next((p for p in places if p['name'] == name), None)
            if remove:
                if existing is None:
                    raise ValueError('unknown place')
                places.remove(existing)
            else:
                if existing is not None:
                    raise ValueError('place name already in use')
                graph = segment['graph']
                now = self._measurement_clock_ns()
                state = segment['native_recovery']['state']
                if not graph or now is None or state in ('searching', 'unavailable'):
                    raise ValueError('current mapped pose unavailable: no localized map pose')
                anchor = segment.get('place_anchor') if state == 'external' else None
                place = dict(name=name, segment_id=segment['segment_id'])
                axis = {'body': 0, 'body_axes': 0, 'camera_optical': 2}.get(segment.get('pose_reference'))
                forward = np.eye(3)[:, axis] if axis is not None else None
                if anchor is not None:
                    node_id, map_pose, source = anchor
                    current = self.stream._pose_anchor
                    if (current is None or current.stamp_ns < source.stamp_ns or
                            current.external_continuity != source.external_continuity or
                            self.stream.continuity_token != source.external_continuity):
                        raise ValueError('current mapped pose unavailable: odometry continuity lost')
                    stamp = current.stamp_ns
                    relative = np.linalg.solve(pose_matrix(source), pose_matrix(current))
                    place['node_offset'] = relative[:3, 3].tolist()
                    if forward is not None:
                        forward = relative[:3, :3] @ forward
                    anchor_received = getattr(self.stream, '_pose_anchor_received', None)
                    if anchor_received is not None:
                        receipt_age = self._receipt_clock() - anchor_received
                        if not 0. <= receipt_age <= self.stream.max_age_s:
                            raise ValueError('current mapped pose unavailable: position is stale')
                    elif not -self._settings['max_future_skew_ms'] * 1e6 <= now - stamp <= self.stream.max_age_s * 1e9:
                        raise ValueError('current mapped pose unavailable: position is stale')
                else:
                    stamp, _, map_pose = graph
                    node_id = segment['graph_node']
                    if segment.get('current_ref') != (node_id, stamp):
                        raise ValueError('current mapped pose unavailable: awaiting native map reference')
                    if not -self._settings['max_future_skew_ms'] * 1e6 <= now - stamp <= self.stream.max_age_s * 1e9:
                        raise ValueError('current mapped pose unavailable: position is stale')
                if forward is not None:
                    place['node_forward'] = forward.tolist()
                place['node_id'] = node_id
                update_place_position(place, map_pose)
                places.append(place)
            segment['preview_pending'] = segment['snapshot'] is not None
            segment['last_preview'] = 0.
            self._flush_preview(segment)
            return deepcopy(places)

    def _flush_preview(self, segment):
        with self._result_lock:
            if (self._active is not segment or self._closed or self._stopped() or
                    segment['closing'] or not segment['preview_pending']):
                return
            now = time.monotonic()
            if now - segment['last_preview'] < self._settings['preview_interval_s']:
                return
            segment['last_preview'] = now
            segment['preview_pending'] = False
            message = UInt8MultiArray()
            message.data = array('B', with_places(segment['snapshot'], segment.get('places'),
                                                  max_points=self._settings['preview_max_points']))
            self._map_pub.publish(message)

    def _native_info(self, msg, segment):
        wake_worker = False
        with self._result_lock:
            values = dict(zip(getattr(msg, 'stats_keys', []), getattr(msg, 'stats_values', [])))
            recovery = [values.get(key) for key in
                ('Motus/RecoveryState/', 'Motus/Relocalizations/', 'Motus/VisualInliers/')]
            valid_ref = type(msg.ref_id) is int and msg.ref_id > 0
            has_recovery_state = False
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in recovery):
                states = ('external', 'searching', 'localized', 'visual_tracking', 'inertial_registration', 'scan_tracking')
                if recovery[0] in range(len(states)):
                    has_recovery_state = True
                    segment['native_recovery'] = dict(state=states[int(recovery[0])],
                        relocalizations=int(recovery[1]), visual_inliers=int(recovery[2]))
                    segment['native_recovery_received'] = self._receipt_clock()
                    if recovery[0] == 1 and segment.get('preview_pending'):
                        try:
                            if self._stamp(msg) >= segment['preview_key'][0]:
                                segment['preview_pending'] = False
                        except AttributeError:
                            pass  # Native searching evidence needs a capture time.
                    reacquired = values.get('Motus/VisualReacquiredInliers/')
                    if recovery[0] in (0, 3) and isinstance(reacquired, (int, float)) and 0 < reacquired <= recovery[2]:
                        segment['native_recovery']['visual_reacquired_inliers'] = int(reacquired)
                    match = [values.get(key) for key in
                        ('Motus/RecoveryNode/', 'Motus/RecoveryAnchor/', 'Motus/RecoveryInliers/')]
                    if (recovery[0] == 2 and all(isinstance(v, (int, float)) and
                            math.isfinite(v) and v > 0 for v in match[:2]) and match[0] == msg.ref_id):
                        correspondences = values.get('Motus/ScanRelocalizationCorrespondences/')
                        if isinstance(correspondences, (int, float)) and math.isfinite(correspondences) and correspondences > 0:
                            segment['native_recovery'].update(relocalization_node=int(match[0]),
                                relocalization_anchor=int(match[1]), relocalization_source='scan',
                                relocalization_correspondences=int(correspondences))
                        elif isinstance(match[2], (int, float)) and math.isfinite(match[2]) and match[2] > 0:
                            segment['native_recovery'].update(relocalization_node=int(match[0]),
                                relocalization_anchor=int(match[1]), relocalization_inliers=int(match[2]))
            msg_stamp = None
            if valid_ref or has_recovery_state:
                try:
                    msg_stamp = self._stamp(msg)
                    segment['current_ref'] = (msg.ref_id, msg_stamp)
                    if segment['native_recovery']['state'] != 'external':
                        segment['place_anchor'] = None
                    self._confirm_place_anchor(segment)
                    segment['progress'].activity(msg_stamp, self._receipt_clock())
                    in_flight = segment.get('in_flight_stamp')
                    if in_flight is not None and msg_stamp >= in_flight:
                        segment['in_flight_stamp'] = None
                        segment['in_flight_since'] = None
                        segment['in_flight_receipt'] = None
                        segment['in_flight_timed_out'] = False
                        wake_worker = True
                except AttributeError:
                    pass  # No stamped activity evidence in this native message.
            if valid_ref:
                if segment is self._active and segment['native_recovery']['state'] == 'external':
                    self._root_wait_done.set()
                    wake_worker = True
                identity = (msg.ref_id, msg.loop_closure_id, msg.proximity_detection_id)
                frame = getattr(getattr(msg, 'header', None), 'frame_id', None)
                if isinstance(frame, str) and frame.strip():
                    segment['frame_id'] = frame
                if identity != segment['last_info']:
                    if segment['last_info'] is None or segment['last_info'][0] != msg.ref_id:
                        segment['native_updates'] += 1
                        if msg_stamp is not None:
                            node_sensor = segment['submitted_sensor_poses'].get(msg_stamp)
                            if node_sensor is not None:
                                segment['last_node_sensor_pose'] = node_sensor
                    if type(msg.loop_closure_id) is int and msg.loop_closure_id > 0:
                        segment['native_loop_closures'] += 1
                    if type(msg.proximity_detection_id) is int and msg.proximity_detection_id > 0:
                        segment['native_proximity_detections'] += 1
                    segment['last_info'] = identity
        if wake_worker:
            self._wake.set()

    def status(self):
        with self._lock:
            health = self.stream.status(now=self._receipt_clock(), measurement_now_ns=self._measurement_now())
            queued, stopped, forwarded, dropped = len(self._queue), self._stopped(), self._forwarded, self._dropped
            paced_drops = self._paced_drops
            stationary_skipped = self._stationary_skipped
            stationary_refreshes = self._stationary_refreshes
            motion_pending = len(self._motion_waiting)
            samples = list(self._rgb_preparation_ms)
            rgb_preparation = dict(budget_ms=_RGB_WAIT_MS, measured_budget_ms=_MEASURED_RGB_WAIT_MS,
                first_map_budget_ms=_FIRST_MAP_RGB_WAIT_MS,
                timeouts=self._rgb_timeouts,
                published_images=self._rgb_published, sample_count=len(samples),
                p95_ms=float(np.percentile(samples, 95)) if samples else None,
                max_ms=max(samples) if samples else None)
            if self._capture_clouds is not None:
                health['capture_mount'] = self._capture_clouds.mounts.info(self._measurement_clock_ns())
                health['waiting_for_capture_mount'] = len(self._capture_clouds.pending)
        with self._result_lock:
            counts = {key: sum(segment[key] for segment in self._segments) for key in
                      ('native_loop_closures', 'native_proximity_detections', 'native_updates')}
            active = self._active
            frame = active['frame_id'] if active else None
            segment = active['segment_id'] if active else None
            now = self._receipt_clock()
            progress = active['progress'].status(now) if active else {'state': 'idle'}
            pacing = dict(
                active=bool(active is not None and active['progress'].activity_stamp > 0),
                in_flight=bool(active is not None and active.get('in_flight_stamp') is not None),
                in_flight_stamp_ns=active.get('in_flight_stamp') if active else None,
                timeout_s=self._backend_pacing_timeout_s,
                paced_drops=paced_drops,
                pacing_timeouts=self._pacing_timeouts,
            )
            recovery = deepcopy(active['native_recovery']) if active else {'state': 'unavailable'}
            recovery_received = active.get('native_recovery_received') if active else None
            recovery_fresh = recovery_received is not None and now - recovery_received <= active['progress'].timeout_s
            rejections = dict(self._native_rejections)
            streaks = dict(self._native_rejection_streaks)
        rgb_info = self._rgb.info() if self._rgb is not None else {'state': 'disconnected', 'reason': None}
        if self._rgb_mode == 'pointcloud' and self._rgb_reason:
            rgb_info.update(state='fallback', reason=self._rgb_reason)
        return dict(health, backend='rtabmap', loop_closure_mode=self._rgb_mode, rgb_input=rgb_info,
            temporal_motion=self._motion.status() if self._motion is not None else {'state':'disconnected'},
            temporal_pending=motion_pending,
            rgb_preparation=rgb_preparation,
            native_recovery=recovery, native_recovery_fresh=recovery_fresh,
            state='error' if self._runtime_error else
            'storage_limit' if self._stop_reason else 'stopped' if stopped else health['odometry'],
            capture_stopped=stopped, stop_reason=self._stop_reason,
            accepted_clouds=health['admitted_frames'], forwarded_clouds=forwarded,
            upstream_covariance='known' if self._covariance_source=='upstream' else 'unknown',
            covariance_source=self._covariance_source or 'unknown',
            backend_progress=progress,
            backend_pacing=pacing,
            stationary_gating=dict(
                enabled=self._stationary_gating_enabled,
                linear_m=self._stationary_linear_m,
                angular_rad=self._stationary_angular_rad,
                refresh_interval_s=self._stationary_refresh_s,
                skipped=stationary_skipped,
                refreshes=stationary_refreshes,
            ),
            segment_lifecycle=[dict(segment_id=s['segment_id'],database=str(s['process'].database_path),
                state='finalized' if s['finalized'] else 'closing' if s['closing'] else 'active',
                relation_to_previous='unknown_separate_origin') for s in self._segments],
            map_decision=self._map_decision, runtime_queue=queued, dropped_runtime_queue=dropped, segment_id=segment,
            frame_id=frame, disk_bytes=self._disk_bytes, **counts,
            native_graph_rejections=rejections['graph'],
            native_cloud_rejections=rejections['cloud'],
            native_graph_rejection_streak=streaks['graph'],
            native_cloud_rejection_streak=streaks['cloud'],
            accepted_loops=counts['native_loop_closures'] + counts['native_proximity_detections'],
            last_error=self._runtime_error or self._stop_reason or health['last_error'])

    def outputs(self):
        return [{'topic': self._map_topic, 'format': 'sensor/mapping',
                 'desc': 'Live or saved RTAB-Map preview'}]

    def close(self):
        self.freeze_capture()
        if self._motion is not None:self._motion.close()
        if self._rgb is not None:
            self._rgb.close()
        for lease in self._input_leases:
            lease.close()
        self._worker_stop.set(); self._status_stop.set(); self._wake.set()
        with self._close_lock:
            if self._closed:
                return
            self._start_done.wait()
            for worker in (self._worker, self._status_worker):
                if worker and worker is not threading.current_thread():
                    worker.join()
            self._rgb_task = None
            writer_error = None
            for segment in self._segments:
                if not segment['finalized']:
                    segment['closing'] = True
                    try:
                        segment['process'].close()
                    except NativeWriterExited as error:
                        writer_error = error
                        continue
                    segment['finalized'] = True
            if writer_error is not None:
                raise writer_error
            if self._runtime_error:
                raise RuntimeError(self._runtime_error)
            self._closed = True

    def artifacts(self, *, rebuild_snapshots=True):
        if not self._closed:
            raise RuntimeError('Close RTAB-Map before reading finalized map artifacts')
        with self._result_lock:
            pending = [(segment['segment_id'], segment['frame_id'],
                        segment['process'].database_path, segment['snapshot'], deepcopy(segment.get('places', [])))
                       for segment in self._segments if segment['forwarded'] and
                       getattr(segment['process'], 'mapped_nodes', None) != 0]
        segments = []
        for segment_id, frame_id, database, snapshot, places in pending:
            if rebuild_snapshots and snapshot is not None:
                snapshot = rebuild_snapshot(database, max_points=self._settings['preview_max_points'],
                                            fallback=snapshot, places=places)
            segments.append({'segment_id': segment_id, 'frame_id': frame_id,
                             'database': str(database), 'snapshot': snapshot, 'places': places})
        return {'segments': segments, 'statistics': self.status()}
