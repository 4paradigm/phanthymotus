"""Native C++ RTAB-Map localization mode (Mem/IncrementalMemory=false).

Replaces ad-hoc single-frame Python relocalization when the pinned native
`rtabmap_slam/rtabmap` binary is available:
- Copies the saved `0.db` to an isolated temporary directory (original stays strictly read-only).
- Loads all saved nodes & BoW vocabulary into working memory (`Mem/InitWMWithAllNodes=true`).
- Ignores saved shutdown pose (`RGBD/SavedLocalizationIgnored=true`) and gates initial lock
  strictly on a real `Info` loop-closure or proximity detection (`loop_closure_id > 0` or
  `proximity_detection_id > 0`) so unverified startup identity poses are never emitted.
- Continuously refines `map -> base` at 2.5 Hz using BoW Bayesian filtering + 3D-2D PnP + ICP.
"""
from __future__ import annotations

from array import array
from collections import OrderedDict
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid

import numpy as np

from .camera_geometry import project_depth
from .pointcloud_slam_rtabmap import _g2o_available, cuda_available, resolve_executable
from .rgbd_odometry_runtime import receive_environment

log = logging.getLogger(__name__)

_MIN_SEND_INTERVAL_S = 0.30  # ~3.3 Hz feed while locked
_SEARCH_SEND_INTERVAL_S = 0.20  # 5.0 Hz feed while searching for initial lock
_MAX_SUBMITTED_CACHE = 64


def _prepare_readonly_db(source_db: Path, tmpdir: Path) -> Path:
    """Reuse a bounded temp-dir cache of `source_db` without mutating map archive folders."""
    try:
        st = source_db.stat()
        key = hashlib.sha256(f'{source_db}:{st.st_size}:{st.st_mtime_ns}'.encode()).hexdigest()[:16]
        cache_root = Path(tempfile.gettempdir()) / 'motus_rtabmap_loc_cache'
        cache_root.mkdir(parents=True, exist_ok=True)
        cached = cache_root / f'{key}.db'
        if cached.is_file() and cached.stat().st_size == st.st_size:
            for suffix in ('-wal', '-shm', '-journal'):
                Path(str(cached) + suffix).unlink(missing_ok=True)
            return cached
        # Keep at most 2 cached DBs total (evict oldest entries before copying a new one).
        existing = sorted(
            (p for p in cache_root.glob('*.db') if p != cached),
            key=lambda p: p.stat().st_mtime_ns,
        )
        while len(existing) >= 2:
            old = existing.pop(0)
            for suffix in ('', '-wal', '-shm', '-journal'):
                Path(str(old) + suffix).unlink(missing_ok=True)
        tmp_copy = cache_root / f'{key}.tmp.{os.getpid()}'
        shutil.copy2(source_db, tmp_copy)
        os.replace(tmp_copy, cached)
        return cached
    except OSError:
        pass
    fallback = tmpdir / '0.db'
    shutil.copy2(source_db, fallback)
    return fallback


def _planar_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    m = np.eye(4, dtype=float)
    m[0, 0], m[0, 1], m[0, 3] = c, -s, float(x)
    m[1, 0], m[1, 1], m[1, 3] = s, c, float(y)
    return m


def _quaternion_from_matrix(matrix: np.ndarray) -> tuple[float, float, float, float]:
    r = np.asarray(matrix[:3, :3], dtype=float)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        return (0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s)
    if r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        return ((r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s)
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
    return ((r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s)


def _pose_to_planar(pose_msg) -> np.ndarray:
    p = pose_msg.position
    q = pose_msg.orientation
    yaw = math.atan2(
        2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y)),
        1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z)),
    )
    return _planar_matrix(float(p.x), float(p.y), yaw)


def _uint8_array(buf) -> array:
    raw = array('B')
    raw.frombytes(np.ascontiguousarray(buf).tobytes())
    return raw


def _scaled_intrinsics(K: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """Scale pinhole intrinsics when live RGB resolution differs from calibration size."""
    K_out = np.asarray(K, dtype=float).reshape(3, 3).copy()
    if src_w > 0 and src_h > 0 and (dst_w != src_w or dst_h != src_h):
        sx = float(dst_w) / float(src_w)
        sy = float(dst_h) / float(src_h)
        K_out[0, 0] *= sx
        K_out[0, 2] *= sx
        K_out[1, 1] *= sy
        K_out[1, 2] *= sy
    return K_out


def _fill_sparse_depth_holes(depth_mm: np.ndarray, *, kernel_size: int = 5) -> np.ndarray:
    """Fill zero-valued sparse projection holes with the nearest (minimum) foreground depth.

    Unlike standard `cv2.dilate` (which takes the maximum and bleeds distant background
    depth onto foreground object edges), this preserves every valid depth pixel and fills
    only zero holes with the closest valid neighbor in the kernel window.
    """
    if depth_mm.size == 0 or np.count_nonzero(depth_mm) >= int(0.20 * depth_mm.size):
        return depth_mm
    zero_mask = depth_mm == 0
    sentinel = np.uint16(65535)
    inv = np.where(zero_mask, sentinel, depth_mm)
    try:
        import cv2
        if hasattr(cv2, 'erode'):
            nearest = cv2.erode(inv, np.ones((kernel_size, kernel_size), dtype=np.uint8))
        else:
            raise AttributeError('cv2.erode unavailable')
    except Exception:
        # Pure-NumPy fallback for environments without full OpenCV.
        pad = kernel_size // 2
        padded = np.pad(inv, pad, mode='constant', constant_values=sentinel)
        nearest = inv.copy()
        for dy in range(kernel_size):
            for dx in range(kernel_size):
                np.minimum(nearest, padded[dy:dy + depth_mm.shape[0], dx:dx + depth_mm.shape[1]], out=nearest)
    return np.where(zero_mask & (nearest < sentinel), nearest, depth_mm)


def localization_parameters(database_path, namespace: str, *, has_rgb: bool = True) -> dict:
    """Build RTAB-Map C++ localization-only ROS parameters."""
    frame = namespace.rstrip('/').lstrip('/')
    params = {
        'database_path': str(Path(database_path).resolve()),
        'frame_id': frame + '/base',
        'map_frame_id': frame + '/map',
        'odom_frame_id': '',
        'publish_tf': False,
        'subscribe_odom': True,
        'subscribe_sensor_data': True,
        'subscribe_scan_cloud': False,
        'subscribe_scan': False,
        'subscribe_depth': False,
        'subscribe_rgb': False,
        'subscribe_rgbd': False,
        'subscribe_stereo': False,
        'subscribe_odom_info': False,
        'approx_sync': False,
        'topic_queue_size': 2,
        'sync_queue_size': 4,
        'qos_odom': 1,
        'qos_sensor_data': 1,
        'wait_for_transform': 0.2,
        'latch': False,
        # Core localization-only configuration:
        'Mem/IncrementalMemory': 'false',
        'Mem/InitWMWithAllNodes': 'true',
        'Mem/NotLinkedNodesKept': 'false',
        'RGBD/SavedLocalizationIgnored': 'true',
        'RGBD/LinearUpdate': '0',
        'RGBD/AngularUpdate': '0',
        'Rtabmap/DetectionRate': '2.0',
        'Rtabmap/LoopThr': '0.04',
        'Reg/Strategy': '0' if has_rgb else '1',
        'Reg/Force3DoF': 'true',
        'Optimizer/Strategy': '1' if _g2o_available() else '0',
        'RGBD/ProximityBySpace': 'true',
        'RGBD/ProximityOdomGuess': 'true',
        'RGBD/ProximityAngle': '90',
        'RGBD/ProximityMaxGraphDepth': '0',
        'RGBD/ProximityPathMaxNeighbors': '2',
        'RGBD/LocalRadius': '4.0',
        'RGBD/MaxOdomCacheSize': '30',
        'RGBD/OptimizeMaxError': '3.0',
        'Icp/Strategy': '0',
        'Icp/VoxelSize': '0.10',
        'Icp/RangeMax': '4.5',
        'Icp/PointToPlane': 'true',
        'Icp/PointToPlaneK': '10',
        'Icp/MaxCorrespondenceDistance': '0.30',
        'Icp/CorrespondenceRatio': '0.20',
        'Icp/MaxTranslation': '0.5',
        'Icp/MaxRotation': '0.5',
        'Icp/OutlierRatio': '0.7',
        'DbSqlite3/JournalMode': '0',
        'DbSqlite3/Synchronous': '0',
    }
    if has_rgb:
        use_cuda = False
        try:
            from .pointcloud_slam_rtabmap import cuda_available
            use_cuda = bool(cuda_available())
        except Exception:
            use_cuda = False
        # Match mapping's binary Hamming matcher (GFTT/BRIEF descriptors):
        # 4 = BruteForceGPU (CUDA), 3 = BruteForce CPU Hamming. Avoids float
        # FLANN KD-Tree ('1') recall collapse on large binary vocabularies.
        nn = '4' if use_cuda else '3'
        gpu_flag = 'true' if use_cuda else 'false'
        params.update({
            'Vis/MinInliers': '12',
            'Vis/MinDepth': '0.2',
            'Vis/MaxDepth': '6.0',
            'GFTT/MinDistance': '10',
            'Kp/MaxFeatures': '800',
            'Kp/NNStrategy': nn,
            'Vis/CorNNType': nn,
            'GFTT/Gpu': gpu_flag,
            'ORB/Gpu': gpu_flag,
            'FAST/Gpu': gpu_flag,
            'Mem/BadSignaturesIgnored': 'false',
        })
    return params


def native_localization_available() -> bool:
    """Return True when real native `rtabmap_slam/rtabmap` and ROS msgs are available."""
    try:
        resolve_executable()
        from rtabmap_msgs.msg import Info, SensorData  # noqa: F401
        from geometry_msgs.msg import PoseWithCovarianceStamped, Transform  # noqa: F401
        from nav_msgs.msg import Odometry  # noqa: F401
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField  # noqa: F401
        from tf2_msgs.msg import TFMessage  # noqa: F401
        return hasattr(Info, 'get_fields_and_field_types') and hasattr(SensorData, 'get_fields_and_field_types')
    except Exception:
        return False


class RtabmapNativeLocalizer:
    """Manages an isolated C++ `rtabmap` process in localization-only mode."""

    def __init__(self, node, database: Path, *, camera_info: dict | None = None,
                 has_rgb: bool = True, on_localized=None, on_info=None,
                 executable: Path | None = None):
        self._node = node
        self._source_db = Path(database).resolve()
        self._camera = dict(camera_info or {})
        self._has_rgb = bool(has_rgb)
        self._on_localized = on_localized
        self._on_info = on_info
        self._executable = executable
        self._namespace = '/pointcloud_slam_loc_' + uuid.uuid4().hex[:8]
        self._frame_base = self._namespace.lstrip('/') + '/base'
        self._frame_odom = self._namespace.lstrip('/') + '/odom'
        self._tmpdir = None
        self._db_copy = None
        self._process = None
        self._log_file = None
        self._closed = False
        self._lock = threading.Lock()
        self._last_send_mono = 0.0
        self._submitted = OrderedDict()  # stamp_ns -> (odom_matrix, received_mono)
        self._confirmed_stamps = OrderedDict()  # stamp_ns -> diag dict
        self._pending_poses = OrderedDict()  # stamp_ns -> (map_from_body, received_mono)
        self._locked = False
        self._last_hit_mono = 0.0
        self._pubs = []
        self._subs = []
        self._odom_pub = None
        self._sensor_pub = None
        self._tf_pub = None
        self._io_node = None
        self._io_executor = None
        self._io_thread = None
        self._last_rgb_err_mono = 0.0
        self._started_mono = time.monotonic()
        self._last_orb_try_mono = 0.0
        self._orb_keyframes = None
        self._orb_loading = False
        self._orb_busy = False
        self._last_match_xy = None

        # Pre-parse camera intrinsics if available.
        self._K = None
        self._width = 0
        self._height = 0
        self._color_from_depth = np.eye(4, dtype=float)
        K_raw = self._camera.get('K')
        w_raw = self._camera.get('width')
        h_raw = self._camera.get('height')
        if K_raw is not None and w_raw and h_raw:
            try:
                K_arr = np.asarray(K_raw, dtype=float).reshape(3, 3)
                if np.isfinite(K_arr).all() and K_arr[0, 0] > 0 and K_arr[1, 1] > 0:
                    self._K = K_arr
                    self._width = int(w_raw)
                    self._height = int(h_raw)
            except Exception:
                pass
        if self._K is None and self._has_rgb and self._source_db.is_file():
            try:
                from .pointcloud_slam_navigation import _parse_rtabmap_calibration
                import sqlite3
                with sqlite3.connect(f'file:{self._source_db}?mode=ro', uri=True) as con:
                    row = con.execute(
                        'SELECT calibration FROM Data WHERE calibration IS NOT NULL LIMIT 1'
                    ).fetchone()
                if row and row[0]:
                    K_db, _ = _parse_rtabmap_calibration(row[0])
                    if K_db is not None and np.isfinite(K_db).all() and K_db[0, 0] > 0:
                        self._K = np.asarray(K_db, dtype=float).reshape(3, 3)
                        self._width = int(round(self._K[0, 2] * 2.0)) or 640
                        self._height = int(round(self._K[1, 2] * 2.0)) or 480
            except Exception:
                pass
        if self._has_rgb and self._K is None:
            log.warning('[saved_nav] native RTAB-Map localizer has no camera K; falling back to scan-only')
            self._has_rgb = False
        cfd = self._camera.get('color_from_depth')
        if cfd is not None:
            try:
                arr = np.asarray(cfd, dtype=float).reshape(4, 4)
                if np.isfinite(arr).all():
                    self._color_from_depth = arr
            except Exception:
                pass

    def rebind(self, *, on_localized=None, on_info=None, camera_info: dict | None = None):
        """Attach a pre-warmed localizer to a new navigation session."""
        with self._lock:
            self._on_localized = on_localized
            self._on_info = on_info
            self._submitted.clear()
            self._confirmed_stamps.clear()
            self._pending_poses.clear()
            self._locked = False
            self._last_send_mono = 0.0
            self._last_hit_mono = 0.0
            self._started_mono = time.monotonic()
            self._last_orb_try_mono = 0.0
            if isinstance(camera_info, dict):
                K_raw = camera_info.get('K')
                w_raw = camera_info.get('width')
                h_raw = camera_info.get('height')
                if K_raw is not None and w_raw and h_raw:
                    try:
                        K_arr = np.asarray(K_raw, dtype=float).reshape(3, 3)
                        if np.isfinite(K_arr).all() and K_arr[0, 0] > 0 and K_arr[1, 1] > 0:
                            self._K = K_arr
                            self._width = int(w_raw)
                            self._height = int(h_raw)
                    except Exception:
                        pass
                cfd = camera_info.get('color_from_depth')
                if cfd is not None:
                    try:
                        arr = np.asarray(cfd, dtype=float).reshape(4, 4)
                        if np.isfinite(arr).all():
                            self._color_from_depth = arr
                    except Exception:
                        pass

    def start(self, *, stop_event: threading.Event | None = None, timeout_s: float = 25.0):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rtabmap_msgs.msg import Info, SensorData
        from tf2_msgs.msg import TFMessage

        exe = self._executable or resolve_executable()
        self._tmpdir = Path(tempfile.mkdtemp(prefix='rtabmap_loc_'))
        self._db_copy = _prepare_readonly_db(self._source_db, self._tmpdir)

        params = localization_parameters(self._db_copy, self._namespace, has_rgb=self._has_rgb)
        params_path = self._tmpdir / 'params.json'
        params_path.write_text(json.dumps({'/**': {'ros__parameters': params}}))

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=4,
        )
        # Use a dedicated internal ROS node & executor so background start/close never
        # mutates handles on the parent SavedNavigationNode while it is spinning.
        io_name = 'rtabmap_loc_io_' + self._namespace.rsplit('_', 1)[-1]
        self._io_node = Node(io_name)
        self._odom_pub = self._io_node.create_publisher(Odometry, self._namespace + '/odom', qos)
        self._sensor_pub = self._io_node.create_publisher(SensorData, self._namespace + '/sensor_data', qos)
        self._tf_pub = self._io_node.create_publisher(TFMessage, self._namespace + '/tf', qos)
        self._pubs = [self._odom_pub, self._sensor_pub, self._tf_pub]

        self._subs = [
            self._io_node.create_subscription(Info, self._namespace + '/info', self._handle_info, qos),
            self._io_node.create_subscription(
                PoseWithCovarianceStamped, self._namespace + '/localization_pose',
                self._handle_localization_pose, qos,
            ),
        ]
        self._io_executor = SingleThreadedExecutor()
        self._io_executor.add_node(self._io_node)
        self._io_thread = threading.Thread(target=self._spin_io, name=io_name, daemon=True)
        self._io_thread.start()

        log_path = self._tmpdir / 'rtabmap_loc.log'
        self._log_file = log_path.open('ab', buffering=0)
        profile_dir = self._tmpdir / 'dds'
        profile_dir.mkdir(exist_ok=True)
        env = receive_environment(profile_dir)
        cmd = [
            str(exe), '--ros-args', '--params-file', str(params_path),
            '-r', '__ns:=' + self._namespace, '-r', '__node:=rtabmap',
            '-r', '/tf:=' + self._namespace + '/tf',
            '-r', '/tf_static:=' + self._namespace + '/tf_static',
        ]
        self._process = subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL,
            stdout=self._log_file, stderr=subprocess.STDOUT, start_new_session=True,
        )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                self.close()
                return False
            if self._process.poll() is not None:
                raise RuntimeError(f'native RTAB-Map localizer exited during startup (exit {self._process.poll()})')
            if (self._sensor_pub.get_subscription_count() > 0
                    and self._odom_pub.get_subscription_count() > 0):
                log.info('[saved_nav] native C++ RTAB-Map localizer ready (%s, rgb=%s)',
                         self._namespace, self._has_rgb)
                if self._has_rgb:
                    self._ensure_orb_keyframes()
                return True
            time.sleep(0.05)
        tail = ''
        try:
            if log_path.is_file():
                tail = log_path.read_text(errors='replace')[-600:].strip()
        except Exception:
            pass
        self.close()
        raise RuntimeError(f'native RTAB-Map localizer discovery timed out (log: {tail})')

    def _spin_io(self):
        while not self._closed and self._io_executor is not None:
            try:
                self._io_executor.spin_once(timeout_sec=0.1)
            except Exception:
                if self._closed:
                    break
                time.sleep(0.05)

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None and not self._closed

    def reset_odom_cache(self):
        with self._lock:
            self._submitted.clear()
            self._confirmed_stamps.clear()
            self._pending_poses.clear()

    def submit(self, stamp_ns: int, cloud_points: np.ndarray, body_from_cloud: np.ndarray,
               odom_from_body: np.ndarray, *, received_mono: float, rgb_bytes: bytes | None = None,
               measured_depth=None, odom_cov_scale: float = 1.0, searching: bool = False):
        """Feed one paired scan (+ optional RGB JPEG) and odometry sample to RTAB-Map."""
        if not self.is_alive():
            return False
        if self._has_rgb and not rgb_bytes:
            return False
        now = time.monotonic()
        min_interval = _SEARCH_SEND_INTERVAL_S if searching else _MIN_SEND_INTERVAL_S
        with self._lock:
            if self._last_send_mono > 0.0 and now - self._last_send_mono < min_interval:
                return False
            self._last_send_mono = now
            self._submitted[int(stamp_ns)] = (np.asarray(odom_from_body, dtype=float).copy(), float(received_mono))
            while len(self._submitted) > _MAX_SUBMITTED_CACHE:
                self._submitted.popitem(last=False)

        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from rtabmap_msgs.msg import SensorData
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
        from tf2_msgs.msg import TFMessage

        sec, nsec = divmod(int(stamp_ns), 1_000_000_000)

        # 1. Publish Odometry + odom->base TF with exact capture stamp.
        odom_msg = Odometry()
        odom_msg.header.stamp.sec = int(sec)
        odom_msg.header.stamp.nanosec = int(nsec)
        odom_msg.header.frame_id = self._frame_odom
        odom_msg.child_frame_id = self._frame_base
        qx, qy, qz, qw = _quaternion_from_matrix(odom_from_body)
        odom_msg.pose.pose.position.x = float(odom_from_body[0, 3])
        odom_msg.pose.pose.position.y = float(odom_from_body[1, 3])
        odom_msg.pose.pose.position.z = float(odom_from_body[2, 3])
        odom_msg.pose.pose.orientation.x = qx
        odom_msg.pose.pose.orientation.y = qy
        odom_msg.pose.pose.orientation.z = qz
        odom_msg.pose.pose.orientation.w = qw
        cov_scale = max(1.0, min(100.0, float(odom_cov_scale)))
        cov_val = 0.0025 * cov_scale
        cov = [0.0] * 36
        cov[0] = cov[7] = cov[14] = cov_val
        cov[21] = cov[28] = cov[35] = cov_val
        odom_msg.pose.covariance = cov

        tf_item = TransformStamped()
        tf_item.header = odom_msg.header
        tf_item.child_frame_id = self._frame_base
        tf_item.transform.translation.x = odom_msg.pose.pose.position.x
        tf_item.transform.translation.y = odom_msg.pose.pose.position.y
        tf_item.transform.translation.z = odom_msg.pose.pose.position.z
        tf_item.transform.rotation = odom_msg.pose.pose.orientation
        tf_msg = TFMessage()
        tf_msg.transforms = [tf_item]

        # 2. Build SensorData with body-frame scan + optional RGB/projected depth.
        data = SensorData()
        data.header.stamp.sec = int(sec)
        data.header.stamp.nanosec = int(nsec)
        data.header.frame_id = self._frame_base
        data.imu_local_transform.rotation.w = 0.0

        pts_cloud = np.asarray(cloud_points, dtype=np.float32).reshape(-1, 3)
        pts_body = pts_cloud @ body_from_cloud[:3, :3].T.astype(np.float32) + body_from_cloud[:3, 3].astype(np.float32)
        scan_msg = PointCloud2()
        scan_msg.header = data.header
        scan_msg.height = 1
        scan_msg.width = len(pts_body)
        scan_msg.fields = [
            PointField(name=name, offset=i * 4, datatype=7, count=1)
            for i, name in enumerate(('x', 'y', 'z'))
        ]
        scan_msg.is_bigendian = False
        scan_msg.point_step = 12
        scan_msg.row_step = len(pts_body) * 12
        scan_msg.is_dense = True
        scan_msg.data = _uint8_array(np.ascontiguousarray(pts_body, dtype='<f4'))
        data.laser_scan = scan_msg
        data.laser_scan_format = 5
        data.laser_scan_max_pts = 0
        data.laser_scan_max_range = 0.0
        data.laser_scan_local_transform.rotation.w = 1.0

        if self._has_rgb and rgb_bytes and self._K is not None:
            try:
                import cv2
                bgr = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None and bgr.ndim == 3 and bgr.shape[0] >= 64 and bgr.shape[1] >= 64:
                    img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])
                    K_scaled = _scaled_intrinsics(self._K, self._width, self._height, img_w, img_h)
                    if measured_depth is not None:
                        depth_arr, _model, min_d, max_d = measured_depth
                        depth_f32 = np.asarray(depth_arr, dtype=np.float32)
                        if (depth_f32.shape == (img_h, img_w)
                                and np.allclose(self._color_from_depth, np.eye(4), atol=1e-3, rtol=0.)):
                            valid = (np.isfinite(depth_f32) & (depth_f32 > np.float32(0.0))
                                     & (depth_f32 >= np.float32(min_d)) & (depth_f32 <= np.float32(max_d)))
                            scaled = np.where(valid, np.rint(depth_f32 * np.float32(1000.0)), np.float32(0.0))
                            np.clip(scaled, np.float32(0.0), np.float32(65535.0), out=scaled)
                            depth_mm = scaled.astype('<u2')
                        else:
                            from .pointcloud_slam_rgb import project_measured_depth
                            depth_m = project_measured_depth(
                                measured_depth, self._color_from_depth, K_scaled, img_w, img_h)
                            valid = np.isfinite(depth_m) & (depth_m > 0.0)
                            scaled = np.where(valid, np.rint(depth_m * np.float32(1000.0)), np.float32(0.0))
                            np.clip(scaled, np.float32(0.0), np.float32(65535.0), out=scaled)
                            depth_mm = scaled.astype('<u2')
                    else:
                        depth_m = project_depth(pts_cloud, self._color_from_depth, K_scaled, img_w, img_h)
                        valid = np.isfinite(depth_m) & (depth_m > 0.0)
                        scaled = np.where(valid, np.rint(depth_m * np.float32(1000.0)), np.float32(0.0))
                        np.clip(scaled, np.float32(0.0), np.float32(65535.0), out=scaled)
                        depth_mm = _fill_sparse_depth_holes(scaled.astype('<u2'))

                    left, right = Image(), Image()
                    left.header = data.header
                    left.height, left.width = img_h, img_w
                    left.encoding, left.step = 'bgr8', img_w * 3
                    left.data = _uint8_array(bgr)

                    right.header = data.header
                    right.height, right.width = img_h, img_w
                    right.encoding, right.step = '16UC1', img_w * 2
                    right.data = _uint8_array(depth_mm)

                    cinfo = CameraInfo()
                    cinfo.header = data.header
                    cinfo.height, cinfo.width = img_h, img_w
                    cinfo.distortion_model = 'plumb_bob'
                    cinfo.d = [0.0] * 5
                    cinfo.k = K_scaled.reshape(-1).tolist()
                    cinfo.r = np.eye(3, dtype=float).reshape(-1).tolist()
                    cinfo.p = np.column_stack((K_scaled, np.zeros(3))).reshape(-1).tolist()

                    body_from_cam = body_from_cloud @ np.linalg.inv(self._color_from_depth)
                    cam_tf = TransformStamped().transform
                    cam_tf.translation.x = float(body_from_cam[0, 3])
                    cam_tf.translation.y = float(body_from_cam[1, 3])
                    cam_tf.translation.z = float(body_from_cam[2, 3])
                    cqx, cqy, cqz, cqw = _quaternion_from_matrix(body_from_cam)
                    cam_tf.rotation.x = cqx
                    cam_tf.rotation.y = cqy
                    cam_tf.rotation.z = cqz
                    cam_tf.rotation.w = cqw

                    data.left = left
                    data.right = right
                    data.left_camera_info = [cinfo]
                    data.local_transform = [cam_tf]

                    # Multi-scale ORB + 3D-2D PnP fallback (non-blocking worker thread):
                    # - Cold-start (`searching` / unlocked): run every 1.2 s after 2.0 s startup grace.
                    # - Post-lock keepalive: if native GFTT/BRIEF has not matched for >= 4.0 s,
                    #   match only spatially local keyframes (<= 3.5 m) every 2.0 s (~80 ms) so
                    #   the anchor stays fresh well inside the 15 s bridge window.
                    orb_due = (
                        self._started_mono > 0.0
                        and not self._orb_busy
                        and (
                            ((searching or not self._locked)
                             and (now - self._started_mono) >= 2.0
                             and (now - self._last_orb_try_mono) >= 1.2)
                            or (self._locked
                                and (now - self._last_hit_mono) >= 4.0
                                and (now - self._last_orb_try_mono) >= 2.0)
                        )
                    )
                    if orb_due:
                        self._last_orb_try_mono = now
                        self._orb_busy = True
                        args = (
                            stamp_ns, bgr.copy(), depth_mm.copy(), K_scaled.copy(),
                            body_from_cam.copy(), np.asarray(odom_from_body, dtype=float).copy(),
                            received_mono if received_mono is not None else now,
                            bool(self._locked),
                        )
                        threading.Thread(
                            target=self._run_orb_pnp_worker,
                            args=args,
                            daemon=True,
                            name='rtabmap-orb-match',
                        ).start()
            except Exception as exc:
                if now - self._last_rgb_err_mono >= 5.0:
                    self._last_rgb_err_mono = now
                    log.warning('[saved_nav] native RTAB-Map RGB/depth packaging failed: %s', exc)

        try:
            self._tf_pub.publish(tf_msg)
            self._odom_pub.publish(odom_msg)
            self._sensor_pub.publish(data)
            return True
        except Exception:
            return False

    def _emit_if_ready_locked(self, stamp_ns: int):
        """Emit localization only when BOTH a confirmed loop/proximity Info and pose exist."""
        diag = self._confirmed_stamps.get(stamp_ns)
        pose_entry = self._pending_poses.get(stamp_ns)
        if diag is None or pose_entry is None:
            return None
        odom_entry = self._submitted.get(stamp_ns)
        if odom_entry is None:
            # Find nearest submitted odom within 100 ms.
            best_key = None
            best_dt = 100_000_000
            for k in self._submitted:
                dt = abs(k - stamp_ns)
                if dt < best_dt:
                    best_dt = dt
                    best_key = k
            if best_key is None:
                return None
            odom_entry = self._submitted[best_key]
        self._confirmed_stamps.pop(stamp_ns, None)
        self._pending_poses.pop(stamp_ns, None)
        self._locked = True
        self._last_hit_mono = time.monotonic()
        map_from_body, _ = pose_entry
        self._last_match_xy = (float(map_from_body[0, 3]), float(map_from_body[1, 3]))
        odom_at_match, received_mono = odom_entry
        return (stamp_ns, map_from_body, odom_at_match, received_mono, diag)

    def _handle_info(self, msg):
        if self._closed:
            return
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        loop_id = int(getattr(msg, 'loop_closure_id', 0) or 0)
        prox_id = int(getattr(msg, 'proximity_detection_id', 0) or 0)
        stats = dict(zip(getattr(msg, 'stats_keys', []), getattr(msg, 'stats_values', [])))
        loop_inliers = int(float(stats.get('Loop/Visual_inliers/') or 0))
        prox_inliers = int(float(stats.get('Proximity/Visual_inliers/') or 0))
        inliers = loop_inliers if (loop_id > 0 and loop_inliers > 0) else max(loop_inliers, prox_inliers)
        diag = {
            'backend': 'rtabmap_native',
            'loop_closure_id': loop_id,
            'proximity_detection_id': prox_id,
            'visual_inliers': inliers,
            'ref_id': int(getattr(msg, 'ref_id', 0) or 0),
        }
        emit = None
        with self._lock:
            confirmed = (
                (loop_id > 0 or (prox_id > 0 and inliers >= 10))
                if self._has_rgb
                else (loop_id > 0 or prox_id > 0)
            )
            if confirmed:
                self._confirmed_stamps[stamp_ns] = diag
                while len(self._confirmed_stamps) > _MAX_SUBMITTED_CACHE:
                    self._confirmed_stamps.popitem(last=False)
                emit = self._emit_if_ready_locked(stamp_ns)
        if self._on_info is not None:
            try:
                self._on_info(stamp_ns, diag)
            except Exception:
                pass
        if emit is not None and self._on_localized is not None:
            try:
                self._on_localized(*emit)
            except Exception:
                pass

    def _handle_localization_pose(self, msg):
        if self._closed:
            return
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        map_from_body = _pose_to_planar(msg.pose.pose)
        emit = None
        with self._lock:
            self._pending_poses[stamp_ns] = (map_from_body, time.monotonic())
            while len(self._pending_poses) > _MAX_SUBMITTED_CACHE:
                self._pending_poses.popitem(last=False)
            emit = self._emit_if_ready_locked(stamp_ns)
        if emit is not None and self._on_localized is not None:
            try:
                self._on_localized(*emit)
            except Exception:
                pass

    def close(self):
        self._closed = True
        proc, self._process = self._process, None
        if proc is not None and proc.poll() is None:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                if proc.poll() is not None:
                    break
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    continue
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        io_thread, self._io_thread = self._io_thread, None
        if io_thread is not None and io_thread.is_alive():
            io_thread.join(timeout=2.0)
        io_exec, self._io_executor = self._io_executor, None
        io_node, self._io_node = self._io_node, None
        if io_exec is not None:
            try:
                if io_node is not None:
                    io_exec.remove_node(io_node)
                io_exec.shutdown()
            except Exception:
                pass
        owner = io_node if io_node is not None else self._node
        for pub in self._pubs:
            try:
                owner.destroy_publisher(pub)
            except Exception:
                pass
        for sub in self._subs:
            try:
                owner.destroy_subscription(sub)
            except Exception:
                pass
        self._pubs, self._subs = [], []
        if io_node is not None:
            try:
                io_node.destroy_node()
            except Exception:
                pass
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def _ensure_orb_keyframes(self) -> list | None:
        """Lazily build a compact multi-scale ORB keyframe index in a daemon thread."""
        with self._lock:
            if self._orb_keyframes is not None:
                return self._orb_keyframes
            if self._orb_loading or not self._source_db.is_file():
                return None
            self._orb_loading = True
            db_path = self._source_db

        def _build():
            loaded = []
            cache_path = None
            try:
                try:
                    import hashlib
                    st = db_path.stat()
                    key = hashlib.sha256(
                        f'{db_path.resolve()}:{st.st_size}:{st.st_mtime_ns}:orb1500v1'.encode()
                    ).hexdigest()[:16]
                    cache_dir = Path('/tmp/motus_rtabmap_loc_cache')
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    cache_path = cache_dir / f'{key}.orb.npz'
                    if cache_path.is_file():
                        with np.load(cache_path, allow_pickle=False) as z:
                            nids = z['nids']
                            poses = z['poses']
                            offsets = z['offsets']
                            pts_all = z['pts']
                            des_all = z['des']
                        for i in range(len(nids)):
                            s, e = int(offsets[i]), int(offsets[i + 1])
                            loaded.append((int(nids[i]), poses[i].astype(np.float64),
                                           pts_all[s:e].astype(np.float32),
                                           np.ascontiguousarray(des_all[s:e])))
                        if loaded:
                            log.info('[saved_nav] ORB multi-scale fallback index loaded from cache (%d keyframes)',
                                     len(loaded))
                            return
                except Exception:
                    loaded = []
                import sqlite3
                import cv2
                orb = cv2.ORB_create(1500)
                with sqlite3.connect(f'file:{db_path}?mode=ro', uri=True) as con:
                    rows = con.execute(
                        'SELECT n.id, n.pose, d.image FROM Node n JOIN Data d ON n.id = d.id '
                        'WHERE n.pose IS NOT NULL AND d.image IS NOT NULL ORDER BY n.id'
                    ).fetchall()
                stride = max(1, (len(rows) + 599) // 600)
                for nid, pose_blob, img_blob in rows[::stride]:
                    if self._closed:
                        return
                    if not pose_blob or len(pose_blob) < 48 or not img_blob:
                        continue
                    im = cv2.imdecode(np.frombuffer(img_blob, np.uint8), cv2.IMREAD_GRAYSCALE)
                    if im is None:
                        continue
                    kp, des = orb.detectAndCompute(im, None)
                    if des is None or len(des) < 20:
                        continue
                    order = np.argsort([-k.response for k in kp])
                    pts = np.array([kp[i].pt for i in order], dtype=np.float32)
                    des = np.ascontiguousarray(des[order])
                    pose = np.eye(4, dtype=np.float64)
                    pose[:3, :4] = np.frombuffer(pose_blob[:48], dtype='<f4').reshape(3, 4)
                    loaded.append((int(nid), pose, pts, des))
                if loaded and cache_path is not None:
                    try:
                        nids = np.array([x[0] for x in loaded], dtype=np.int32)
                        poses = np.stack([x[1] for x in loaded], axis=0).astype(np.float32)
                        offsets = np.zeros(len(loaded) + 1, dtype=np.int32)
                        for i, x in enumerate(loaded):
                            offsets[i + 1] = offsets[i] + len(x[2])
                        pts_all = np.concatenate([x[2] for x in loaded], axis=0)
                        des_all = np.concatenate([x[3] for x in loaded], axis=0)
                        tmp = cache_path.with_suffix('.tmp.npz')
                        np.savez(tmp, nids=nids, poses=poses, offsets=offsets, pts=pts_all, des=des_all)
                        os.replace(tmp, cache_path)
                    except Exception:
                        pass
            except Exception as exc:
                log.warning('[saved_nav] ORB keyframe index build failed: %s', exc)
            finally:
                with self._lock:
                    self._orb_keyframes = loaded
                    self._orb_loading = False
                if loaded:
                    log.info('[saved_nav] ORB multi-scale fallback index ready (%d keyframes)', len(loaded))

        threading.Thread(target=_build, daemon=True, name='rtabmap-orb-index').start()
        return None

    def _run_orb_pnp_worker(self, stamp_ns: int, bgr: np.ndarray, depth_mm: np.ndarray,
                            K: np.ndarray, body_from_cam: np.ndarray,
                            odom_from_body: np.ndarray, frame_mono: float,
                            keepalive: bool) -> None:
        try:
            self._try_orb_pnp_fallback(
                stamp_ns, bgr, depth_mm, K, body_from_cam,
                odom_from_body, frame_mono, keepalive=keepalive,
            )
        finally:
            self._orb_busy = False

    def _try_orb_pnp_fallback(self, stamp_ns: int, bgr: np.ndarray, depth_mm: np.ndarray,
                              K: np.ndarray, body_from_cam: np.ndarray,
                              odom_from_body: np.ndarray, frame_mono: float,
                              *, keepalive: bool = False) -> None:
        """Multi-scale ORB + live-depth 3D-2D PnP fallback for relocalization and keepalive."""
        kfs = self._ensure_orb_keyframes()
        if not kfs or self._closed:
            return
        try:
            import cv2
            # For post-lock keepalive, search only keyframes within 3.5 m of the last pose (~80 ms).
            last_xy = self._last_match_xy
            if keepalive and last_xy is not None:
                lx, ly = last_xy
                local_kfs = [
                    kf for kf in kfs
                    if math.hypot(float(kf[1][0, 3]) - lx, float(kf[1][1, 3]) - ly) <= 3.5
                ]
                if local_kfs:
                    kfs = local_kfs
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            orb = cv2.ORB_create(1500)
            kp_l, des_l = orb.detectAndCompute(gray, None)
            if des_l is None or len(des_l) < 20:
                return
            order_l = np.argsort([-k.response for k in kp_l])
            pts_l = np.array([kp_l[i].pt for i in order_l], dtype=np.float32)
            des_l = np.ascontiguousarray(des_l[order_l])
            bf = cv2.BFMatcher(cv2.NORM_HAMMING)
            # Stage 1: coarse retrieval using top-300 strongest keypoints (~25x faster).
            des_l_coarse = des_l[:300]
            coarse = []
            for nid, pose_kf, pts_kf, des_kf in kfs:
                if self._closed:
                    return
                ms = bf.knnMatch(des_l_coarse, des_kf[:300], k=2)
                n_good = sum(
                    1 for pair in ms if len(pair) == 2 and pair[0].distance < 0.80 * pair[1].distance
                )
                if n_good >= 5:
                    coarse.append((n_good, nid, pose_kf, pts_kf, des_kf))
            if not coarse:
                return
            coarse.sort(key=lambda item: item[0], reverse=True)
            # Stage 2: full 1500-feature matching + EPNP on top-6 coarse candidates.
            cands = []
            for _, nid, pose_kf, pts_kf, des_kf in coarse[:6]:
                if self._closed:
                    return
                ms = bf.knnMatch(des_l, des_kf, k=2)
                good = [m for pair in ms if len(pair) == 2 for m, n in (pair,) if m.distance < 0.78 * n.distance]
                if len(good) >= 16:
                    cands.append((len(good), nid, pose_kf, pts_kf, good))
            if not cands:
                return
            cands.sort(key=lambda item: item[0], reverse=True)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            h, w = depth_mm.shape[:2]
            # Nominal upright optical-to-base transform for saved keyframes (head level).
            base_from_cam_kf = np.array([
                [0.0, 0.0, 1.0, float(body_from_cam[0, 3])],
                [-1.0, 0.0, 0.0, float(body_from_cam[1, 3])],
                [0.0, -1.0, 0.0, float(body_from_cam[2, 3])],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            cam_from_body_live = np.linalg.inv(body_from_cam)
            best = None
            for _, nid, pose_kf, pts_kf, good in cands[:4]:
                pts3d, pts2d = [], []
                for m in good:
                    u_l, v_l = float(pts_l[m.queryIdx, 0]), float(pts_l[m.queryIdx, 1])
                    ix, iy = int(round(u_l)), int(round(v_l))
                    if 0 <= iy < h and 0 <= ix < w:
                        patch = depth_mm[max(0, iy - 1):min(h, iy + 2), max(0, ix - 1):min(w, ix + 2)]
                        valid = patch[(patch >= 300) & (patch <= 6500)]
                        if valid.size > 0:
                            z = float(np.median(valid)) / 1000.0
                            pts3d.append([(u_l - cx) * z / fx, (v_l - cy) * z / fy, z])
                            pts2d.append(pts_kf[m.trainIdx])
                if len(pts3d) < 12:
                    continue
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    np.asarray(pts3d, dtype=np.float64),
                    np.asarray(pts2d, dtype=np.float64),
                    K, None, reprojectionError=5.0, iterationsCount=200,
                    flags=cv2.SOLVEPNP_EPNP,
                )
                n_inl = 0 if (not ok or inliers is None) else int(len(inliers))
                if n_inl < 12:
                    continue
                if float(np.linalg.norm(tvec)) > 3.5:
                    continue
                R, _ = cv2.Rodrigues(rvec)
                T_kf_from_live = np.eye(4, dtype=np.float64)
                T_kf_from_live[:3, :3] = R
                T_kf_from_live[:3, 3] = tvec.ravel()
                map_from_body_3d = pose_kf @ base_from_cam_kf @ T_kf_from_live @ cam_from_body_live
                # Reject non-planar / tilted false PnP solutions.
                if abs(float(map_from_body_3d[2, 3]) - float(pose_kf[2, 3])) > 0.40:
                    continue
                if float(map_from_body_3d[2, 2]) < 0.94:  # > ~20 deg tilt
                    continue
                yaw = math.atan2(float(map_from_body_3d[1, 0]), float(map_from_body_3d[0, 0]))
                planar = _planar_matrix(float(map_from_body_3d[0, 3]), float(map_from_body_3d[1, 3]), yaw)
                if best is None or n_inl > best[0]:
                    best = (n_inl, nid, planar)
            if best is None or self._closed:
                return
            n_inl, nid, planar = best
            with self._lock:
                cb = self._on_localized
                if cb is None or self._closed:
                    return
                self._last_hit_mono = time.monotonic()
                self._last_match_xy = (float(planar[0, 3]), float(planar[1, 3]))
            diag = {
                'backend': 'orb_pnp_fallback',
                'loop_closure_id': int(nid),
                'proximity_detection_id': 0,
                'visual_inliers': int(n_inl),
                'ref_id': int(nid),
            }
            log.info('[saved_nav] ORB+PnP %s candidate: kf=%d inliers=%d xy=(%.2f,%.2f)',
                     'keepalive' if keepalive else 'cold-start',
                     nid, n_inl, float(planar[0, 3]), float(planar[1, 3]))
            cb(stamp_ns, planar, np.asarray(odom_from_body, dtype=float), frame_mono, diag)
        except Exception as exc:
            log.debug('[saved_nav] ORB+PnP fallback error: %s', exc)
