"""Read-only saved-map localization using the mapping card's live sensor alignment."""
import base64
from collections import OrderedDict, deque
import json
import logging
import math
import threading
import time
import zlib

log = logging.getLogger(__name__)

import numpy as np
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from .pointcloud_normalization import decode_cloud
from .pointcloud_slam_capture_mount import CaptureClouds
from .pointcloud_slam_library import navigation_database
from .pointcloud_slam_ros import _POSE_QOS, _QOS
from .pointcloud_slam_stream import SlamStream
from .pointcloud_slam_transforms import pose_matrix
from .spatial_contract import normalize_pose_time


MAP_TOPIC = '/pointcloud_slam/navigation_map'
_NAV_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=8,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def _publish(publisher, payload):
    message = String()
    message.data = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    publisher.publish(message)


_MAX_MATCH_BRIDGE_S = 15.0


def _smooth_planar_pose(pred_pose, meas_pose, *, alpha=0.35, max_xy_m=0.12,
                        max_yaw_rad=math.radians(8.0), snap_xy_m=1.2,
                        snap_yaw_rad=math.radians(45.0)):
    """Blend a planar map pose correction into the odom-predicted pose with step clamps.

    Large relocalization corrections (> snap_xy_m or > snap_yaw_rad) snap immediately
    so genuine loop-closure recovery is never delayed.
    """
    px, py = float(pred_pose[0, 3]), float(pred_pose[1, 3])
    mx, my = float(meas_pose[0, 3]), float(meas_pose[1, 3])
    pyaw = math.atan2(float(pred_pose[1, 0]), float(pred_pose[0, 0]))
    myaw = math.atan2(float(meas_pose[1, 0]), float(meas_pose[0, 0]))
    err_x, err_y = mx - px, my - py
    err_dist = math.hypot(err_x, err_y)
    err_yaw = math.atan2(math.sin(myaw - pyaw), math.cos(myaw - pyaw))
    if err_dist > snap_xy_m or abs(err_yaw) > snap_yaw_rad:
        return meas_pose.copy()
    step_x, step_y = err_x * alpha, err_y * alpha
    step_d = math.hypot(step_x, step_y)
    if step_d > max_xy_m and step_d > 1e-9:
        scale = max_xy_m / step_d
        step_x *= scale
        step_y *= scale
    step_yaw = max(-max_yaw_rad, min(max_yaw_rad, err_yaw * alpha))
    nyaw = pyaw + step_yaw
    c, s = math.cos(nyaw), math.sin(nyaw)
    out = np.eye(4, dtype=float)
    out[0, 0], out[0, 1], out[0, 3] = c, -s, px + step_x
    out[1, 0], out[1, 1], out[1, 3] = s, c, py + step_y
    out[2, 3] = float(meas_pose[2, 3])
    return out


class SavedNavigationNode(Node):
    def __init__(self, root, identity, places, project_stop, *, on_pose=None, on_status=None,
                 take_warm_localizer=None):
        super().__init__('pointcloud_slam_saved_navigation')
        self._root, self._identity, self._places = root, identity, places
        self._project_stop = project_stop
        self._on_pose = on_pose
        self._on_status = on_status
        self._take_warm_localizer = take_warm_localizer
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._closed = False
        self._thread = self._pending = self._grid = self._anchor = self._latest = None
        self._generation = 0
        self._miss_streak = 0
        self._latest_rgb = None
        self._rgb_frames = deque(maxlen=45)
        self._rgb_miss_streak = 0
        self._last_rgb_fallback_log = 0.0
        self._depth_frames = OrderedDict()
        self._has_rgb_sub = False
        self._last_localized_pose = None
        self._last_localized_anchor = None
        self._candidate_anchor = None
        self._cold_candidate = None
        self._last_diag = {}
        self._last_diag_log = 0.
        self._origin = self._origin_stamp = None
        self._last_scan_stamp = self._stationary = self._odom_gap_stamp = None
        self._leases = []
        self._odom_lease = None
        self._timer = None
        self._grid_pub = self.create_publisher(String, MAP_TOPIC, _NAV_QOS)
        self._grid_sub_count = 0
        self._status = {'state': 'searching'}
        self._stream = self._mounts = None

    def bind(self, topics, settings, contract, declarations, registry):
        odom = next(t for t, f in topics.items() if f == 'state/odom')
        cloud, cloud_fmt = next((t, f) for t, f in topics.items()
                                if f in ('sensor/pointcloud2', 'image/depth-zlib'))
        self._cloud_format = cloud_fmt
        self._settings, self._contract = settings, contract
        self._camera = dict(declarations.get(cloud) or {})
        if not self._camera.get('K'):
            rgb_decl = next((declarations.get(t) for t, f in topics.items()
                             if f == 'image/jpeg' and isinstance(declarations.get(t), dict)
                             and declarations.get(t).get('K')), None)
            if rgb_decl is not None:
                self._camera = dict(rgb_decl, **self._camera)
            else:
                any_decl = next((v for v in declarations.values()
                                 if isinstance(v, dict) and v.get('K')), None)
                if any_decl is not None:
                    self._camera = dict(any_decl, **self._camera)
        self._registry = registry
        self._first_pose = None
        if contract or all(settings.get(k) is not None for k in ('cloud_frame', 'child_frame', 'clock_id')):
            self._configure_stream(settings)
        if contract and contract.get('frame_metadata_topic'):
            self.create_subscription(String, contract['frame_metadata_topic'], self._metadata, _QOS)
        if cloud_fmt == 'image/depth-zlib':
            from sensor_msgs.msg import CompressedImage
            cloud_kind, cloud_cb = CompressedImage, self._depth_cloud
        else:
            cloud_kind, cloud_cb = PointCloud2, self._cloud
        for topic, kind, qos, callback in ((odom, String, _POSE_QOS, self._odom),
                                            (cloud, cloud_kind, _QOS, cloud_cb)):
            if registry:
                declaration = (contract or {}).get('inputs', {}).get(topic) or declarations.get(topic) or {}
                if topic == odom:
                    declaration = dict(declaration, format='state/odom')
                elif not declaration and settings.get('time_basis', 'source_capture') == 'source_capture':
                    declaration = {'vendor': {'clock_id': settings.get('clock_id'),
                                              'timestamp_semantics': 'source_capture_mapped'}}
                lease = registry.acquire(topic, kind, declaration, callback)
                self._leases.append(lease)
                if topic == odom:
                    self._odom_lease = lease
            else:
                self.create_subscription(kind, topic, callback, qos)
        rgb_topic = next((t for t, f in topics.items() if f == 'image/jpeg'), None)
        if rgb_topic:
            try:
                from sensor_msgs.msg import CompressedImage
                self.create_subscription(CompressedImage, rgb_topic, self._rgb, _QOS)
                self._has_rgb_sub = True
            except Exception:
                pass

    def _configure_stream(self, settings):
        keys = ('cloud_frame', 'child_frame', 'clock_id', 'child_from_cloud',
                'max_age_s', 'max_gap_ms', 'max_pending', 'max_cloud_points')
        from .camera_geometry import camera_parameter
        camera, contract, registry = self._camera, self._contract, self._registry
        self._stream = SlamStream(**{k: settings[k] for k in keys},
            input_contract=contract, extrinsic_mode=settings.get('extrinsic_mode', 'static'),
            pose_capture_mount=settings.get('pose_capture_mount', False) or bool(contract
                and not settings.get('manual_extrinsic')
                and not any(d.get('extrinsic') for d in contract.get('inputs', {}).values())),
            color_from_depth=camera_parameter(camera, 'color_from_depth', settings.get('color_from_depth')),
            on_frame=self._frame, include_frame_receipt=True, on_pose_loss=self._reset)
        self._stream.ingress_clock_id = registry.clock_id if registry else None
        if settings.get('capture_mount'):
            self._mounts = CaptureClouds(settings['capture_mount'], max_pending=settings['max_pending'],
                max_dynamic_skew_ms=settings.get('max_dynamic_mount_skew_ms'))
            self.create_subscription(String, settings['capture_mount']['declaration']['topic'], self._mount, _QOS)

    def _resolve_stream(self, frame, stamp):
        # On older canvases geometry is first observable on the connected inputs.
        if self._first_pose is None:
            return False
        from .pointcloud_slam_config import infer_geometry
        packet, context = self._first_pose
        inferred, _ = infer_geometry(packet, frame, stamp, manual=self._settings.get('child_from_cloud'),
                                     camera_info=self._camera)
        self._configure_stream({**self._settings, **inferred})
        self._first_pose = None
        self._observe_odom(packet, context)
        return True

    def start(self):
        with self._condition:
            self._pose_status('searching', 0)
            self._thread = threading.Thread(target=self._run, name='saved_map_localization', daemon=True)
            self._thread.start()
            self._timer = self.create_timer(.25, self._expire_pose)

    def _expire_pose(self):
        with self._condition:
            if not self._inactive():
                self._maybe_republish_grid()
            if not self._inactive() and self._anchor is not None and self._latest is not None:
                now = time.monotonic()
                max_match_age_s = max(self._stream.max_age_s, _MAX_MATCH_BRIDGE_S)
                age_odom = now - self._latest[3]
                age_scan = now - self._anchor[3]
                stationary = False
                if age_odom <= self._stream.max_age_s:
                    try:
                        delta = np.linalg.solve(self._anchor[2], self._latest[1])
                        dist = float(np.linalg.norm(delta[:2, 3]))
                        dyaw = abs(math.atan2(delta[1, 0], delta[0, 0]))
                        stationary = (dist <= 0.10 and dyaw <= math.radians(5.0))
                    except np.linalg.LinAlgError:
                        stationary = False
                if age_odom > self._stream.max_age_s or (age_scan > max_match_age_s and not stationary):
                    # Missing odometry or exceeding the dead-reckoning bridge window
                    # while moving revokes driving permission. Keep the old geometric
                    # hypothesis as a guess for the next measured scan.
                    self._pose_status('lost', self._anchor[0])
                    self._anchor = None
                    loc = getattr(self, '_native_localizer', None)
                    if loc is not None:
                        loc._locked = False
                elif now - float(getattr(self, '_last_pose_pub_mono', 0.0)) >= 0.25:
                    # Keep motus.map_pose/1 fresh at 4 Hz during brief VO coasting pauses
                    # or while parked stationary.
                    self._publish_current()

    def _maybe_republish_grid(self):
        """Re-publish the occupancy grid snapshot whenever a new subscriber joins."""
        if self._grid is None:
            return
        get_count = getattr(self._grid_pub, 'get_subscription_count', None)
        if get_count is None:
            return
        try:
            count = int(get_count())
        except Exception:
            return
        if count > self._grid_sub_count:
            self._publish_grid()
        self._grid_sub_count = count

    def republish_grid(self):
        """Force-republish the current navigation_map snapshot (e.g. on repeated load_map)."""
        with self._condition:
            if not self._inactive() and self._grid is not None:
                self._publish_grid()

    def status(self):
        with self._condition:
            out = dict(self._status)
            if out.get('state') != 'localized' and self._last_diag:
                out['diagnostics'] = dict(self._last_diag)
            return out

    def set_places(self, places):
        with self._condition:
            self._places = places
            if self._grid is not None:
                self._publish_grid()

    def _publish_grid(self):
        places = [{k: p[k] for k in ('name', 'x', 'y', 'yaw') if k in p} for p in self._places]
        _publish(self._grid_pub, dict(self._identity, schema='motus.navigation_map/1', places=places, **self._grid))

    def _inactive(self):
        return self._closed or self._project_stop.is_set()

    def _pose_status(self, state, stamp, **fields):
        self._status = dict(state=state, **fields)
        self._maybe_republish_grid()
        _publish(self._grid_pub, dict(self._identity, schema='motus.map_pose/1', status=state,
                                     stamp_ms=int(stamp // 1000000), **fields))
        if self._on_pose is not None:
            pose = (fields['x'], fields['y'], fields['yaw']) if state == 'localized' else None
            self._on_pose(pose)
        if self._on_status is not None:
            self._on_status(dict(self._status))

    def _reset(self):
        had_origin = self._origin is not None
        self._generation += 1
        self._miss_streak = 0
        self._pending = self._anchor = self._latest = None
        self._last_localized_anchor = None
        self._candidate_anchor = None
        self._cold_candidate = None
        self._rgb_miss_streak = 0
        self._depth_frames.clear()
        self._origin = self._origin_stamp = None
        self._last_scan_stamp = self._stationary = self._odom_gap_stamp = None
        if had_origin and self._status['state'] in ('localized', 'lost'):
            self._pose_status('lost', 0)

    def _odom(self, msg, context=None):
        with self._condition:
            if self._inactive():
                return
            try:
                raw = json.loads(msg.data)
                packet = normalize_pose_time(raw, context) if isinstance(raw, dict) else None
            except (ValueError, TypeError):
                packet = None
            if self._stream is None:
                if isinstance(packet, dict):
                    vendor = packet.get('vendor') or {}
                    ref = vendor.get('pose_reference') or (vendor.get('motus_slam') or {}).get('pose_reference')
                    status = (vendor.get('motus_slam') or {}).get('status') or vendor.get('status')
                    if (ref is None or ref == 'body') and (status is None or status == 'tracking'):
                        self._first_pose = (packet, context)
                return
            self._observe_odom(packet, context)

    def _observe_odom(self, packet, context):
        now = time.monotonic()
        received = self._received(context, now)
        self._odom_received = now
        vendor = packet.get('vendor') if isinstance(packet, dict) else None
        if isinstance(vendor, dict):
            quality = vendor.get('motus_slam')
            status = quality.get('status') if isinstance(quality, dict) else None
            if status is None:
                status = vendor.get('status')
            if status is not None and status != 'tracking':
                if status in ('recovering', 'coasting') and self._anchor is not None:
                    # Bounded in-segment VO pause: retain current anchor briefly
                    # instead of instantly emitting lost and slamming the brakes.
                    # _expire_pose / pose_age_ms still enforce fail-closed expiry.
                    return
                # A producer can retain its last numeric pose while reporting loss.
                packet = None
        self._stream.odom(packet, now=now, received=received, context=context, origin_key=self._pose_origin)
        self._update_current(now)

    def _received(self, context, now):
        if context is not None and context.ingress_clock_id == self._stream.ingress_clock_id:
            return context.ingress_monotonic_ns / 1e9
        return now

    def _update_current(self, received):
        pose = self._stream.current_measured_pose
        if pose is None or not self._body_pose(pose):
            self._reset()
            return
        origin = self._pose_origin(pose)
        if origin != self._origin:
            if self._origin is not None:
                self._reset()
            self._origin, self._origin_stamp = origin, pose.stamp_ns
        if self._latest is None or pose.stamp_ns > self._latest[0]:
            if (self._latest is not None and (received - self._latest[3] > self._stream.max_age_s
                    or pose.stamp_ns - self._latest[0] > self._stream.max_age_s * 1e9)):
                self._odom_gap_stamp = pose.stamp_ns
                if self._anchor is not None:
                    self._pose_status('lost', self._anchor[0])
                    self._anchor = None
                    loc = getattr(self, '_native_localizer', None)
                    if loc is not None:
                        loc._locked = False
            matrix = pose_matrix(pose)
            # Bound every measured pose to about one scan voxel and one coarse
            # search angle. Leaving the area and returning ends this witness.
            if pose.external_continuity is None:
                self._stationary = None
            elif (self._stationary is None or received - self._latest[3] > self._stream.max_age_s
                    or math.dist(pose.position, self._stationary.position) > .10
                    or abs(np.dot(pose.quaternion, self._stationary.quaternion)) < math.cos(math.radians(5) / 2)):
                self._stationary = pose
            self._latest = (pose.stamp_ns, matrix, pose.child_frame_id, received)
            if self._anchor is not None and (self._odom_lease is None or self._odom_lease.pending_count == 0):
                self._publish_current()

    @staticmethod
    def _pose_origin(pose):
        return (pose.segment_id, pose.frame_id, pose.child_frame_id, pose.clock_id, pose.external_continuity)

    @staticmethod
    def _body_pose(pose):
        # The controller interprets yaw as body x-forward and xy at the base.
        return (pose.pose_reference == 'body' or (not pose.pose_reference
                and isinstance(pose.child_frame_id, str)
                and pose.child_frame_id.rsplit('/', 1)[-1] in ('base_link', 'base_footprint')))

    def _depth_cloud(self, msg, context=None):
        if self._inactive():
            return
        try:
            from .pointcloud_normalization import decode_depth_to_cloud
            stamp, frame, points, _, measured_depth = decode_depth_to_cloud(
                msg, self._camera,
                max_points=min(20000, int(self._settings['max_cloud_points'])),
            )
            if context is not None and context.time_basis == 'receipt_estimated':
                stamp = context.observation_stamp_ns
            with self._condition:
                if self._inactive():
                    return
                self._depth_frames[stamp] = measured_depth
                while len(self._depth_frames) > 16:
                    self._depth_frames.popitem(last=False)
                if self._stream is None and not self._resolve_stream(frame, stamp):
                    return
                now = time.monotonic()
                received = self._received(context, now)
                if self._mounts:
                    self._mounts.cloud(stamp, frame, points, len(points), self._stream,
                                       now=now, received=received, measurement_now_ns=None)
                else:
                    self._stream.cloud(stamp, frame, points, now=now, received=received)
        except (ValueError, TypeError) as error:
            with self._condition:
                self._status['reason'] = str(error)

    def _cloud(self, msg, context=None):
        if self._inactive():
            return
        try:
            stamp, frame, points = decode_cloud(msg, max_points=self._settings['max_cloud_points'])
            if context is not None and context.time_basis == 'receipt_estimated':
                stamp = context.observation_stamp_ns
            with self._condition:
                if self._inactive():
                    return
                if self._stream is None and not self._resolve_stream(frame, stamp):
                    return
                now = time.monotonic()
                received = self._received(context, now)
                if self._mounts:
                    self._mounts.cloud(stamp, frame, points, len(points), self._stream,
                                       now=now, received=received, measurement_now_ns=None)
                else:
                    self._stream.cloud(stamp, frame, points, now=now, received=received)
        except (ValueError, TypeError) as error:
            with self._condition:
                self._status['reason'] = str(error)

    def _mount(self, msg):
        with self._condition:
            if not self._inactive():
                try:
                    self._mounts.mount(json.loads(msg.data), self._stream, now=time.monotonic(),
                                       measurement_now_ns=None)
                except (ValueError, TypeError) as error:
                    self._stream.last_error = str(error)

    def _metadata(self, msg):
        with self._condition:
            if not self._inactive():
                try:
                    self._stream.cloud_metadata(json.loads(msg.data), now=time.monotonic())
                except (ValueError, TypeError) as error:
                    self._stream.last_error = str(error)

    def _rgb(self, msg):
        data = getattr(msg, 'data', None)
        if data is None or not 0 < len(data) <= 4 * 1024 * 1024:
            return
        hdr_stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
        sec = getattr(hdr_stamp, 'sec', None)
        nsec = getattr(hdr_stamp, 'nanosec', None)
        stamp_ns = (int(sec) * 1_000_000_000 + int(nsec)
                    if type(sec) is int and type(nsec) is int and 0 <= nsec < 1_000_000_000
                    else 0)
        now = time.monotonic()
        raw = bytes(data)
        with self._condition:
            if not self._inactive():
                self._latest_rgb = (now, raw)
                self._rgb_frames.append((stamp_ns, now, raw))

    def _match_depth_for_stamp(self, stamp_ns: int, max_skew_ns: int = 50_000_000):
        """Return measured depth matching `stamp_ns`, preferring exact match over nearest within skew."""
        cutoff = stamp_ns - 1_000_000_000
        for k in [k for k in self._depth_frames if k < cutoff]:
            self._depth_frames.pop(k, None)
        exact = self._depth_frames.get(stamp_ns)
        if exact is not None:
            return exact
        if not self._depth_frames:
            return None
        best_k = min(self._depth_frames, key=lambda k: abs(k - stamp_ns))
        return self._depth_frames[best_k] if abs(best_k - stamp_ns) <= max_skew_ns else None

    def _match_rgb_for_stamp(self, stamp_ns: int, now_mono: float, *,
                             scan_received_mono=None,
                             max_skew_ns: int = 80_000_000,
                             max_age_s: float = 1.5,
                             searching: bool = False):
        """Return RGB bytes timestamp-matched to `stamp_ns`, with clock-domain & anti-starvation fallbacks."""
        frames = [f for f in self._rgb_frames if now_mono - f[1] <= max_age_s]
        if not frames:
            return None
        if stamp_ns > 0:
            stamped = [f for f in frames if f[0] > 0]
            if stamped:
                best = min(stamped, key=lambda f: abs(f[0] - stamp_ns))
                skew = abs(best[0] - stamp_ns)
                if skew <= max_skew_ns:
                    self._rgb_miss_streak = 0
                    return best[2]
                miss_streak = int(getattr(self, '_rgb_miss_streak', 0))
                # Cross-clock-domain fallback (e.g. receipt_estimated scan vs raw camera header stamp).
                if skew > 2_000_000_000 and scan_received_mono is not None:
                    best_r = min(frames, key=lambda f: abs(f[1] - scan_received_mono))
                    recv_tol = 0.25 if (searching or miss_streak >= 3) else 0.15
                    if abs(best_r[1] - scan_received_mono) <= recv_tol:
                        self._rgb_miss_streak = 0
                        last_log = float(getattr(self, '_last_rgb_fallback_log', 0.0))
                        if now_mono - last_log >= 5.0:
                            self._last_rgb_fallback_log = now_mono
                            log.warning(
                                '[saved_nav] RGB/Depth clock domain mismatch (skew=%.2fs); '
                                'matched by receipt time (dt=%.0fms)',
                                skew / 1e9, abs(best_r[1] - scan_received_mono) * 1000.0,
                            )
                        return best_r[2]
                # Graded anti-starvation fallback while searching or after consecutive misses.
                if searching or miss_streak >= 3:
                    if skew <= 250_000_000:
                        self._rgb_miss_streak = 0
                        return best[2]
                    if miss_streak >= 3 and scan_received_mono is not None:
                        best_r = min(frames, key=lambda f: abs(f[1] - scan_received_mono))
                        if abs(best_r[1] - scan_received_mono) <= 0.25 or (now_mono - best_r[1]) <= 0.5:
                            self._rgb_miss_streak = 0
                            return best_r[2]
                self._rgb_miss_streak = miss_streak + 1
                return None
        # Fallback for legacy unstamped RGB messages (e.g. unit test mocks).
        unstamped = [f for f in frames if f[0] == 0 and now_mono - f[1] <= 0.5]
        return unstamped[-1][2] if unstamped else None

    def _frame(self, stamp, points, pose, matrix, context, *, received):
        if pose.prediction_anchor_ns is not None or not self._body_pose(pose):
            return
        # The stream can finish pairing a queued scan inside odom(). Adopt the
        # newest measured gauge before deciding whether to enqueue its scan.
        self._update_current(self._odom_received)
        if (self._pose_origin(pose) != self._origin or stamp < self._origin_stamp
                or (self._odom_gap_stamp is not None and stamp < self._odom_gap_stamp)
                or (self._last_scan_stamp is not None and stamp <= self._last_scan_stamp)):
            return
        self._last_scan_stamp = stamp
        self._pending = (self._generation, stamp, points, matrix, pose_matrix(pose), received,
                         self._stationary.stamp_ns if self._stationary else None, self._odom_gap_stamp)
        self._condition.notify()

    def _publish_current(self):
        stamp, odom, child, received = self._latest
        matched, map_from_body, odom_at_match, scan_received = self._anchor
        now = time.monotonic()
        if stamp < matched and matched - stamp <= 250_000_000:
            # Matched scan is slightly ahead of the newest odom tick: emit the verified scan pose directly.
            scan_age_ms = max(0, int(round((now - scan_received) * 1000)))
            self._pose_status('localized', matched, child_frame_id=child, x=float(map_from_body[0, 3]),
                              y=float(map_from_body[1, 3]), yaw=math.atan2(map_from_body[1, 0], map_from_body[0, 0]),
                              last_match_stamp_ms=int(matched // 1000000),
                              pose_age_ms=scan_age_ms, match_age_ms=scan_age_ms)
            return
        delta = np.linalg.solve(odom_at_match, odom)
        # Bound dead reckoning between map corrections using continuous odometry.
        # Short-to-medium sensor occlusions (blank walls, glass, people) are bridged
        # smoothly by odometry instead of forcing an abrupt lost-localization stop;
        # every incoming scan continues attempting local registration to correct drift.
        age_odom = now - received
        age_scan = now - scan_received
        dist = float(np.linalg.norm(delta[:2, 3]))
        dyaw = abs(math.atan2(delta[1, 0], delta[0, 0]))
        max_match_age_s = max(self._stream.max_age_s, _MAX_MATCH_BRIDGE_S)
        max_dist_m = 20.0
        # Allow full 180-deg U-turns when live odometry is fresh; keep 120-deg bound on stale odom.
        max_dyaw_rad = math.pi + 1e-3 if age_odom < 0.3 else math.radians(120)
        # While parked stationary with fresh live odometry, pose cannot drift:
        # keep localization alive instead of dropping to `lost` after 15 s idle.
        stationary = (age_odom <= self._stream.max_age_s and dist <= 0.10 and dyaw <= math.radians(5.0))
        if (stamp < matched
                or age_odom > self._stream.max_age_s
                or (not stationary and (stamp - matched > max_match_age_s * 1e9 or age_scan > max_match_age_s))
                or dist > max_dist_m or dyaw > max_dyaw_rad):
            log.info('[saved_nav] _publish_current expired -> lost: dt_ms=%.0f age_odom=%.2fs age_scan=%.2fs dist=%.2fm dyaw=%.1fdeg',
                     (stamp - matched) / 1e6, age_odom, age_scan, dist, math.degrees(dyaw))
            self._anchor = None
            loc = getattr(self, '_native_localizer', None)
            if loc is not None:
                loc._locked = False
            self._pose_status('lost', matched)
            return
        current = map_from_body @ delta
        self._last_pose_pub_mono = now
        if stationary and (age_scan >= 1.0 or stamp - matched >= 1_000_000_000):
            # Advance the stationary anchor timestamp so the robot gets a full
            # 15 s visual-match bridge budget when it starts moving again.
            self._anchor = (stamp, current.copy(), odom.copy(), now)
            matched = stamp
            age_scan = age_odom
        pub_match_stamp = matched
        pub_match_age_ms = max(0, int(round(age_scan * 1000)))
        self._pose_status('localized', stamp, child_frame_id=child, x=float(current[0, 3]),
                          y=float(current[1, 3]), yaw=math.atan2(current[1, 0], current[0, 0]),
                          last_match_stamp_ms=int(pub_match_stamp // 1000000),
                          pose_age_ms=max(0, int(round(age_odom * 1000))),
                          match_age_ms=pub_match_age_ms)

    def _on_native_localized(self, stamp_ns, map_from_body, odom_at_match, received_mono, diag):
        with self._condition:
            if self._inactive() or self._latest is None:
                return
            prev_state = self._status.get('state')
            prev_anchor = self._anchor
            self._miss_streak = 0
            self._last_diag = dict(diag)
            if prev_state == 'localized' and prev_anchor is not None:
                try:
                    pred = prev_anchor[1] @ np.linalg.solve(prev_anchor[2], odom_at_match)
                except np.linalg.LinAlgError:
                    applied = map_from_body
                else:
                    err_xy = math.hypot(
                        float(map_from_body[0, 3]) - float(pred[0, 3]),
                        float(map_from_body[1, 3]) - float(pred[1, 3]),
                    )
                    pyaw = math.atan2(float(pred[1, 0]), float(pred[0, 0]))
                    myaw = math.atan2(float(map_from_body[1, 0]), float(map_from_body[0, 0]))
                    err_yaw = abs(math.atan2(math.sin(myaw - pyaw), math.cos(myaw - pyaw)))
                    loop_id = int(diag.get('loop_closure_id') or 0)
                    inliers = int(diag.get('visual_inliers') or 0)
                    match_age_s = max(0.0, received_mono - float(prev_anchor[3]))
                    if err_xy > 0.45 or err_yaw > math.radians(25.0):
                        # 2-of-3 multi-frame consensus check: if a prior candidate
                        # jump exists within 4 s and agrees under odom propagation,
                        # confirm the genuine relocalization shift immediately.
                        cand = getattr(self, '_candidate_anchor', None)
                        if cand is not None and (received_mono - cand[3]) <= 4.0:
                            try:
                                cand_pred = cand[1] @ np.linalg.solve(cand[2], odom_at_match)
                                c_xy = math.hypot(
                                    float(map_from_body[0, 3]) - float(cand_pred[0, 3]),
                                    float(map_from_body[1, 3]) - float(cand_pred[1, 3]),
                                )
                                cyaw_p = math.atan2(float(cand_pred[1, 0]), float(cand_pred[0, 0]))
                                c_yaw = abs(math.atan2(math.sin(myaw - cyaw_p), math.cos(myaw - cyaw_p)))
                            except np.linalg.LinAlgError:
                                c_xy, c_yaw = float('inf'), float('inf')
                            confirm_ok = (
                                (not self._has_rgb_sub)
                                or (loop_id > 0 and inliers >= 18)
                                or (loop_id <= 0 and inliers >= 25)
                            )
                            if confirm_ok and c_xy <= 0.30 and c_yaw <= math.radians(12.0):
                                self._candidate_anchor = None
                                applied = map_from_body.copy()
                                log.info(
                                    '[saved_nav] confirmed multi-frame relocalization shift '
                                    '(err=%.2fm yaw=%.1fdeg loop=%s prox=%s inliers=%s)',
                                    err_xy, math.degrees(err_yaw), loop_id,
                                    diag.get('proximity_detection_id'), inliers,
                                )
                            else:
                                applied = None
                        else:
                            applied = None
                        if applied is None:
                            if (loop_id <= 0
                                    and (err_xy > 0.45 or err_yaw > math.radians(25.0))
                                    and not (match_age_s >= 15.0 and inliers >= 30)):
                                if inliers >= 25:
                                    self._candidate_anchor = (
                                        stamp_ns, map_from_body.copy(), odom_at_match.copy(), received_mono)
                                log.warning(
                                    '[saved_nav] rejected large proximity-only jump '
                                    '(err=%.2fm yaw=%.1fdeg prox=%s inliers=%s age=%.1fs)',
                                    err_xy, math.degrees(err_yaw),
                                    diag.get('proximity_detection_id'), inliers, match_age_s,
                                )
                                return
                            if (loop_id <= 0 and self._has_rgb_sub and inliers < 25
                                    and (err_xy > 0.30 or err_yaw > math.radians(15.0))
                                    and match_age_s < 10.0):
                                log.warning(
                                    '[saved_nav] rejected weak proximity jump '
                                    '(err=%.2fm yaw=%.1fdeg prox=%s inliers=%s age=%.1fs)',
                                    err_xy, math.degrees(err_yaw),
                                    diag.get('proximity_detection_id'), inliers, match_age_s,
                                )
                                return
                            if (loop_id > 0 and self._has_rgb_sub and inliers < 30
                                    and (err_xy > 1.2 or err_yaw > math.radians(45.0))
                                    and match_age_s < 10.0):
                                if inliers >= 18:
                                    self._candidate_anchor = (
                                        stamp_ns, map_from_body.copy(), odom_at_match.copy(), received_mono)
                                log.warning(
                                    '[saved_nav] rejected weak large loop jump '
                                    '(err=%.2fm yaw=%.1fdeg loop=%s inliers=%s age=%.1fs)',
                                    err_xy, math.degrees(err_yaw), loop_id, inliers, match_age_s,
                                )
                                return
                            if loop_id > 0 and (inliers >= 30 or not self._has_rgb_sub):
                                if err_xy <= 1.2 or inliers >= 35 or not self._has_rgb_sub:
                                    self._candidate_anchor = None
                                    applied = _smooth_planar_pose(
                                        pred, map_from_body, alpha=0.45,
                                        max_xy_m=0.25, max_yaw_rad=math.radians(12.0),
                                    )
                                else:
                                    self._candidate_anchor = (
                                        stamp_ns, map_from_body.copy(), odom_at_match.copy(), received_mono)
                                    log.info(
                                        '[saved_nav] buffering large loop jump for consensus '
                                        '(err=%.2fm yaw=%.1fdeg loop=%s inliers=%s)',
                                        err_xy, math.degrees(err_yaw), loop_id, inliers,
                                    )
                                    return
                            else:
                                applied = _smooth_planar_pose(
                                    pred, map_from_body, alpha=0.35,
                                    max_xy_m=0.12, max_yaw_rad=math.radians(8.0),
                                    snap_xy_m=float('inf'), snap_yaw_rad=float('inf'),
                                )
                    else:
                        if (loop_id <= 0 and self._has_rgb_sub and inliers < 25
                                and (err_xy > 0.30 or err_yaw > math.radians(15.0))
                                and match_age_s < 10.0):
                            log.warning(
                                '[saved_nav] rejected weak proximity jump '
                                '(err=%.2fm yaw=%.1fdeg prox=%s inliers=%s age=%.1fs)',
                                err_xy, math.degrees(err_yaw),
                                diag.get('proximity_detection_id'), inliers, match_age_s,
                            )
                            return
                        self._candidate_anchor = None
                        if loop_id > 0 and (inliers >= 30 or not self._has_rgb_sub):
                            applied = _smooth_planar_pose(
                                pred, map_from_body, alpha=0.45,
                                max_xy_m=0.25, max_yaw_rad=math.radians(12.0),
                            )
                        else:
                            applied = _smooth_planar_pose(
                                pred, map_from_body, alpha=0.35,
                                max_xy_m=0.12, max_yaw_rad=math.radians(8.0),
                                snap_xy_m=float('inf'), snap_yaw_rad=float('inf'),
                            )
            else:
                # Cold-start consensus guard: prevent single-frame low-inlier or
                # proximity-only (loop=0) false relocalizations from locking a wrong
                # initial pose. RGB cold starts require a global BoW loop closure
                # (loop_id > 0); high-confidence matches (inliers >= 35) lock
                # immediately, weaker matches require a 2nd consistent match within 12 s.
                loop_id = int(diag.get('loop_closure_id') or 0)
                inliers = int(diag.get('visual_inliers') or 0)
                if self._has_rgb_sub and loop_id <= 0:
                    log.info(
                        '[saved_nav] ignoring proximity-only cold match '
                        '(prox=%s inliers=%s xy=(%.2f,%.2f)); awaiting global loop closure',
                        diag.get('proximity_detection_id'), inliers,
                        float(map_from_body[0, 3]), float(map_from_body[1, 3]),
                    )
                    return
                if self._has_rgb_sub and inliers < 30:
                    cand = getattr(self, '_cold_candidate', None)
                    confirmed = False
                    if cand is not None and (received_mono - cand[3]) <= 25.0:
                        try:
                            cand_pred = cand[1] @ np.linalg.solve(cand[2], odom_at_match)
                            c_xy = math.hypot(
                                float(map_from_body[0, 3]) - float(cand_pred[0, 3]),
                                float(map_from_body[1, 3]) - float(cand_pred[1, 3]),
                            )
                            cyaw_p = math.atan2(float(cand_pred[1, 0]), float(cand_pred[0, 0]))
                            myaw = math.atan2(float(map_from_body[1, 0]), float(map_from_body[0, 0]))
                            c_yaw = abs(math.atan2(math.sin(myaw - cyaw_p), math.cos(myaw - cyaw_p)))
                            confirmed = (c_xy <= 0.50 and c_yaw <= math.radians(20.0))
                        except np.linalg.LinAlgError:
                            confirmed = False
                    if not confirmed:
                        self._cold_candidate = (
                            stamp_ns, map_from_body.copy(), odom_at_match.copy(), received_mono,
                        )
                        log.info(
                            '[saved_nav] buffering low-inlier cold match for consensus '
                            '(loop=%s prox=%s inliers=%s xy=(%.2f,%.2f))',
                            diag.get('loop_closure_id'), diag.get('proximity_detection_id'),
                            inliers, float(map_from_body[0, 3]), float(map_from_body[1, 3]),
                        )
                        return
                self._cold_candidate = None
                applied = map_from_body
            now_mono = time.monotonic()
            anchor_recv = max(float(received_mono), now_mono - 1.0)
            self._anchor = (stamp_ns, applied, odom_at_match, anchor_recv)
            loc = getattr(self, '_native_localizer', None)
            if loc is not None:
                loc._locked = True
            self._last_localized_pose = (now_mono, applied.copy())
            self._last_localized_anchor = (stamp_ns, applied.copy(), odom_at_match.copy(), now_mono)
            self._publish_current()
            if prev_state != 'localized' and self._status.get('state') == 'localized':
                log.info('[saved_nav] native RTAB-Map localized: loop=%s prox=%s inliers=%s xy=(%.2f,%.2f)',
                         diag.get('loop_closure_id'), diag.get('proximity_detection_id'),
                         diag.get('visual_inliers'), float(applied[0, 3]), float(applied[1, 3]))
            elif prev_anchor is not None:
                shift = float(np.linalg.norm(applied[:2, 3] - prev_anchor[1][:2, 3]))
                if shift >= 0.15:
                    log.info('[saved_nav] native RTAB-Map corrected pose by %.2fm (loop=%s prox=%s inliers=%s)',
                             shift, diag.get('loop_closure_id'), diag.get('proximity_detection_id'),
                             diag.get('visual_inliers'))

    def _on_native_info(self, stamp_ns, diag):
        with self._condition:
            if self._inactive():
                return
            self._last_diag = dict(diag)
            if self._status.get('state') != 'localized':
                now_log = time.monotonic()
                if now_log - self._last_diag_log >= 3.0:
                    self._last_diag_log = now_log
                    log.info('[saved_nav] %s (native RTAB-Map): %s', self._status.get('state'), diag)

    def _run(self):
        matcher = None
        native_loc = None
        try:
            from .pointcloud_slam_navigation import SavedMapNavigation, SubprocessSavedMapNavigation, _grid
            from .pointcloud_slam_rtabmap_loc import RtabmapNativeLocalizer, native_localization_available
            ident = self._identity
            database = navigation_database(self._root, ident['map_id'], ident['revision'], ident['segment_id'])

            # Prefer native C++ RTAB-Map localization mode (BoW Bayes filter + 3D-2D PnP + ICP)
            # whenever the pinned runtime binary is available; fall back to local matcher otherwise.
            if native_localization_available() and getattr(SavedMapNavigation, '_supports_subprocess', False):
                try:
                    grid = _grid(database, stop_event=self._stop_event)
                    if grid['width'] * grid['height'] > 16 * 1024 * 1024:
                        raise ValueError('navigation grid exceeds 16 million cells')
                    packed = base64.b64encode(zlib.compress(grid['data'].astype('int8').tobytes())).decode('ascii')
                    with self._condition:
                        if self._inactive():
                            return
                        self._grid = dict(width=grid['width'], height=grid['height'],
                                          resolution_m=grid['resolution'],
                                          origin=dict(x=grid['origin_x'], y=grid['origin_y'], yaw=0.),
                                          cells=packed)
                        self._publish_grid()
                    adopted = None
                    if self._take_warm_localizer is not None:
                        try:
                            adopted = self._take_warm_localizer(
                                database, has_rgb=self._has_rgb_sub, stop_event=self._stop_event,
                            )
                        except Exception as warm_err:
                            log.warning('[saved_nav] failed to adopt pre-warmed localizer: %s', warm_err)
                    if adopted is not None:
                        native_loc = adopted
                        native_loc.rebind(
                            on_localized=self._on_native_localized,
                            on_info=self._on_native_info,
                            camera_info=getattr(self, '_camera', None),
                        )
                        started = native_loc.is_alive()
                        if started:
                            log.info('[saved_nav] adopted pre-warmed native RTAB-Map localizer for %s', database.name)
                    else:
                        native_loc = RtabmapNativeLocalizer(
                            self, database, camera_info=getattr(self, '_camera', None),
                            has_rgb=self._has_rgb_sub,
                            on_localized=self._on_native_localized,
                            on_info=self._on_native_info,
                        )
                        started = native_loc.start(stop_event=self._stop_event)
                    if started:
                        self._native_localizer = native_loc
                        with self._condition:
                            if not self._inactive() and self._anchor is None:
                                self._pose_status('searching', 0, localizer_ready=True)
                        geo_box = [None]

                        def _load_geo_tracker(db=database, stop=self._stop_event, box=geo_box):
                            try:
                                from .pointcloud_slam_navigation import LocalGeometryTracker
                                tracker = LocalGeometryTracker(db)
                                if not stop.is_set():
                                    box[0] = tracker
                            except Exception:
                                pass

                        threading.Thread(target=_load_geo_tracker, name='saved_nav_geo_init', daemon=True).start()
                        grid_reloc = None
                        try:
                            from .pointcloud_slam_navigation import GridScanRelocalizer
                            if grid is not None:
                                grid_reloc = GridScanRelocalizer(grid)
                        except Exception:
                            grid_reloc = None
                        search_start_mono = time.monotonic()
                        last_grid_reloc_try = 0.0
                        last_geo_try = 0.0
                        generation = self._generation
                        while True:
                            with self._condition:
                                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                                if self._inactive():
                                    return
                                item, self._pending = self._pending, None
                                now_mono = time.monotonic()
                                anchor_snap = self._anchor
                            epoch, stamp, points, matrix, odom, received, _, _ = item
                            with self._condition:
                                rgb_bytes = self._match_rgb_for_stamp(
                                    stamp, now_mono,
                                    scan_received_mono=received,
                                    searching=(anchor_snap is None),
                                )
                                matched_depth = self._match_depth_for_stamp(stamp)
                            if generation != epoch:
                                native_loc.reset_odom_cache()
                                if grid_reloc is not None:
                                    grid_reloc.reset()
                                search_start_mono = now_mono
                                generation = epoch
                            if not native_loc.is_alive():
                                raise RuntimeError('native RTAB-Map localizer exited unexpectedly')
                            odom_cov_scale = (
                                1.0 + max(0.0, (now_mono - anchor_snap[3]) - 2.0) * 1.5
                                if anchor_snap is not None else 4.0
                            )
                            native_loc.submit(stamp, points, matrix, odom,
                                              received_mono=received, rgb_bytes=rgb_bytes,
                                              measured_depth=matched_depth,
                                              odom_cov_scale=odom_cov_scale,
                                              searching=(anchor_snap is None))
                            geo_tracker = geo_box[0]
                            if (grid_reloc is not None and anchor_snap is None
                                    and now_mono - search_start_mono >= 4.0
                                    and now_mono - last_grid_reloc_try >= 1.5):
                                last_grid_reloc_try = now_mono
                                try:
                                    body_pts = points @ matrix[:3, :3].T + matrix[:3, 3]
                                    g_hit = grid_reloc.observe(body_pts, odom, now_mono)
                                except Exception:
                                    g_hit = None
                                if g_hit is not None:
                                    with self._condition:
                                        if (not self._inactive() and epoch == self._generation
                                                and self._anchor is None):
                                            applied = g_hit['pose']
                                            self._anchor = (stamp, applied, odom, received)
                                            native_loc._locked = True
                                            self._last_localized_pose = (time.monotonic(), applied.copy())
                                            self._last_localized_anchor = (
                                                stamp, applied.copy(), odom.copy(), time.monotonic())
                                            self._publish_current()
                                            log.info(
                                                '[saved_nav] 2D scan-to-grid fallback localized '
                                                '(score=%.2f inlier=%.2f margin=%.2f pts=%d xy=(%.2f,%.2f))',
                                                g_hit['score'], g_hit['inlier_fraction'], g_hit['margin'],
                                                g_hit['scan_points'],
                                                float(applied[0, 3]), float(applied[1, 3]),
                                            )
                            if (geo_tracker is not None and anchor_snap is not None
                                    and now_mono - anchor_snap[3] >= 4.0
                                    and now_mono - last_geo_try >= 1.0):
                                last_geo_try = now_mono
                                try:
                                    delta_odom = np.linalg.solve(anchor_snap[2], odom)
                                    guess = anchor_snap[1] @ delta_odom
                                    body_pts = points @ matrix[:3, :3].T + matrix[:3, 3]
                                    geo = geo_tracker.track(body_pts, guess)
                                except Exception:
                                    geo = None
                                if geo is not None:
                                    with self._condition:
                                        if (not self._inactive() and epoch == self._generation
                                                and self._anchor is not None):
                                            applied = _smooth_planar_pose(
                                                guess, geo['pose'], alpha=0.50,
                                                max_xy_m=0.12, max_yaw_rad=math.radians(8.0),
                                            )
                                            shift = float(np.linalg.norm(
                                                applied[:2, 3] - guess[:2, 3]))
                                            self._anchor = (stamp, applied, odom, received)
                                            self._last_localized_pose = (time.monotonic(), applied.copy())
                                            self._last_localized_anchor = (
                                                stamp, applied.copy(), odom.copy(), time.monotonic())
                                            self._publish_current()
                                            if shift >= 0.08:
                                                log.info(
                                                    '[saved_nav] local 3D geometry bridge corrected pose by '
                                                    '%.2fm (inlier=%.2f med=%.3fm)',
                                                    shift, geo['inlier_fraction'], geo['median_error'])
                    else:
                        return
                except Exception as exc:
                    log.warning('[saved_nav] native RTAB-Map localizer unavailable (%s); falling back to local matcher', exc)
                    if native_loc is not None:
                        native_loc.close()
                        native_loc = None

            if getattr(SavedMapNavigation, '_supports_subprocess', False):
                matcher = SubprocessSavedMapNavigation(database, stop_event=self._stop_event)
            elif getattr(SavedMapNavigation, '_accepts_stop_event', False):
                matcher = SavedMapNavigation(database, stop_event=self._stop_event)
            else:
                matcher = SavedMapNavigation(database)
            grid = matcher.grid
            if grid['width'] * grid['height'] > 16 * 1024 * 1024:
                raise ValueError('navigation grid exceeds 16 million cells')
            packed = base64.b64encode(zlib.compress(grid['data'].astype('int8').tobytes())).decode('ascii')
            with self._condition:
                if self._inactive():
                    return
                self._grid = dict(width=grid['width'], height=grid['height'], resolution_m=grid['resolution'],
                                  origin=dict(x=grid['origin_x'], y=grid['origin_y'], yaw=0.), cells=packed)
                self._publish_grid()
            generation = self._generation
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed or self._pending is not None)
                    if self._inactive():
                        return
                    item, self._pending = self._pending, None
                    reacquiring = self._anchor is None
                    now_mono = time.monotonic()
                    rgb_bytes = (self._latest_rgb[1] if (reacquiring and self._latest_rgb is not None
                                 and now_mono - self._latest_rgb[0] <= 2.0) else None)
                    prior_pose = None
                    if reacquiring:
                        if (self._last_localized_anchor is not None and self._latest is not None
                                and now_mono - self._last_localized_anchor[3] <= 30.0):
                            try:
                                a_pose, a_odom = self._last_localized_anchor[1], self._last_localized_anchor[2]
                                delta_p = np.linalg.solve(a_odom, self._latest[1])
                                if float(np.linalg.norm(delta_p[:2, 3])) <= 8.0:
                                    prior_pose = a_pose @ delta_p
                            except np.linalg.LinAlgError:
                                prior_pose = None
                        if (prior_pose is None and self._last_localized_pose is not None
                                and now_mono - self._last_localized_pose[0] <= 30.0):
                            prior_pose = self._last_localized_pose[1]
                epoch, stamp, points, matrix, odom, received, stationary_since, gap = item
                if generation != epoch:
                    matcher.reset()
                    generation = epoch
                observe_kwargs = dict(stationary_since_ns=stationary_since, reacquiring=reacquiring,
                                      odom_gap_stamp_ns=gap)
                if rgb_bytes is not None and getattr(matcher, '_visual_keyframes', None):
                    observe_kwargs['rgb_image'] = rgb_bytes
                if prior_pose is not None and hasattr(matcher, '_visual_keyframes'):
                    observe_kwargs['prior_map_pose'] = prior_pose
                result = matcher.observe(stamp, points @ matrix[:3, :3].T + matrix[:3, 3], odom,
                                         **observe_kwargs)
                with self._condition:
                    if self._inactive() or epoch != self._generation or gap != self._odom_gap_stamp:
                        continue
                    diag = {
                        'scan_points': result.get('scan_points'),
                        'inlier_fraction': round(float(result.get('inlier_fraction') or 0.), 3),
                        'median_error': (round(float(result['median_error']), 3)
                                         if result.get('median_error') is not None else None),
                    }
                    if 'global_inlier_fraction' in result:
                        diag['global_inlier_fraction'] = round(float(result['global_inlier_fraction']), 3)
                    if 'global_median_error' in result:
                        diag['global_median_error'] = round(float(result['global_median_error']), 3)
                    if 'visual_matches' in result:
                        diag['visual_matches'] = int(result['visual_matches'])
                    self._last_diag = diag
                    if result['status'] == 'localized' and self._latest is not None:
                        prev_state = self._status.get('state')
                        self._miss_streak = 0
                        self._anchor = (stamp, result['pose'], odom, received)
                        if diag['inlier_fraction'] >= .80 and (diag['median_error'] or 1.) <= .08:
                            self._last_localized_pose = (time.monotonic(), result['pose'].copy())
                            self._last_localized_anchor = (stamp, result['pose'].copy(), odom.copy(), time.monotonic())
                        self._publish_current()
                        if prev_state != 'localized' and self._status.get('state') == 'localized':
                            log.info('[saved_nav] localized: inlier=%.3f med=%s glob=%s vmatch=%s pts=%s',
                                     diag['inlier_fraction'], diag['median_error'],
                                     diag.get('global_inlier_fraction'), diag.get('visual_matches'),
                                     diag['scan_points'])
                    elif self._status['state'] == 'localized':
                        self._miss_streak += 1
                        if self._anchor is not None and self._latest is not None:
                            # Keep propagating continuously via odometry within the
                            # physical drift/time budget enforced by _publish_current().
                            self._publish_current()
                            if self._miss_streak in (3, 10, 25):
                                log.info('[saved_nav] odom-bridging after %d missed scans: %s',
                                         self._miss_streak, diag)
                        else:
                            self._anchor = None
                            self._pose_status('lost', stamp)
                            log.warning('[saved_nav] lost after %d missed scans: %s', self._miss_streak, diag)
                    else:
                        now_log = time.monotonic()
                        if 'global_inlier_fraction' in result or now_log - self._last_diag_log >= 3.0:
                            self._last_diag_log = now_log
                            log.info('[saved_nav] %s: %s (vkf=%d)',
                                     self._status.get('state'), diag,
                                     len(getattr(matcher, '_visual_keyframes', ())))
        except Exception as error:
            with self._condition:
                if not self._inactive():
                    self._anchor = None
                    self._pose_status('lost', 0, reason=str(error))
        finally:
            if native_loc is not None:
                native_loc.close()
            if matcher is not None and hasattr(matcher, 'close'):
                matcher.close()

    def freeze(self):
        # Stop the output immediately, even when saving or a search is in flight.
        with self._condition:
            self._reset()

    def close(self):
        with self._condition:
            self._closed = True
            self._on_pose = self._on_status = None
            self._stop_event.set()
            if self._timer is not None:
                self._timer.cancel()
            self._condition.notify_all()
            self._pose_status('lost', 0, reason='map deselected')
            # Clear the latched map too while readers may still be attached.
            _publish(self._grid_pub, dict(self._identity, schema='motus.navigation_map/1', available=False))
        for lease in self._leases:
            lease.close()
        if self._thread is not None:
            self._thread.join()
