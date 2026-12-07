"""Read-only saved-map localization using the mapping card's live sensor alignment."""
import base64
import json
import math
import threading
import time
import zlib

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from .pointcloud_normalization import decode_cloud
from .pointcloud_slam_capture_mount import CaptureClouds
from .pointcloud_slam_library import navigation_database
from .pointcloud_slam_ros import _MAP_QOS, _POSE_QOS, _QOS
from .pointcloud_slam_stream import SlamStream
from .pointcloud_slam_transforms import pose_matrix
from .spatial_contract import normalize_pose_time


MAP_TOPIC = '/pointcloud_slam/navigation_map'
POSE_TOPIC = '/pointcloud_slam/map_pose'


def _publish(publisher, payload):
    message = String()
    message.data = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    publisher.publish(message)


class SavedNavigationNode(Node):
    def __init__(self, root, identity, places, project_stop):
        super().__init__('pointcloud_slam_saved_navigation')
        self._root, self._identity, self._places = root, identity, places
        self._project_stop = project_stop
        self._condition = threading.Condition()
        self._closed = False
        self._thread = self._pending = self._grid = self._anchor = self._latest = None
        self._generation = 0
        self._origin = None
        self._last_scan_stamp = None
        self._leases = []
        self._timer = None
        self._grid_pub = self.create_publisher(String, MAP_TOPIC, _MAP_QOS)
        self._pose_pub = self.create_publisher(String, POSE_TOPIC, 1)
        self._status = {'state': 'searching'}
        self._stream = self._mounts = None

    def bind(self, topics, settings, contract, declarations, registry):
        odom, cloud = (next(t for t, f in topics.items() if f == fmt)
                       for fmt in ('state/odom', 'sensor/pointcloud2'))
        self._settings, self._contract = settings, contract
        self._camera = declarations.get(cloud) or {}
        self._registry = registry
        self._first_pose = None
        if contract or all(settings.get(k) is not None for k in ('cloud_frame', 'child_frame', 'clock_id')):
            self._configure_stream(settings)
        if contract and contract.get('frame_metadata_topic'):
            self.create_subscription(String, contract['frame_metadata_topic'], self._metadata, _QOS)
        for topic, kind, qos, callback in ((odom, String, _POSE_QOS, self._odom),
                                            (cloud, PointCloud2, _QOS, self._cloud)):
            if registry:
                declaration = (contract or {}).get('inputs', {}).get(topic) or declarations.get(topic) or {}
                if topic == odom:
                    declaration = dict(declaration, format='state/odom')
                elif not declaration and settings.get('time_basis', 'source_capture') == 'source_capture':
                    declaration = {'vendor': {'clock_id': settings.get('clock_id'),
                                              'timestamp_semantics': 'source_capture_mapped'}}
                self._leases.append(registry.acquire(topic, kind, declaration, callback))
            else:
                self.create_subscription(kind, topic, callback, qos)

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
            on_frame=self._frame, on_pose_loss=self._reset)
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
            if (not self._inactive() and self._anchor is not None and self._latest is not None
                    and time.monotonic() - self._latest[3] > self._stream.max_age_s):
                # Missing observations revoke driving permission. Keep the old
                # geometric hypothesis as a guess for the next measured scan.
                self._anchor = None
                self._pose_status('lost', self._latest[0])

    def status(self):
        with self._condition:
            return dict(self._status)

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
        _publish(self._pose_pub, dict(self._identity, schema='motus.map_pose/1', status=state,
                                     stamp_ms=int(stamp // 1000000), **fields))

    def _reset(self):
        self._generation += 1
        self._pending = self._anchor = self._latest = None
        self._origin = None
        self._last_scan_stamp = None
        if self._status['state'] == 'localized':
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
                self._first_pose = (packet, context)
                return
            self._observe_odom(packet, context)

    def _observe_odom(self, packet, context):
        self._stream.odom(packet, now=time.monotonic(), context=context)
        pose = self._stream.current_measured_pose
        if pose is None or not self._body_pose(pose):
            self._reset()
            return
        origin = (pose.segment_id, pose.frame_id, pose.child_frame_id, pose.external_continuity)
        if self._origin is not None and self._origin != origin:
            self._reset()
        self._origin = origin
        if self._latest is None or pose.stamp_ns > self._latest[0]:
            self._latest = (pose.stamp_ns, pose_matrix(pose), pose.child_frame_id, time.monotonic())
            if self._anchor is not None:
                self._publish_current()

    @staticmethod
    def _body_pose(pose):
        # The controller interprets yaw as body x-forward and xy at the base.
        return (pose.pose_reference == 'body' or (not pose.pose_reference
                and isinstance(pose.child_frame_id, str)
                and pose.child_frame_id.rsplit('/', 1)[-1] in ('base_link', 'base_footprint')))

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
                if self._mounts:
                    self._mounts.cloud(stamp, frame, points, len(points), self._stream,
                                       now=time.monotonic(), measurement_now_ns=None)
                else:
                    self._stream.cloud(stamp, frame, points, now=time.monotonic())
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

    def _frame(self, stamp, points, pose, matrix, context):
        if pose.prediction_anchor_ns is not None or not self._body_pose(pose):
            return
        if self._last_scan_stamp is not None and stamp <= self._last_scan_stamp:
            return
        self._last_scan_stamp = stamp
        self._pending = (self._generation, stamp, points, matrix, pose_matrix(pose),
                         (pose.segment_id, pose.frame_id, pose.child_frame_id, pose.external_continuity))
        self._condition.notify()

    def _publish_current(self):
        stamp, odom, child, received = self._latest
        matched, map_from_body, odom_at_match = self._anchor
        delta = np.linalg.solve(odom_at_match, odom)
        # Bound dead reckoning between map corrections, including stalled scans.
        if (stamp < matched or stamp - matched > self._stream.max_age_s * 1e9
                or time.monotonic() - received > self._stream.max_age_s
                or np.linalg.norm(delta[:2, 3]) > .4 or abs(math.atan2(delta[1, 0], delta[0, 0])) > math.radians(20)):
            self._anchor = None
            self._pose_status('lost', stamp)
            return
        current = map_from_body @ delta
        self._pose_status('localized', stamp, child_frame_id=child, x=float(current[0, 3]),
                          y=float(current[1, 3]), yaw=math.atan2(current[1, 0], current[0, 0]),
                          last_match_stamp_ms=int(matched // 1000000))

    def _run(self):
        try:
            from .pointcloud_slam_navigation import SavedMapNavigation
            ident = self._identity
            database = navigation_database(self._root, ident['map_id'], ident['revision'], ident['segment_id'])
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
                epoch, stamp, points, matrix, odom, origin = item
                if generation != epoch:
                    matcher.reset()
                    generation = epoch
                result = matcher.observe(stamp, points @ matrix[:3, :3].T + matrix[:3, 3], odom)
                with self._condition:
                    if self._inactive() or epoch != self._generation or origin != self._origin:
                        continue
                    if result['status'] == 'localized' and self._latest is not None:
                        self._anchor = (stamp, result['pose'], odom)
                        self._publish_current()
                    elif self._status['state'] == 'localized':
                        self._anchor = None
                        self._pose_status('lost', stamp)
        except Exception as error:
            with self._condition:
                if not self._inactive():
                    self._anchor = None
                    self._pose_status('lost', 0, reason=str(error))

    def freeze(self):
        # Stop the output immediately, even when saving or a search is in flight.
        with self._condition:
            self._reset()

    def close(self):
        with self._condition:
            self._closed = True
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
