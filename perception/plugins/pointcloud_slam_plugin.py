"""Point-cloud mapping card backed by the native RTAB-Map process."""
from contextlib import ExitStack
from copy import deepcopy
import logging
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import uuid

from .pointcloud_slam_config import discover_runtime_geometry, reconcile_explicit_extrinsic
from .pointcloud_slam_contract import InputContractError, SpatialSlamError, resolve_inputs, validate_slam_capability
from .pointcloud_slam_navigation_ros import MAP_TOPIC, POSE_TOPIC, SavedNavigationNode
from .pointcloud_slam_preview import DEFAULT_PREVIEW_POINTS, PREVIEW_TOPIC
from .pointcloud_slam_ros import RtabmapNode, discover_input_bindings
from .pointcloud_slam_rtabmap import NativeWriterExited, require_runtime
from .pointcloud_slam_transforms import rigid
from .pointcloud_slam_view import SavedMapView
from utils.ros_lifecycle import dispose_node

log = logging.getLogger(__name__)
_STATUS_TOPIC = '/pointcloud_slam/status'
_ARCHIVE_DIR = '/models/pointcloud_slam'
_DEFAULTS = {'max_gap_ms': 200, 'max_age_s': 2,
             'max_measurement_age_ms': 1500, 'max_future_skew_ms': 100,
             'max_pending': 10, 'max_cloud_points': 1000000,
             'voxel_size_m': .08, 'max_working_nodes': 3000, 'max_update_ms': 3000,
             'max_disk_bytes': 2147483648, 'reserve_bytes': 1073741824,
             'preview_interval_s': 1, 'preview_max_points': DEFAULT_PREVIEW_POINTS,
             'max_dynamic_mount_skew_ms': None, 'force_3dof': True,
             'filter_dynamic_objects': True,
             'stationary_linear_m': 0.08, 'stationary_angular_rad': 0.08,
             'stationary_refresh_interval_s': 2.5,
             'max_mapping_range_m': 5.5, 'native_parameters': {}}
_RETIRED = {'robot', 'input_policy', 'clock_relation_verified', 'extrinsic_calibrated',
            'preview_enabled', 'preview_backend', 'preview_geometry', 'preview_relocalization',
            'preview_odom_sigmas', 'archive_name', 'restore_archive',
            'max_frames', 'max_points', 'persistent_history'}
_ACTIONS = {
    'start_mapping': ['map_name'],
    'resume_mapping': ['map_name'],
    'stop_mapping': [],
    'list_maps': [],
    'select_map': ['map_name'],
    'load_map': ['map_name'],
    'unload_map': [],
    'rename_map': ['map_id', 'map_name'],
    'delete_map': ['map_name'],
    'list_tags': ['map_name'],
    'tag_place': ['tag_name'],
    'untag_place': ['tag_name'],
}


_LOAD_MAP_TIMEOUT_S = 25.0


_GEOMETRY_FORMATS = ('sensor/pointcloud2', 'image/depth-zlib')


def _geometry_binding(bindings):
    return next((t, f) for t, f in bindings.items() if f in _GEOMETRY_FORMATS)


def _complete_acp_action(action_id: str, status: str, result: dict) -> None:
    """Notify Agent Core asynchronously that a load_map ACP action terminated."""
    if not action_id:
        return
    def _post():
        try:
            import ssl
            import urllib.request
            from urllib.parse import urlparse

            agent_core_url = os.getenv('AGENT_CORE_URL', 'https://localhost:15678')
            parsed = urlparse(agent_core_url)
            if parsed.scheme != 'https':
                raise ValueError('AGENT_CORE_URL must use HTTPS')
            ctx = ssl.create_default_context()
            if parsed.hostname in ('localhost', '127.0.0.1', '::1'):
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            payload = json.dumps({'action_id': action_id, 'status': status, 'result': result}).encode()
            request = urllib.request.Request(
                f'{agent_core_url}/api/acp/complete',
                data=payload,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            urllib.request.urlopen(request, timeout=3, context=ctx)
        except Exception as exc:
            log.warning('[pointcloud_slam] ACP completion callback failed: %s', exc)
    threading.Thread(target=_post, name='slam_acp_complete', daemon=True).start()


def _config_properties():
    """Only the optional manual mount is configurable on the canvas.

    Frames and clocks come from connected publishers, not a model selector.
    Algorithm budgets are deployment configuration, not hardware-model presets.
    """
    return {
        'child_from_cloud': {'type': 'string', 'scope': 'instance',
                             'title': 'Cloud to odometry reference transform',
                             'description': 'Rigid 4x4 transform, meters (JSON)'},
        'force_3dof': {'type': 'boolean', 'default': True, 'scope': 'instance',
                       'title': 'Planar 3-DoF constraint (Reg/Force3DoF)',
                       'description': '开启平面约束（默认开启，仅优化 x/y/yaw，彻底抑制室内平地建图 Z 轴漂移与分层；斜坡/上下楼场景请关闭）'},
        'filter_dynamic_objects': {'type': 'boolean', 'default': True, 'scope': 'instance',
                                   'title': 'Dynamic object filter',
                                   'description': '开启建图动态物体过滤（多帧时空一致性剔除近场移动行人/物体，默认开启，抗腿式机器人行走晃动）'},
    }


class PointCloudSlamPlugin:
    PREFIX = 'pointcloud_slam'

    def __init__(self, config, executor, *, input_registry=None):
        self._input_registry = input_registry
        # Retired/unknown deployment keys are ignored, never fatal: old config
        # rows and old canvas documents must not block a project start. The
        # filtered deployment config is kept separately so config-action
        # updates re-base on it instead of on stale canvas fields.
        deployment = {k: v for k, v in (config or {}).items()
                      if k not in _RETIRED and k != 'map_plane'}
        self._deployment_config = deepcopy(deployment)
        self._config = {**_DEFAULTS, **deployment}
        self._executor = executor
        self._status_node = self._status_publisher = None
        self._node = self._pending = self._view = None
        self._navigation = None
        self._map_loaded = False
        self._load_action = None
        self._view_id = self._session_dir = self._map_name = self._save_request = None
        self._project_inputs = None
        self._topics = {}
        self._resolved_inputs = None
        self._rgb_input = None
        self._rgb_input_status = 'disconnected'
        self._runtime_inputs = self._runtime_provenance = None
        self._input_diagnostics = []
        self._legacy_core = True
        self._session_settings = {}
        self._last_stop = None
        self._bound_map_id = None
        self._save_status = {'state': 'idle'}
        self._capture_stop = threading.Event()
        self._project_stopping = False
        self._blocking_stops = self._selecting_views = 0
        self._views_idle = threading.Event()
        self._views_idle.set()
        self._lock = threading.RLock()
        self._operation_lock = threading.Lock()
        self._load_action_lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._warm_lock = threading.Lock()
        self._warm_localizer = None
        self._warm_db = None
        self._warm_has_rgb = True
        self._warm_stop = threading.Event()
        self._warm_done = threading.Event()
        self._warm_done.set()
        self._warm_thread = None
        self._worker = None
        self._operation = {}

    def get_tools(self):
        props = _config_properties()
        for key, value in self._settings().items():
            if key in props and value is not None:
                props[key]['default'] = json.dumps(value) if key == 'child_from_cloud' else value
        verbs = ['start', 'stop', 'info', 'config', *_ACTIONS]
        schema = {'type': 'object', 'properties': {
            'action': {'type': 'string', 'enum': verbs,
                       'description': 'start_mapping 用 map_name 新建地图，resume_mapping 用 map_name 续建已有地图。select_map 预览已保存地图，load_map 加载地图并开启导航定位，unload_map 卸载当前地图，list_tags 查看地图标点，delete_map 删除已保存地图。',
                       'oneOf': [{'const': k, 'title': k} for k in verbs]},
            'input_topics': {'type': 'array', 'items': {'type': 'string'}},
            'input_bindings': {'type': 'object'}, 'odom_interfaces': {'type': 'object'},
            'input_metadata': {'type': 'object'}, 'camera_infos': {'type': 'object'},
            'optional_input_diagnostics': {'type': 'array', 'items': {'type': 'object'}},
            **{key: {'type': 'string'} for key in ('map_id', 'map_name', 'request_id', 'tag_name')},
            'background': {'type': 'boolean'}, 'revision': {'type': 'integer'}}, 'required': ['action'],
            'x-action-params': {k: {'params': params} for k, params in _ACTIONS.items()},
            'x-completion': {'actions': ['load_map'], 'timeout': 60},
            'x-slam-input-contract': 'motus.slam_input/1',
            'x-action-lifecycle': {'schema': 'motus.action-lifecycle/1', 'actions': {
                'delete_map': {'confirm': '删除地图及其全部版本？'}}}}
        schema['properties']['tag_name']['description'] = '标点名称。tag_place 标记当前建图位置，untag_place 删除当前建图或所选地图上的同名标点。'
        return [{'name': self.PREFIX, 'type': 'processor', 'multiInstance': False,
                 'description': 'RTAB-Map point-cloud mapping with existing odometry',
                 'inputSchema': schema, 'configSchema': {'type': 'object', 'properties': props},
                 'topic_in': self._inputs(),
                 'topic_out': self._outputs()}]

    def start(self):
        from rclpy.node import Node
        from std_msgs.msg import String

        with self._lock:
            if self._executor is None or self._status_node is not None:
                return
            node = Node('pointcloud_slam_status')
            try:
                publisher = node.create_publisher(String, _STATUS_TOPIC, 1)
                node.create_timer(1., self._publish_status)
                self._executor.add_node(node)
            except Exception:
                dispose_node(self._executor, node, label=self.PREFIX)
                raise
            self._status_node, self._status_publisher = node, publisher

    def _publish_status(self):
        from std_msgs.msg import String

        # A map operation can hold the card lock while waiting for ROS inputs.
        # The status timer skips that tick so the executor can deliver them.
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self._status_publisher is None or not self._operation_lock.acquire(blocking=False):
                return
            try:
                stopping = self._project_stopping or self._blocking_stops
                save = self._save_status
            finally:
                self._operation_lock.release()
            health = self._node.status() if self._node and not stopping else {}
            view = self._view.outputs()[0]['metadata']['map_view'] if self._view else {}
            progress = health.get('backend_progress', {})
            recovery = health.get('native_recovery', {})
            native_state = recovery.get('state', 'unavailable')
            backend_state = health.get('state')
            native_active = bool(health and not health.get('capture_stopped') and backend_state != 'error')
            fresh = native_active and health.get('native_recovery_fresh', False)
            localized = native_active and native_state in ('localized', 'visual_tracking', 'scan_tracking')
            connected_nodes = progress.get('connected_nodes')
            can_attempt = None
            if not native_active or connected_nodes == 0 or (
                    connected_nodes is None and not health.get('native_updates')):
                can_attempt = False
            elif fresh and connected_nodes and (localized or native_state == 'searching'):
                can_attempt = True
            state = 'idle'
            if view:
                state = 'map_selected'
            elif save['state'] in ('saving', 'error'):
                state = save['state']
            elif health:
                state = backend_state if backend_state in ('error', 'storage_limit', 'stopped') else 'running'
            elif self._project_inputs and not stopping and not self._capture_stop.is_set():
                state = 'ready'
            status = {
                'state': state,
                'map_name': view.get('name', self._map_name),
                'map_id': view.get('map_id', self._bound_map_id if self._map_name else None),
                'revision': view.get('revision'),
                'save_state': save['state'],
                'odometry': health.get('odometry', 'waiting'),
                'cloud': health.get('cloud', 'waiting'),
                'integration': health.get('integration', 'inactive'),
                'backend_progress': progress.get('state', 'idle'),
                'admitted_frames': health.get('admitted_frames', 0),
                'native_updates': health.get('native_updates', 0),
                'connected_nodes': connected_nodes,
                'reason': health.get('stop_reason') or health.get('last_error') or save.get('message'),
                'relocalization': {
                    'state': native_state,
                    'fresh': fresh,
                    # Current native search or tracking shows the matcher can
                    # use this graph. Null means the evidence is inconclusive.
                    'can_attempt': can_attempt,
                    'localized': localized if fresh or not native_active else None,
                    'successes': recovery.get('relocalizations'),
                    'source': recovery.get('relocalization_source') or
                              ('visual' if recovery.get('relocalization_inliers') else None),
                },
            }
            if self._navigation is not None:
                status['navigation'] = self._navigation.status()
            message = String()
            message.data = json.dumps(status, ensure_ascii=False)
            self._status_publisher.publish(message)
        finally:
            self._lock.release()

    def _inputs(self):
        # Stable positional ports preserve canvas wires across lifecycle refreshes:
        # 0: state/odom, 1: sensor/pointcloud2 (LiDAR), 2: image/jpeg, 3: image/depth-zlib (direct RGB-D).
        topics = {fmt: topic for topic, fmt in self._topics.items()}
        ports = []
        for fmt in ('state/odom', 'sensor/pointcloud2', 'image/jpeg', 'image/depth-zlib'):
            entry = {'format': fmt}
            if fmt != 'state/odom':
                entry['optional'] = True
            if fmt in topics:
                entry['topic'] = topics[fmt]
            ports.append(entry)
        return ports

    def _outputs(self):
        # The live and saved preview share the first port, including when
        # opening a canvas whose preview wire was saved at that position.
        return [{'topic': PREVIEW_TOPIC, 'format': 'sensor/mapping',
                 'desc': 'Live or saved RTAB-Map preview'},
                {'topic': _STATUS_TOPIC, 'format': 'data/json',
                 'desc': 'SLAM input, mapping and relocalization status'},
                {'topic': MAP_TOPIC, 'format': 'data/navigation-map',
                 'desc': 'Selected occupancy grid and named places'},
                {'topic': POSE_TOPIC, 'format': 'state/map-pose',
                 'desc': 'Live base pose in the selected map'}]

    def _dispose(self, node):
        if node is None:
            return
        node.close()
        dispose_node(self._executor, node, label=self.PREFIX)

    def _finish_load_action(self, status: str, result: dict, *, expected_action_id=None):
        with self._load_action_lock:
            pending = self._load_action
            if pending is None:
                return
            if expected_action_id is not None and pending['action_id'] != expected_action_id:
                return
            self._load_action = None
        timer = pending.get('timer')
        if timer is not None:
            timer.cancel()
        _complete_acp_action(pending['action_id'], status, result)

    def _start_load_action(self, action_id: str, map_id: str, map_name: str, revision: int):
        timeout_s = float(self._config.get('load_map_timeout_s', _LOAD_MAP_TIMEOUT_S))
        startup_guard_s = timeout_s + min(30.0, timeout_s * 1.2)

        def _on_timeout():
            self._finish_load_action('failed', {
                'state': 'timeout',
                'map_id': map_id,
                'map_name': map_name,
                'revision': revision,
                'reason': (f'relocalization timed out after {timeout_s:g}s; '
                           'move or rotate the robot to disambiguate views'),
            }, expected_action_id=action_id)

        timer = threading.Timer(startup_guard_s, _on_timeout)
        timer.daemon = True
        with self._load_action_lock:
            previous = self._load_action
            self._load_action = {
                'action_id': action_id, 'map_id': map_id,
                'map_name': map_name, 'revision': revision,
                'timer': timer, 'timeout_s': timeout_s,
                'on_timeout': _on_timeout, 'ready_armed': False,
            }
        if previous is not None and previous.get('timer') is not None:
            previous['timer'].cancel()
        timer.start()

    def _on_navigation_status(self, nav_status: dict):
        with self._load_action_lock:
            pending = self._load_action
            if (pending is not None and nav_status.get('localizer_ready')
                    and not pending.get('ready_armed')):
                pending['ready_armed'] = True
                old_timer = pending.get('timer')
                new_timer = threading.Timer(pending['timeout_s'], pending['on_timeout'])
                new_timer.daemon = True
                pending['timer'] = new_timer
                new_timer.start()
                if old_timer is not None:
                    old_timer.cancel()
        if pending is None:
            return
        state = nav_status.get('state')
        if state == 'localized':
            self._finish_load_action('completed', {
                'state': 'localized',
                'map_id': pending['map_id'],
                'map_name': pending['map_name'],
                'revision': pending['revision'],
                'navigation': nav_status,
            })
        elif state == 'lost' and nav_status.get('reason') and nav_status.get('reason') != 'map deselected':
            self._finish_load_action('failed', {
                'state': 'failed',
                'map_id': pending['map_id'],
                'map_name': pending['map_name'],
                'revision': pending['revision'],
                'reason': nav_status['reason'],
            })

    def _resolve_latest_prewarm_database(self):
        """Pick the most recently updated saved map's primary navigation database."""
        try:
            from . import pointcloud_slam_library as library
            entries = library.map_entries(_ARCHIVE_DIR)
            if not entries:
                return None
            # Prefer the most recently modified revision file across saved maps.
            best = None
            best_mtime = -1.0
            for entry in entries:
                map_id = entry['id']
                rev = entry['revision']
                rev_file = Path(_ARCHIVE_DIR) / 'maps' / map_id / f'{rev}.json'
                if not rev_file.is_file():
                    continue
                mtime = rev_file.stat().st_mtime
                if mtime >= best_mtime:
                    best_mtime = mtime
                    best = (map_id, rev, rev_file)
            if best is None:
                return None
            map_id, rev, rev_file = best
            data = json.loads(rev_file.read_text(encoding='utf-8'))
            segments = data.get('segments') or []
            if not segments:
                return None
            # Match SavedMapView's default: first segment with a valid snapshot/database,
            # or the largest segment.
            seg = max(segments, key=lambda s: int(s.get('point_count') or 0))
            return library.navigation_database(_ARCHIVE_DIR, map_id, rev, seg['segment_id'])
        except Exception:
            return None

    def _prewarm_camera_info(self):
        """Extract merged camera intrinsics from current project inputs for pre-warming."""
        inputs = self._project_inputs or {}
        declarations = inputs.get('camera_infos') or {}
        if not isinstance(declarations, dict) or not declarations:
            return None
        cloud = next((t for t, f in self._topics.items() if f in _GEOMETRY_FORMATS), None)
        cam = dict(declarations.get(cloud) or {}) if cloud else {}
        if not cam.get('K'):
            rgb_decl = next((declarations.get(t) for t, f in self._topics.items()
                             if f == 'image/jpeg' and isinstance(declarations.get(t), dict)
                             and declarations.get(t).get('K')), None)
            if rgb_decl is not None:
                cam = dict(rgb_decl, **cam)
            else:
                any_decl = next((v for v in declarations.values()
                                 if isinstance(v, dict) and v.get('K')), None)
                if any_decl is not None:
                    cam = dict(any_decl, **cam)
        return cam or None

    def _schedule_prewarm(self, database_path=None):
        """Start a background warm-standby C++ RTAB-Map localizer for instant load_map."""
        if not self._config.get('prewarm_localizer', True):
            return
        try:
            from .pointcloud_slam_navigation import SavedMapNavigation
            from .pointcloud_slam_rtabmap_loc import RtabmapNativeLocalizer, native_localization_available
        except Exception:
            return
        if not (native_localization_available() and getattr(SavedMapNavigation, '_supports_subprocess', False)):
            return
        db = Path(database_path).resolve() if database_path is not None else self._resolve_latest_prewarm_database()
        if db is None or not db.is_file():
            return
        db = db.resolve()
        has_rgb = any(f == 'image/jpeg' for f in self._topics.values())
        camera_info = self._prewarm_camera_info()
        if has_rgb and not (isinstance(camera_info, dict) and camera_info.get('K')):
            # Wait until camera intrinsics are known so we never pre-warm a scan-only
            # localizer for an RGB-connected canvas.
            return
        with self._warm_lock:
            if (self._warm_db == db and bool(self._warm_has_rgb) == bool(has_rgb) and (
                (self._warm_localizer is not None and self._warm_localizer.is_alive())
                or not self._warm_done.is_set()
            )):
                return
            old_loc = self._warm_localizer
            self._warm_localizer = None
            self._warm_stop.set()
            stop_ev = threading.Event()
            done_ev = threading.Event()
            self._warm_stop = stop_ev
            self._warm_done = done_ev
            self._warm_db = db
            self._warm_has_rgb = bool(has_rgb)

        if old_loc is not None:
            try:
                old_loc.close()
            except Exception:
                pass

        def _worker():
            loc = None
            try:
                loc = RtabmapNativeLocalizer(None, db, camera_info=camera_info, has_rgb=has_rgb)
                if bool(loc._has_rgb) != bool(has_rgb):
                    loc.close()
                    return
                ok = loc.start(stop_event=stop_ev)
                if not ok or stop_ev.is_set():
                    loc.close()
                    return
                adopted_or_kept = False
                with self._warm_lock:
                    if not stop_ev.is_set() and self._warm_db == db:
                        self._warm_localizer = loc
                        adopted_or_kept = True
                if not adopted_or_kept:
                    loc.close()
                else:
                    log.info('[pointcloud_slam] pre-warmed native RTAB-Map localizer for %s (rgb=%s)',
                             db.name, loc._has_rgb)
            except Exception as exc:
                log.warning('[pointcloud_slam] pre-warm localizer skipped: %s', exc)
                if loc is not None:
                    try:
                        loc.close()
                    except Exception:
                        pass
            finally:
                done_ev.set()

        self._warm_thread = threading.Thread(target=_worker, name='rtabmap_loc_prewarm', daemon=True)
        self._warm_thread.start()

    def _take_warm_localizer(self, database, *, has_rgb: bool = True, stop_event=None):
        """Adopt a matching pre-warmed localizer (waiting if still warming), or close mismatched."""
        target = Path(database).resolve()
        with self._warm_lock:
            if self._warm_db != target or bool(self._warm_has_rgb) != bool(has_rgb):
                # Mismatched map or mode: release standby so we don't keep two DBs in RAM.
                self._warm_stop.set()
                old_loc, self._warm_localizer = self._warm_localizer, None
                self._warm_db = None
                done_ev = None
            else:
                done_ev = self._warm_done
                old_loc = None
        if old_loc is not None:
            try:
                old_loc.close()
            except Exception:
                pass
        if done_ev is None:
            return None
        while not done_ev.wait(timeout=0.15):
            if stop_event is not None and stop_event.is_set():
                return None
        with self._warm_lock:
            if self._warm_db == target and self._warm_localizer is not None:
                loc, self._warm_localizer = self._warm_localizer, None
                self._warm_db = None
                if loc.is_alive() and bool(getattr(loc, '_has_rgb', False)) == bool(has_rgb):
                    return loc
                try:
                    loc.close()
                except Exception:
                    pass
        return None

    def _close_warm_localizer(self):
        with self._warm_lock:
            self._warm_stop.set()
            loc, self._warm_localizer = self._warm_localizer, None
            self._warm_db = None
        if loc is not None:
            try:
                loc.close()
            except Exception:
                pass

    def _close_navigation(self):
        self._finish_load_action('cancelled', {'state': 'cancelled'})
        node, self._navigation = self._navigation, None
        self._dispose(node)
        if self._view is not None:
            self._view.set_live_pose(None)

    def _open_navigation(self, places):
        view = self._view.outputs()[0]['metadata']['map_view']
        identity = {k: view[k] for k in ('map_id', 'revision', 'segment_id', 'frame_id')}
        stop = self._capture_stop if self._project_inputs else threading.Event()
        node = SavedNavigationNode(_ARCHIVE_DIR, identity, places, stop,
                                   on_pose=self._view.set_live_pose if self._view else None,
                                   on_status=self._on_navigation_status,
                                   take_warm_localizer=self._take_warm_localizer)
        try:
            if self._project_inputs:
                node.bind(self._topics, self._settings(), self._resolved_inputs,
                          self._project_inputs.get('camera_infos') or {}, self._input_registry)
            self._executor.add_node(node)
            node.start()
        except Exception:
            self._dispose(node)
            raise
        self._navigation = node

    def _detach_view(self):
        self._finish_load_action('cancelled', {'state': 'cancelled'})
        navigation, self._navigation = self._navigation, None
        view, self._view = self._view, None
        self._view_id = None
        self._map_loaded = False
        return (navigation, view)

    def _close_view(self):
        for node in self._detach_view():
            self._dispose(node)

    def _settings(self):
        return {**self._config, **(self._runtime_inputs or {}), **(self._resolved_inputs or {}).get('settings', {})}

    def _validate(self, cfg):
        """Validate the internal settings that are present; never require facts.

        Canvas configuration may be partial: frames/clock/extrinsic arrive from
        live connected inputs, deployment config or producer declarations; their
        absence is reported when mapping starts instead of while saving config.
        """
        from .pointcloud_slam_rtabmap import native_overrides
        if not isinstance(cfg.get('force_3dof', True), bool):
            raise ValueError('force_3dof must be a boolean')
        if not isinstance(cfg.get('filter_dynamic_objects', True), bool):
            raise ValueError('filter_dynamic_objects must be a boolean')
        max_range = cfg.get('max_mapping_range_m', 4.0)
        if isinstance(max_range, bool) or not isinstance(max_range, (int, float)) or not math.isfinite(max_range) or max_range < 0:
            raise ValueError('max_mapping_range_m must be a nonnegative number')
        for key in ('stationary_linear_m', 'stationary_angular_rad'):
            value = cfg.get(key, 0.08)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(key + ' must be a nonnegative number')
        refresh = cfg.get('stationary_refresh_interval_s', 2.5)
        if isinstance(refresh, bool) or not isinstance(refresh, (int, float)) or not math.isfinite(refresh) or refresh <= 0:
            raise ValueError('stationary_refresh_interval_s has an invalid value')
        native_overrides(cfg.get('native_parameters', {}))
        if cfg.get('extrinsic_mode', 'static') not in ('static', 'dynamic'):
            raise ValueError('extrinsic_mode must be static or dynamic')
        if cfg.get('extrinsic_mode', 'static') != 'dynamic' and cfg.get('child_from_cloud') is not None:
            rigid(cfg['child_from_cloud'])
        for key in ('max_pending', 'max_cloud_points', 'max_working_nodes', 'preview_max_points', 'max_disk_bytes'):
            if type(cfg.get(key)) is not int or cfg[key] <= 0:
                raise ValueError(key + ' must be a positive integer')
        if cfg['preview_max_points'] > 80000:
            raise ValueError('preview_max_points exceeds existing renderer capacity')
        if type(cfg.get('reserve_bytes')) is not int or cfg['reserve_bytes'] < 0:
            raise ValueError('reserve_bytes must be a nonnegative integer')
        for key in ('voxel_size_m', 'max_update_ms', 'preview_interval_s'):
            value = cfg.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or value <= 0):
                raise ValueError(key + ' has an invalid value')

    def _require_mapping_inputs(self, cfg):
        """Use incoming common coordinates when no numeric mount is supplied."""
        if cfg.get('extrinsic_mode', 'static') != 'dynamic' and cfg.get('child_from_cloud') is None:
            cfg['child_from_cloud'] = [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        else:
            cfg.setdefault('child_from_cloud', None)

    def dispatch(self, name, args):
        try:
            return self._dispatch_action(args.get('action', name), args)
        except (ImportError, ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
            return {'state': 'error', 'message': str(error)}

    def _dispatch_action(self, action, args):
        if action in ('select_map', 'load_map', 'delete_map', 'resume_mapping'):
            from .pointcloud_slam_library import validate_map_name
            if 'map_id' in args:
                raise ValueError(f'{action} requires map_name instead of map_id')
            args = dict(args, map_name=validate_map_name(args.get('map_name')))
        if action == 'info' and args.get('request_id'):
            request = args.get('request_id')
            with self._operation_lock:
                for operation in (self._operation, self._save_status):
                    if request and operation.get('request_id') == request:
                        return dict(operation, state='working' if operation['state'] == 'saving' else operation['state'])
            from .pointcloud_slam_library import map_entries
            for entry in map_entries(_ARCHIVE_DIR):
                for saved in entry['saves']:
                    if saved['request_id'] == request:
                        return self._saved_result(entry, saved)
            return {'state': 'error', 'message': 'unknown map operation'}
        if args.get('background') is True and action in ('stop_mapping', 'select_map'):
            request = args.get('request_id')
            self._check_request(request)
            with self._operation_lock:
                current = self._operation
                identity = (action, args['map_name'], args.get('revision')) if action == 'select_map' else (action, None)
                if current.get('request_id') == request:
                    if current['identity'] != identity:
                        raise ValueError('map request id reused')
                    if current['state'] != 'error':
                        return dict(current)
                if self._project_stopping or self._blocking_stops or self._save_status['state'] == 'saving' or current.get('state') == 'working':
                    raise ValueError('map operation already in progress')
                self._operation = {'state': 'working', 'request_id': request, 'identity': identity}
                def run():
                    try:
                        result = self._dispatch(action, {**args, 'background': False})
                    except Exception as error:
                        result = {'state': 'error', 'message': str(error)}
                    with self._operation_lock:
                        self._operation.update(result, request_id=request)
                self._worker = threading.Thread(target=run, name='rtabmap_operation', daemon=True)
                self._worker.start()
                return dict(self._operation)
        with self._operation_lock:
            busy = self._project_stopping or self._blocking_stops or self._save_status['state'] == 'saving'
            if ((busy or self._operation.get('state') == 'working') and action not in ('info', 'stop', 'list_maps', 'list_tags')
                    and not (action == 'config' and (self._node or self._pending))):
                raise ValueError('map operation already in progress')
            if action in ('select_map', 'load_map', 'unload_map'):
                self._selecting_views += 1
                self._views_idle.clear()
        try:
            return self._dispatch(action, args)
        finally:
            if action in ('select_map', 'load_map', 'unload_map'):
                with self._operation_lock:
                    self._selecting_views -= 1
                    if not self._selecting_views:
                        self._views_idle.set()

    @staticmethod
    def _check_request(request):
        if not isinstance(request, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', request):
            raise ValueError('invalid map request id')

    def _dispatch(self, action, args):
        if action == 'stop':
            return self._stop_project()
        if action == 'start':
            return self._prepare_after_prior_mapping(args)
        if action == 'stop_mapping':
            return self._stop_mapping(args.get('request_id'))
        if action == 'info':
            with self._operation_lock:
                save = deepcopy(self._save_status)
                stopping = self._project_stopping or self._blocking_stops
            if stopping:
                return {'state': 'idle', 'capture_stopped': True, 'backend': 'rtabmap',
                        'save_state': save['state'], 'save_result': save,
                        'topic_in': self._inputs(), 'topic_out': self._outputs(),
                        'rgb_input_status': self._rgb_input_status,
                        'input_diagnostics': deepcopy(self._input_diagnostics)}
            with self._lock:
                return {'state': 'idle' if self._capture_stop.is_set() else
                        'running' if self._node else 'save_pending' if self._pending else
                        'ready' if self._project_inputs else 'idle', 'backend': 'rtabmap',
                        'capture_stopped': self._capture_stop.is_set(), 'map_name': self._map_name,
                        'selected_map_id': self._view_id, 'last_stop': deepcopy(self._last_stop),
                        'navigation': self._navigation.status() if self._navigation else None,
                        'save_state': save['state'], 'save_result': save,
                        'input_compatibility': {'mode': 'legacy_core' if self._legacy_core else 'explicit',
                            'role_source': 'not_resolved' if not self._topics else
                                'native_ros_publishers' if self._legacy_core else 'input_bindings',
                            'producer_metadata_provided': self._resolved_inputs is not None},
                        'input_diagnostics': deepcopy(self._input_diagnostics),
                        'input_provenance': deepcopy(self._runtime_provenance),
                        'topic_in': self._inputs(),
                        'rgb_input_status': self._rgb_input_status,
                        'warnings': (['未连接 RGB 相机输入（rgb_input=disconnected），当前处于无视觉闭环建图模式，长距离建图易出现漂移错位且保存后的地图将缺少视觉重定位关键帧；建议将 camera (image/jpeg) 连接到 pointcloud_slam']
                                     if self._node is not None and self._rgb_input is None else []),
                        'topic_out': self._outputs(),
                        'input_status': self._node.status() if self._node else {'odometry': 'waiting'}}
        with self._lock:
            if action == 'config':
                mapping = self._node is not None or self._pending is not None
                # Only the one canvas field is configurable; every other key
                # (stale canvas rows, including a saved `robot`, and old config
                # rows) is ignored rather than fatal. A legacy robot selector is ignored rather than used to choose
                # any robot-specific SLAM behavior.
                props = _config_properties()
                updates = {k: v for k, v in args.items() if k in props and v is not None and v != ''}
                merged = {**_DEFAULTS, **self._deployment_config, **updates}
                if isinstance(merged.get('child_from_cloud'), str):
                    merged['child_from_cloud'] = json.loads(merged['child_from_cloud'])
                if merged.get('child_from_cloud') is not None:
                    merged['child_from_cloud'] = rigid(merged['child_from_cloud']).tolist()
                self._validate({**merged, **(self._resolved_inputs or {}).get('settings', {})})
                if mapping:
                    if merged != self._config:
                        raise ValueError('stop mapping before changing configuration')
                    return {'state': 'configured', 'config': dict(self._config)}
                self._config = merged
                self._runtime_inputs = self._runtime_provenance = None
                return {'state': 'configured', 'config': dict(self._config)}
            if action in ('start_mapping', 'resume_mapping'):
                return self._start_mapping(args, resume=action == 'resume_mapping')
            return self._map_action(action, args)

    def _prepare_after_prior_mapping(self, args):
        # Intelligent control can restart without issuing the previous card's
        # stop action. A new project start must finalize that previous session,
        # not leave the canvas permanently blocked on the old node/pending map.
        with self._lock:
            previous = self._node or self._pending
        if previous is not None:
            log.warning('[pointcloud_slam] new project start finalizing previous map session')
            try:
                self._stop_mapping()  # commits native DB; never discards it
            except NativeWriterExited:
                raise
            except Exception as error:
                raise RuntimeError('previous map save failed: ' + str(error) +
                                   '; retry stop_mapping') from error
        with self._lock:
            return self._prepare(args)

    def _prepare(self, args):
        if self._node or self._pending:
            raise ValueError('finish mapping and the pending save before starting')
        if self._executor is None:
            raise ValueError('ROS executor unavailable')
        topics = args.get('input_topics')
        legacy = 'input_bindings' not in args
        if legacy:
            legacy_cameras = args.get('camera_infos') if 'camera_infos' in args else args.get('camera_info')
            try:
                bindings = discover_input_bindings(topics, camera_infos=legacy_cameras)
            except TypeError:
                bindings = discover_input_bindings(topics)
        else:
            bindings = args.get('input_bindings')
        if not isinstance(topics, list) or len(topics) not in (2, 3) or len(set(topics)) != len(topics) or not isinstance(bindings, dict) or set(bindings) != set(topics):
            raise ValueError('one format-resolved odometry and one PointCloud2 or depth-zlib input required, '
                             'with at most one optional RGB image/jpeg input')
        kinds = list(bindings.values())
        geom_count = kinds.count('sensor/pointcloud2') + kinds.count('image/depth-zlib')
        if kinds.count('state/odom') != 1 or geom_count != 1 or kinds.count('image/jpeg') != len(topics) - 2:
            raise ValueError('one format-resolved odometry and one PointCloud2 or depth-zlib input required, '
                             'with at most one optional RGB image/jpeg input')
        odom = next(t for t, f in bindings.items() if f == 'state/odom')
        self._resolved_inputs = None
        self._runtime_inputs = self._runtime_provenance = None
        optional_diagnostics = args.get('optional_input_diagnostics')
        self._input_diagnostics = [deepcopy(item) for item in optional_diagnostics
            if isinstance(item, dict) and item.get('field') == 'rgb_input'] if isinstance(optional_diagnostics, list) else []
        self._rgb_input = None
        self._rgb_input_status = 'fallback' if self._input_diagnostics else 'disconnected'
        rgb_topic = next((t for t, f in bindings.items() if f == 'image/jpeg'), None)
        if rgb_topic is not None:
            from .camera_geometry import camera_parameter
            from .pointcloud_slam_rgb import validate_rgb_camera
            cameras = args.get('camera_infos')
            if legacy and 'camera_infos' not in args:
                cameras = args.get('camera_info')
            camera = cameras.get(rgb_topic) if isinstance(cameras, dict) else None
            cloud_topic, _ = _geometry_binding(bindings)
            depth = cameras.get(cloud_topic) if isinstance(cameras, dict) else None
            if (isinstance(camera, dict) and isinstance(depth, dict) and
                    camera_parameter(camera, 'color_from_depth') is None):
                registration = camera_parameter(depth, 'color_from_depth')
                if registration is not None:
                    camera = dict(camera, color_from_depth=registration)
            self._rgb_input = {'topic': rgb_topic, 'camera_info': deepcopy(camera)}
            try:
                self._rgb_input = validate_rgb_camera(camera, topic=rgb_topic)
                self._rgb_input_status = 'ready'
            except ValueError as error:
                self._rgb_input_status = 'fallback'
                self._input_diagnostics.append({
                    'topic': rgb_topic, 'field': 'rgb_input', 'reason': str(error)})
        spatial_bindings = {t: f for t, f in bindings.items() if f != 'image/jpeg'}

        if 'odom_interfaces' not in args:
            # No declaration is recoverable while an upstream producer starts.
            # Actual mapping still requires valid motus_slam/1 tracking samples.
            self._input_diagnostics.append({
                'topic': odom, 'field': 'odom_interface',
                'reason': 'SLAM capability declaration is missing; waiting for upstream info()'})
        else:
            interfaces = args['odom_interfaces']
            if not isinstance(interfaces, dict):
                raise ValueError('odom_interfaces must be a topic-keyed object')
            if odom not in interfaces:
                self._input_diagnostics.append({
                    'topic': odom, 'field': 'odom_interface',
                    'reason': 'SLAM capability declaration is missing for the connected odometry topic'})
            else:
                try:
                    validate_slam_capability(interfaces[odom])
                except SpatialSlamError as error:
                    self._input_diagnostics.append(dict(topic=odom, field='odom_interface', reason=str(error)))

        if 'input_metadata' in args:
            provided = args.get('input_metadata')
            if isinstance(provided, dict):
                provided = {t: provided[t] for t in spatial_bindings if t in provided}
            # Core calls info() while starting an upstream camera/VO. A missing
            # producer declaration is not a contradictory claim. In particular,
            # collect_slam_inputs() may legitimately supply an empty dict when
            # both ROS topics exist but the first tracking sample does not.
            if (not isinstance(provided, dict) or
                    any(not isinstance(provided.get(topic), dict) for topic in spatial_bindings)):
                missing = [topic for topic in spatial_bindings if not isinstance(
                    provided.get(topic) if isinstance(provided, dict) else None, dict)]
                self._input_diagnostics.append({
                    'topic': ', '.join(missing), 'field': 'input_metadata',
                    'reason': 'waiting for producer descriptions; runtime geometry will be probed'})
            else:
                try:
                    self._resolved_inputs = resolve_inputs(provided, spatial_bindings)
                    manual = self._config.get('child_from_cloud')
                    reconcile_explicit_extrinsic(manual, self._resolved_inputs['settings'].get('child_from_cloud'))
                    if manual is not None:
                        self._resolved_inputs['settings'].update(child_from_cloud=rigid(manual).tolist(),
                                                                extrinsic_mode='static',manual_extrinsic=True)
                except InputContractError as error:
                    self._input_diagnostics.extend(deepcopy(error.diagnostics))
        self._validate(self._settings())
        require_runtime()
        with self._operation_lock:
            if self._project_stopping or self._blocking_stops:
                raise ValueError('project is stopping')
            self._capture_stop = threading.Event()
        self._topics = dict(bindings)
        self._legacy_core = legacy
        self._project_inputs = deepcopy(args)
        if legacy and 'camera_infos' not in args and isinstance(args.get('camera_info'), dict):
            self._project_inputs['camera_infos'] = self._project_inputs['camera_info']
        if self._view is not None and self._map_loaded:
            # A project can start with a map already loaded in the library.
            from .pointcloud_slam_library import map_entries
            map_id, revision = self._view_id
            entry = next(e for e in map_entries(_ARCHIVE_DIR) if e['id'] == map_id)
            self._close_navigation()
            self._open_navigation([p for p in entry.get('tags', {}).get(str(revision), [])
                                   if p['segment_id'] == self._view.selected_segment_id])
        else:
            self._schedule_prewarm()
        return {'state': 'ready', 'backend': 'rtabmap', 'topic_out': self._outputs()}

    def _start_mapping(self, args, *, resume):
        if self._pending:
            raise ValueError('finish the pending map save first')
        if self._node is not None:
            if (not resume and self._bound_map_id is None and args.get('map_name') == self._map_name and
                    not self._capture_stop.is_set()):
                return {'state': 'running', 'map_name': self._map_name,
                        'backend': 'rtabmap', 'topic_out': self._outputs()}
            raise ValueError('mapping is already running; stop it before starting another map')
        if not self._project_inputs or self._capture_stop.is_set():
            raise ValueError('start the project before mapping')
        with ExitStack() as handoff:
            return self._open_mapping(args, resume=resume, handoff=handoff)

    def _open_mapping(self, args, *, resume, handoff):
        self._close_warm_localizer()
        from .pointcloud_slam_library import entry_by_name, map_entries, validate_map_name
        entries = map_entries(_ARCHIVE_DIR)
        entry = entry_by_name(entries, args['map_name']) if resume else None
        bound = entry['id'] if entry is not None else None
        # Core main passes only topic names. Learn the missing geometry from
        # fresh ROS pointcloud and tracking odometry, never a model preset.
        if not resume and self._resolved_inputs is None and any(
                self._config.get(key) is None for key in
                ('cloud_frame', 'child_frame', 'clock_id', 'child_from_cloud')):
            odom_topic = next(t for t, f in self._topics.items() if f == 'state/odom')
            cloud_topic, cloud_fmt = _geometry_binding(self._topics)
            cameras = self._project_inputs.get('camera_infos', {})
            camera = cameras.get(cloud_topic) if isinstance(cameras, dict) else None
            if camera is not None and (not isinstance(camera, dict) or
                    camera.get('topic') != cloud_topic or camera.get('format') != cloud_fmt):
                raise ValueError('connected geometry camera_info topic/format mismatch')
            geo_kw = {'camera_info': camera} if camera is not None else {}
            if cloud_fmt != 'sensor/pointcloud2':
                geo_kw['cloud_format'] = cloud_fmt
            self._runtime_inputs, self._runtime_provenance = discover_runtime_geometry(
                self._executor, odom_topic, cloud_topic,
                manual=self._config.get('child_from_cloud'),
                max_gap_ms=self._config['max_gap_ms'],
                **geo_kw,
                **({'input_registry': self._input_registry, 'handoff': handoff} if self._input_registry else {}))
        self._validate(self._settings())
        if resume and self._rgb_input is None:
            raise ValueError('RGB is required to estimate the current pose in the saved map')
        name = entry['name'] if entry else validate_map_name(args.get('map_name'))
        if bound is None and any(e['name'] == name for e in entries):
            raise ValueError('map name already in use')
        with self._operation_lock:
            if self._capture_stop.is_set() or self._project_stopping or self._blocking_stops:
                return {'state': 'idle', 'capture_stopped': True}
            self._last_stop = None
        session = Path(_ARCHIVE_DIR) / 'sessions' / uuid.uuid4().hex
        session.mkdir(parents=True, exist_ok=False)
        settings = deepcopy(self._settings())
        if self._rgb_input is not None:
            settings['rgb_input'] = deepcopy(self._rgb_input)
        else:
            settings.pop('rgb_input', None)
        settings['resolved_inputs'] = deepcopy((self._resolved_inputs or {}).get('inputs', {}))
        settings['input_provenance'] = deepcopy(self._runtime_provenance)
        restored = None
        cloud_topic, cloud_fmt = _geometry_binding(self._topics)
        cameras = (self._project_inputs or {}).get('camera_infos') or {}
        camera = cameras.get(cloud_topic) if isinstance(cameras, dict) else None
        if bound is not None:
            from .pointcloud_slam_library import copy_native_map
            restored = copy_native_map(_ARCHIVE_DIR, bound, args.get('revision'), session/'restored.db',
                max_disk_bytes=settings['max_disk_bytes'], reserve_bytes=settings['reserve_bytes'])
            for key in ('cloud_frame', 'child_frame', 'clock_id', 'child_from_cloud',
                        'extrinsic_mode', 'color_from_depth'):
                if settings.get(key) is None and restored['resolved'].get(key) is not None:
                    settings[key] = deepcopy(restored['resolved'][key])
            if self._resolved_inputs is None and self._config.get('child_from_cloud') is None:
                if restored['resolved'].get('pose_capture_mount'):
                    settings.setdefault('pose_capture_mount', True)
                if settings.get('capture_mount') is None and isinstance(restored['resolved'].get('capture_mount'), dict):
                    settings['capture_mount'] = deepcopy(restored['resolved']['capture_mount'])
                if (settings.get('extrinsic_mode') == 'dynamic'
                        and not settings.get('capture_mount')
                        and not settings.get('pose_capture_mount')):
                    vendor = camera.get('vendor') if isinstance(camera, dict) else None
                    if isinstance(vendor, dict) and isinstance(vendor.get('body_mount'), dict):
                        from .camera_geometry import camera_parameter
                        from .rgbd_body_mount import validate_mount_declaration
                        mount = validate_mount_declaration(
                            vendor['body_mount'], settings.get('cloud_frame') or '')
                        baseline = camera_parameter(
                            camera, 'color_from_depth', settings.get('color_from_depth'))
                        settings['capture_mount'] = dict(
                            declaration=mount,
                            source_clock=vendor.get('clock_id'),
                            clock_reference=deepcopy(vendor.get('clock_reference') or {}),
                            paired_sensor_odom=False,
                            color_from_depth=deepcopy(baseline),
                        )
                    else:
                        provenance = restored['resolved'].get('input_provenance')
                        extrinsic_src = provenance.get('extrinsic_source') if isinstance(provenance, dict) else None
                        if (isinstance(provenance, dict)
                                and provenance.get('resolution') == 'declared_capture_mount'
                                and isinstance(extrinsic_src, dict)
                                and extrinsic_src.get('topic')):
                            clock_ref = provenance.get('clock_reference') or {}
                            settings['capture_mount'] = dict(
                                declaration=deepcopy(extrinsic_src),
                                source_clock=clock_ref.get('clock_id'),
                                clock_reference=deepcopy(clock_ref),
                                paired_sensor_odom=False,
                                color_from_depth=deepcopy(settings.get('color_from_depth')),
                            )
                if (isinstance(settings.get('capture_mount'), dict)
                        and settings['capture_mount'].get('color_from_depth') is None
                        and isinstance(camera, dict)):
                    from .camera_geometry import camera_parameter
                    baseline = camera_parameter(camera, 'color_from_depth')
                    if baseline is not None:
                        settings['capture_mount']['color_from_depth'] = deepcopy(baseline)
            for key in ('cloud_frame', 'child_frame', 'clock_id'):
                settings.setdefault(key, '')
        self._require_mapping_inputs(settings)
        node = None
        try:
            extra_node_kw = {'cloud_format': cloud_fmt} if cloud_fmt != 'sensor/pointcloud2' else {}
            node = RtabmapNode(next(t for t, f in self._topics.items() if f == 'state/odom'),
                cloud_topic, settings,
                session_dir=str(session), input_contract=self._resolved_inputs, capture_stop=self._capture_stop,
                **extra_node_kw,
                **({'restored_map': restored} if restored is not None else {}),
                **({"input_registry": self._input_registry,
                    "input_declarations":self._project_inputs.get("camera_infos",{})} if self._input_registry else {}))
            handoff.close()
            # A new mapping session replaces the saved view, never competes for
            # the single mapping topic.
            self._close_view()
            self._executor.add_node(node)
            node.start()
        except Exception:
            if node:
                try:
                    self._dispose(node)
                except Exception:
                    pass
            # Keep a partial database after failed native startup for diagnosis.
            raise
        self._session_dir, self._session_settings = session, settings
        self._node, self._map_name = node, name
        self._bound_map_id = bound
        with self._operation_lock:
            self._save_status = {'state': 'idle'}
        if self._capture_stop.is_set():
            node.freeze_capture()
            return {'state': 'idle', 'capture_stopped': True}
        reply = {'state': 'running', 'map_name': name, 'backend': 'rtabmap', 'topic_out': self._outputs()}
        if self._rgb_input is None:
            reply['warnings'] = [
                '未连接 RGB 相机输入（rgb_input=disconnected），当前处于无视觉闭环建图模式，长距离建图易出现漂移错位且保存后的地图将缺少视觉重定位关键帧；建议将 camera (image/jpeg) 连接到 pointcloud_slam'
            ]
        return reply

    @staticmethod
    def _saved_result(entry, saved):
        return {'state': 'saved', 'map_id': entry['id'], 'map_name': entry['name'],
                'revision': saved['revision'], 'request_id': saved['request_id']}

    def _stop_mapping(self, request=None):
        from .pointcloud_slam_library import map_entries, save_rtabmap_revision
        if request is not None:
            self._check_request(request)
        with self._save_lock:
            with self._lock:
                if self._node is None and self._pending is None:
                    if request:
                        for entry in map_entries(_ARCHIVE_DIR):
                            for saved in entry['saves']:
                                if saved['request_id'] == request:
                                    return self._saved_result(entry, saved)
                    return deepcopy(self._last_stop) or {
                        'state': 'ready' if self._project_inputs else 'idle', 'request_id': request}
                if self._node:
                    self._node.freeze_capture()
                    self._pending, self._node = self._node, None
                    self._save_request = request or uuid.uuid4().hex
                elif request is not None and request != self._save_request:
                    raise ValueError('pending save retains its original request id')
                pending = self._pending
                save_request = self._save_request
            with self._operation_lock:
                self._save_status = {'state': 'saving', 'request_id': save_request}
            try:
                pending.close()
                try:
                    artifacts = pending.artifacts(rebuild_snapshots=False)
                except TypeError:
                    artifacts = pending.artifacts()
                stats = artifacts.get('statistics') or {}
                recovery = stats.get('native_recovery') or {}
                progress = stats.get('backend_progress') or {}
                unlocalized_resume = (
                    self._bound_map_id is not None
                    and recovery.get('state') == 'searching'
                    and int(recovery.get('relocalizations') or 0) == 0
                    and int(progress.get('new_connected_nodes') or 0) == 0
                )
                if unlocalized_resume:
                    result = {
                        'state': 'ready',
                        'saved': False,
                        'message': 'Resume did not relocalize into the saved map; no new nodes persisted',
                        'request_id': save_request,
                    }
                elif artifacts['segments']:
                    new_nodes = int(progress.get('new_connected_nodes') or 0)
                    total_nodes = int(progress.get('connected_nodes') or 0)
                    relocalized = int(recovery.get('relocalizations') or 0) >= 1
                    small_resume = (
                        self._bound_map_id is not None
                        and relocalized
                        and 0 < new_nodes < 80
                        and total_nodes >= 100
                    )
                    child_frame = str(self._session_settings.get('child_frame') or '').lower()
                    pose_ref = str(self._session_settings.get('pose_reference') or '').lower()
                    is_optical = (
                        pose_ref == 'camera_optical'
                        or 'optical' in child_frame
                        or (pose_ref != 'body' and any(tok in child_frame for tok in ('camera', 'depth', 'color', 'rgb', 'cam')))
                    )
                    reprocess_kw = dict(
                        force_3dof=bool(self._session_settings.get('force_3dof')) and not is_optical,
                        voxel_size_m=self._session_settings.get('voxel_size_m', 0.08),
                        max_obstacle_height_m=None if is_optical else self._session_settings.get('max_obstacle_height_m', 2.0),
                    )
                    if small_resume:
                        log.info(
                            '[pointcloud_slam] skipping full reprocess on incremental resume (%d new nodes, %d total)',
                            new_nodes, total_nodes,
                        )
                    elif self._session_settings.get('reprocess_on_save', True):
                        from .pointcloud_slam_rtabmap import (
                            read_node_stamps,
                            remap_places_by_stamp,
                            reprocess_database,
                        )
                        for seg in artifacts['segments']:
                            db_path = seg.get('database')
                            old_stamps = read_node_stamps(db_path) if (db_path and seg.get('places')) else {}
                            if db_path and reprocess_database(db_path, **reprocess_kw):
                                if seg.get('places') and old_stamps:
                                    remap_places_by_stamp(
                                        seg['places'], old_stamps, read_node_stamps(db_path))
                    # Rebuild saved preview snapshot exactly once per segment using final DB poses.
                    from .pointcloud_slam_snapshot import rebuild as rebuild_snapshot
                    for seg in artifacts['segments']:
                        db_path = seg.get('database')
                        if db_path and seg.get('snapshot') is not None:
                            seg['snapshot'] = rebuild_snapshot(
                                db_path,
                                max_points=self._session_settings.get(
                                    'preview_max_points', DEFAULT_PREVIEW_POINTS),
                                fallback=seg['snapshot'],
                                places=seg.get('places', ()),
                                max_height_m=reprocess_kw['max_obstacle_height_m'],
                            )
                    map_id, revision, _ = save_rtabmap_revision(_ARCHIVE_DIR, artifacts,
                        self._session_settings, self._map_name, self._bound_map_id, save_request,
                        append_to_bound=self._bound_map_id is not None,
                        move_databases=True)
                    try:
                        from .odometry_offline_calib import default_prior_dir, update_prior_from_saved_map
                        prior_dir = (
                            default_prior_dir()
                            if os.environ.get('MOTUS_ODOM_PRIOR_DIR')
                            else Path(_ARCHIVE_DIR) / 'odometry_priors'
                        )
                        rev_dir = Path(_ARCHIVE_DIR) / 'maps' / map_id / 'revisions' / str(revision)
                        for idx, seg in enumerate(artifacts['segments']):
                            committed_db = rev_dir / f'{idx}.db'
                            db_path = committed_db if committed_db.is_file() else seg.get('database')
                            if db_path:
                                update_prior_from_saved_map(
                                    db_path,
                                    prior_dir=prior_dir,
                                    map_id=map_id,
                                )
                    except Exception:
                        pass
                    if self._bound_map_id is not None:
                        self._map_name = next(entry['name'] for entry in map_entries(_ARCHIVE_DIR)
                                              if entry['id'] == self._bound_map_id)
                    result = {'state': 'saved', 'map_id': map_id, 'map_name': self._map_name,
                              'revision': revision, 'request_id': save_request}
                else:
                    result = {'state': 'ready', 'saved': False, 'message': 'No map nodes persisted',
                              'request_id': save_request}
                self._dispose(pending)
                shutil.rmtree(self._session_dir, ignore_errors=True)
                with self._lock:
                    self._pending = self._session_dir = self._map_name = self._save_request = None
                    self._last_stop = result
                if result.get('state') == 'saved' and not self._project_stopping and not self._blocking_stops:
                    self._schedule_prewarm()
            except NativeWriterExited as error:
                # All segment writers have stopped. Preserve their files for
                # recovery and release the ROS node for the next project.
                dispose_node(self._executor, pending, label=self.PREFIX)
                message = f'{error}; session retained for recovery at {self._session_dir}'
                result = {'state': 'error', 'message': message, 'request_id': save_request}
                with self._lock:
                    self._pending = self._session_dir = self._map_name = self._save_request = None
                    self._last_stop = result
                with self._operation_lock:
                    self._save_status = dict(result)
                raise NativeWriterExited(message) from error
            except Exception as error:
                with self._operation_lock:
                    self._save_status = {'state': 'error', 'message': str(error), 'request_id': save_request}
                raise
            with self._operation_lock:
                self._save_status = dict(result, state='saved' if result['state'] == 'saved' else 'idle')
            return result

    def _stop_ack(self):
        return {'state': 'idle', 'capture_stopped': True,
                'save_state': self._save_status['state'], 'save_result': dict(self._save_status)}

    def _stop_project(self):
        with self._operation_lock:
            already_stopped = self._capture_stop.is_set()
            self._capture_stop.set()
            navigation = self._navigation
            if navigation is not None:
                navigation.freeze()
            if self._node:
                self._node.freeze_capture()
            if self._project_stopping or self._blocking_stops or (already_stopped and
                    self._save_status['state'] != 'error' and self._view is None and
                    not self._selecting_views and self._operation.get('state') != 'working'):
                return self._stop_ack()
            self._project_stopping = True
            previous = self._worker
            manual_request = (self._operation.get('request_id')
                if self._operation.get('state') == 'working' and
                   self._operation.get('identity', (None,))[0] == 'stop_mapping' else None)
            request = (self._save_request or manual_request or
                       (self._last_stop or {}).get('request_id') or uuid.uuid4().hex)
            self._save_status = {'state': 'saving', 'request_id': request}
            def finish():
                try:
                    self._close_warm_localizer()
                    if previous:
                        previous.join()
                    self._views_idle.wait()
                    with self._lock:
                        detached = self._detach_view()
                        self._project_inputs = None
                        self._topics = {}
                    for node in detached:
                        self._dispose(node)
                    result = self._stop_mapping(request)
                    with self._operation_lock:
                        self._save_status = dict(result, state='idle' if result['state'] == 'ready' else result['state'])
                except Exception as error:
                    with self._operation_lock:
                        self._save_status = {**self._save_status, 'state': 'error', 'message': str(error)}
                finally:
                    with self._operation_lock:
                        self._project_stopping = False
            self._worker = threading.Thread(target=finish, name='rtabmap_project_save', daemon=True)
            self._worker.start()
            return self._stop_ack()

    def stop(self):
        self._close_warm_localizer()
        with self._operation_lock:
            self._blocking_stops += 1
            self._capture_stop.set()
            navigation = self._navigation
            if navigation is not None:
                navigation.freeze()
            if self._node:
                self._node.freeze_capture()
            worker = self._worker
        try:
            if worker:
                worker.join()
            self._views_idle.wait()
            with self._lock:
                detached = self._detach_view()
                self._project_inputs = None
                self._topics = {}
            for node in detached:
                self._dispose(node)
            with self._operation_lock:
                error = dict(self._save_status) if self._save_status['state'] == 'error' else None
            if error:
                return error
            self._stop_mapping()
            return {'state': 'idle'}
        except (OSError, ValueError, RuntimeError) as error:
            return {'state': 'error', 'message': str(error)}
        finally:
            with self._operation_lock:
                self._blocking_stops -= 1

    def shutdown(self):
        try:
            result = self.stop()
        finally:
            with self._lock:
                node, self._status_node = self._status_node, None
                self._status_publisher = None
            if node is not None:
                dispose_node(self._executor, node, label=self.PREFIX)
        if result['state'] == 'error':
            raise RuntimeError(result['message'])

    def _map_action(self, action, args):
        from . import pointcloud_slam_library as library
        map_id, revision = args.get('map_id'), args.get('revision')
        if action in ('tag_place', 'untag_place'):
            name = library.validate_map_name(args.get('tag_name'))
            if self._node:
                places = self._node.change_place(name, remove=action == 'untag_place')
            elif action == 'untag_place' and self._view:
                places = library.remove_place(_ARCHIVE_DIR, *self._view_id, self._view.selected_segment_id, name)
                self._view.set_places(places)
                if self._navigation:
                    self._navigation.set_places(places)
            else:
                raise ValueError('mark during mapping, or select a saved map to remove a place')
            return {'state': 'ok', 'places': places}
        if action == 'list_maps':
            return {'state': 'ok', 'maps': [{k: e[k] for k in ('id', 'name', 'revision')}
                                           for e in library.map_entries(_ARCHIVE_DIR)]}
        if action == 'list_tags':
            map_name = args.get('map_name')
            if isinstance(map_name, str) and map_name.strip():
                entry = library.entry_by_name(library.map_entries(_ARCHIVE_DIR), map_name)
                rev = revision or entry['revision']
                tags = list(entry.get('tags', {}).get(str(rev), []))
                return {'state': 'ok', 'map_id': entry['id'], 'map_name': entry['name'],
                        'revision': rev, 'places': tags}
            if self._node is not None:
                return {'state': 'ok', 'map_name': self._map_name, 'places': self._node.places()}
            if self._view is not None and self._view_id is not None:
                vid, vrev = self._view_id
                entry = next(e for e in library.map_entries(_ARCHIVE_DIR) if e['id'] == vid)
                places = [p for p in entry.get('tags', {}).get(str(vrev), [])
                          if p['segment_id'] == self._view.selected_segment_id]
                return {'state': 'ok', 'map_id': vid, 'map_name': entry['name'],
                        'revision': vrev, 'places': places}
            raise ValueError('specify map_name, or start mapping / select or load a map first')
        if action == 'unload_map':
            self._close_view()
            return {'state': 'unloaded'}
        if action in ('select_map', 'load_map'):
            if self._executor is None:
                raise ValueError('ROS executor unavailable')
            if self._node is not None or self._pending is not None:
                raise ValueError('stop mapping and finish saving before viewing a saved map')
            entry = library.entry_by_name(library.map_entries(_ARCHIVE_DIR), args['map_name'])
            map_id = entry['id']
            revision = revision or entry['revision']
            if self._view_id != (map_id, revision):
                snapshots = library.load_map_snapshots(_ARCHIVE_DIR, map_id, revision,
                    max_points=self._config['preview_max_points'])
                if not snapshots:
                    raise ValueError('saved map has no viewable snapshot')
                view = SavedMapView(map_id, revision, entry['name'], snapshots,
                                    interval_s=self._config['preview_interval_s'],
                                    max_points=self._config['preview_max_points'])
                # A new publisher must not start before the old one is closed.
                self._close_view()
                try:
                    self._executor.add_node(view)
                    places = [p for p in entry.get('tags', {}).get(str(revision), [])
                              if p['segment_id'] == view.selected_segment_id]
                    view.set_places(places)
                    view.start()
                except Exception:
                    self._dispose(view)
                    raise
                self._view, self._view_id = view, (map_id, revision)
            if action == 'select_map':
                self._close_navigation()
                self._map_loaded = False
                return {'state': 'map_selected', 'map_id': map_id, 'map_name': entry['name'],
                        'revision': revision}
            if self._navigation is not None and self._map_loaded:
                nav_status = self._navigation.status()
                if nav_status.get('state') == 'localized':
                    return {'state': 'localized', 'map_id': map_id, 'map_name': entry['name'],
                            'revision': revision, 'navigation': nav_status}
                with self._load_action_lock:
                    if self._load_action is not None:
                        return {'state': 'loading', 'action_id': self._load_action['action_id'],
                                'map_id': map_id, 'map_name': entry['name'], 'revision': revision}
            action_id = f'load_map-{uuid.uuid4().hex[:8]}'
            self._start_load_action(action_id, map_id, entry['name'], revision)
            if self._navigation is not None and self._navigation.status().get('state') == 'lost':
                old_nav, self._navigation = self._navigation, None
                self._dispose(old_nav)
            if self._navigation is None:
                try:
                    self._open_navigation([p for p in entry.get('tags', {}).get(str(revision), [])
                                           if p['segment_id'] == self._view.selected_segment_id])
                except Exception:
                    self._finish_load_action('failed', {'state': 'failed', 'map_id': map_id,
                                                        'map_name': entry['name'], 'revision': revision})
                    raise
            self._map_loaded = True
            nav_status = self._navigation.status()
            if nav_status.get('state') == 'localized':
                self._finish_load_action('completed', {
                    'state': 'localized', 'map_id': map_id, 'map_name': entry['name'],
                    'revision': revision, 'navigation': nav_status,
                })
                return {'state': 'localized', 'map_id': map_id, 'map_name': entry['name'],
                        'revision': revision, 'navigation': nav_status}
            return {'state': 'loading', 'action_id': action_id, 'map_id': map_id,
                    'map_name': entry['name'], 'revision': revision}
        if action == 'rename_map':
            entry = library.rename_map(_ARCHIVE_DIR, map_id, args.get('map_name'))
            if self._last_stop and self._last_stop.get('map_id') == map_id:
                self._last_stop['map_name'] = entry['name']
            if self._view_id and self._view_id[0] == map_id:
                self._view.rename(entry['name'])
            return {'state': 'renamed', 'map_id': map_id, 'map_name': entry['name'],
                    'topic_out': self._outputs()}
        if action == 'delete_map':
            self._close_warm_localizer()
            map_id = library.delete_map(_ARCHIVE_DIR, args['map_name'])
            if self._view_id and self._view_id[0] == map_id:
                self._close_view()
            if self._last_stop and self._last_stop.get('map_id') == map_id:
                self._last_stop = None
            return {'state': 'deleted', 'map_id': map_id}
        return None
